// CUDA extension demonstrating standard vs stream-ordered allocations.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <limits>

namespace {

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t status = (call);                                          \
        if (status != cudaSuccess) {                                          \
            throw std::runtime_error(std::string("CUDA error: ") +            \
                                     cudaGetErrorString(status));             \
        }                                                                     \
    } while (0)

constexpr int NUM_STREAMS = 8;
constexpr int THREADS_PER_BLOCK = 256;

class DefaultPoolRetention {
public:
    DefaultPoolRetention(bool stream_ordered, int device) {
        if (!stream_ordered) {
            return;
        }
        CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool_, device));
        CUDA_CHECK(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &previous_));
        uint64_t threshold = std::numeric_limits<uint64_t>::max();
        CUDA_CHECK(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &threshold));
    }

    ~DefaultPoolRetention() {
        if (pool_ != nullptr) {
            cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &previous_);
        }
    }

    void restore() {
        if (pool_ != nullptr) {
            CUDA_CHECK(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &previous_));
            pool_ = nullptr;
        }
    }

private:
    cudaMemPool_t pool_ = nullptr;
    uint64_t previous_ = 0;
};

__global__ void scale_kernel(const float* __restrict__ input,
                             float* __restrict__ output,
                             int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = input[idx];
        #pragma unroll 4
        for (int i = 0; i < 8; ++i) {
            val = val * 1.0001f + 0.1f;
        }
        output[idx] = val;
    }
}

class AllocationWorkspace {
public:
    AllocationWorkspace(int64_t elements, bool stream_ordered)
        : elements_(elements), stream_ordered_(stream_ordered) {
        TORCH_CHECK(elements_ > 0 && elements_ <= std::numeric_limits<int>::max(),
                    "elements must be a positive int");
        CUDA_CHECK(cudaGetDevice(&device_));

        auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU).pinned_memory(true);
        initial_input_ = torch::empty({NUM_STREAMS, elements_}, options);
        output_ = torch::empty({NUM_STREAMS, elements_}, options);
        float* data = initial_input_.data_ptr<float>();
        for (int stream = 0; stream < NUM_STREAMS; ++stream) {
            for (int64_t i = 0; i < elements_; ++i) {
                data[stream * elements_ + i] = static_cast<float>(i % 1024) * 0.5f;
            }
        }
        poison_output();

        try {
            for (auto& stream : streams_) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            }
        } catch (...) {
            destroy_streams();
            throw;
        }
    }

    ~AllocationWorkspace() {
        destroy_streams();
    }

    AllocationWorkspace(const AllocationWorkspace&) = delete;
    AllocationWorkspace& operator=(const AllocationWorkspace&) = delete;

    torch::Tensor initial_input() const {
        return initial_input_;
    }

    void poison_output() {
        std::fill_n(output_.data_ptr<float>(), output_.numel(), std::numeric_limits<float>::quiet_NaN());
    }

    torch::Tensor run(int iterations) {
        TORCH_CHECK(iterations > 0, "iterations must be > 0");
        const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_));
        DefaultPoolRetention pool(stream_ordered_, device_);
        const size_t bytes = static_cast<size_t>(elements_) * sizeof(float);
        const int blocks = static_cast<int>((elements_ + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        const float* initial = initial_input_.data_ptr<float>();
        float* output = output_.data_ptr<float>();
        std::array<float*, NUM_STREAMS> d_in{};
        std::array<float*, NUM_STREAMS> d_out{};

        try {
            for (int iter = 0; iter < iterations; ++iter) {
                // The first round starts from the original input. Subsequent rounds
                // consume the previous round's result through pinned host memory.
                const float* input = iter == 0 ? initial : output;
                for (int s = 0; s < NUM_STREAMS; ++s) {
                    if (stream_ordered_) {
                        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&d_in[s]), bytes, streams_[s]));
                        CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&d_out[s]), bytes, streams_[s]));
                    } else {
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in[s]), bytes));
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out[s]), bytes));
                    }

                    const int64_t offset = s * elements_;
                    CUDA_CHECK(cudaMemcpyAsync(d_in[s], input + offset, bytes, cudaMemcpyHostToDevice, streams_[s]));
                    scale_kernel<<<blocks, THREADS_PER_BLOCK, 0, streams_[s]>>>(d_in[s], d_out[s], static_cast<int>(elements_));
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaMemcpyAsync(output + offset, d_out[s], bytes, cudaMemcpyDeviceToHost, streams_[s]));
                }

                for (int s = 0; s < NUM_STREAMS; ++s) {
                    CUDA_CHECK(free_device(d_in[s], streams_[s]));
                    d_in[s] = nullptr;
                    CUDA_CHECK(free_device(d_out[s], streams_[s]));
                    d_out[s] = nullptr;
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        } catch (...) {
            for (int s = 0; s < NUM_STREAMS; ++s) {
                if (d_in[s] != nullptr) {
                    free_device(d_in[s], streams_[s]);
                }
                if (d_out[s] != nullptr) {
                    free_device(d_out[s], streams_[s]);
                }
            }
            cudaDeviceSynchronize();
            throw;
        }
        pool.restore();
        return output_;
    }

private:
    cudaError_t free_device(float* ptr, cudaStream_t stream) const {
        return stream_ordered_ ? cudaFreeAsync(ptr, stream) : cudaFree(ptr);
    }

    void destroy_streams() noexcept {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess) {
            return;
        }
        if (previous != device_ && cudaSetDevice(device_) != cudaSuccess) {
            return;
        }
        for (auto stream : streams_) {
            if (stream != nullptr) {
                cudaStreamDestroy(stream);
            }
        }
        if (previous != device_) {
            cudaSetDevice(previous);
        }
    }

    int64_t elements_;
    bool stream_ordered_;
    int device_;
    std::array<cudaStream_t, NUM_STREAMS> streams_{};
    torch::Tensor initial_input_;
    torch::Tensor output_;
};

torch::Tensor run_standard_allocator_capture(int64_t elements, int iterations) {
    return AllocationWorkspace(elements, false).run(iterations);
}

torch::Tensor run_stream_ordered_allocator_capture(int64_t elements, int iterations) {
    return AllocationWorkspace(elements, true).run(iterations);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<AllocationWorkspace>(m, "AllocationWorkspace")
        .def(pybind11::init<int64_t, bool>(), pybind11::arg("elements"), pybind11::arg("stream_ordered"))
        .def("initial_input", &AllocationWorkspace::initial_input)
        .def("poison_output", &AllocationWorkspace::poison_output)
        .def("run", &AllocationWorkspace::run, "Run the workload and return all stream buffers");
    m.def("run_standard_allocator", [](int64_t elements, int iterations) {
        run_standard_allocator_capture(elements, iterations);
    }, "cudaMalloc baseline workload");
    m.def("run_stream_ordered_allocator", [](int64_t elements, int iterations) {
        run_stream_ordered_allocator_capture(elements, iterations);
    }, "cudaMallocAsync workload");
    m.def("run_standard_allocator_capture", &run_standard_allocator_capture,
          "cudaMalloc baseline workload (returns all stream buffers)");
    m.def("run_stream_ordered_allocator_capture", &run_stream_ordered_allocator_capture,
          "cudaMallocAsync workload (returns all stream buffers)");
}
