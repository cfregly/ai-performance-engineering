// cuda_graphs_kernels.cu - CUDA kernels for CUDA graphs benchmarks
// Can be loaded as PyTorch CUDA extension

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include "profiling_helpers.cuh"

struct GraphCache {
    cudaGraphExec_t exec = nullptr;
    cudaStream_t stream = nullptr;
    int device = -1;
    int64_t num_elements = -1;
    int iterations = -1;
    float* data_ptr = nullptr;
    const float* input_ptr = nullptr;

    void reset() {
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        device = -1;
        num_elements = -1;
        iterations = -1;
        data_ptr = nullptr;
        input_ptr = nullptr;
    }
};

static GraphCache g_graph_cache;

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t _status = (call);                                          \
        TORCH_CHECK(_status == cudaSuccess,                                    \
                    "CUDA error at ", __FILE__, ":", __LINE__, " - ",          \
                    cudaGetErrorString(_status));                              \
    } while (0)

constexpr int kMaxGraphIterations = 1 << 24;
constexpr float kPendingCScale = 0x1p-25f;
static_assert(kMaxGraphIterations * kPendingCScale == 0.5f);

// Element 0 advances through disjoint ranges. A stores the negative count,
// B scales it into (0, 0.5], and C restores the positive integer count.
// A starts each new iteration only after C completed the previous one.
// Zero marks a broken sequence until the next invocation starts.
__global__ void kernel_a_kernel(
    const float* input,
    float* data,
    int n,
    int iteration
) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  if (idx == 0) {
    const bool previous_completed = iteration == 0 || data[0] == static_cast<float>(iteration);
    data[0] = previous_completed ? -static_cast<float>(iteration + 1) : 0.0f;
    return;
  }
  data[idx] = input[idx] * 1.1f + 0.1f;
}

__global__ void kernel_b_kernel(float* data, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  if (idx == 0) {
    const float started = -data[0];
    data[0] = started >= 1.0f && started <= kMaxGraphIterations
        ? started * kPendingCScale : 0.0f;
    return;
  }
  data[idx] = sqrtf(data[idx] * data[idx] + 1.0f);
}

__global__ void kernel_c_kernel(float* data, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  if (idx == 0) {
    const float pending = data[0];
    data[0] = pending >= kPendingCScale && pending <= 0.5f
        ? pending / kPendingCScale : 0.0f;
    return;
  }
  data[idx] = sinf(data[idx] * 0.1f);
}

static void validate_buffers(const torch::Tensor& input, const torch::Tensor& data) {
    TORCH_CHECK(input.is_cuda() && data.device() == input.device(), "buffers must use the same CUDA device");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && data.dtype() == input.dtype(), "buffers must be float32");
    TORCH_CHECK(input.dim() == 1 && data.sizes() == input.sizes(), "buffers must have matching vector shapes");
    TORCH_CHECK(input.is_contiguous() && data.is_contiguous(), "buffers must be contiguous");
    TORCH_CHECK(input.data_ptr() != data.data_ptr(), "input and output buffers must be distinct");
}

void separate_kernel_launches(torch::Tensor input, torch::Tensor data, int iterations) {
    validate_buffers(input, data);
    TORCH_CHECK(iterations > 0 && iterations <= kMaxGraphIterations, "iterations must fit exactly in float32");
    const c10::cuda::CUDAGuard guard(data.device());
    
    int n = data.size(0);
    int threads_per_block = 256;
    int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    
    const auto stream = at::cuda::getCurrentCUDAStream(data.get_device());
    
    {
        PROFILE_KERNEL_LAUNCH("separate_kernel_launches");
        for (int i = 0; i < iterations; ++i) {
            kernel_a_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
                input.data_ptr<float>(), data.data_ptr<float>(), n, i);
            kernel_b_kernel<<<num_blocks, threads_per_block, 0, stream>>>(data.data_ptr<float>(), n);
            kernel_c_kernel<<<num_blocks, threads_per_block, 0, stream>>>(data.data_ptr<float>(), n);
        }
        CHECK_CUDA(cudaGetLastError());
    }
    // Note: No explicit synchronization here - PyTorch benchmark harness handles synchronization
}

void graph_replay(torch::Tensor input, torch::Tensor data, int iterations) {
    validate_buffers(input, data);
    TORCH_CHECK(iterations > 0 && iterations <= kMaxGraphIterations, "iterations must fit exactly in float32");
    const c10::cuda::CUDAGuard guard(data.device());
    const int device_id = data.get_device();
    const auto current_stream = at::cuda::getCurrentCUDAStream(device_id);
    
    int n = data.size(0);
    int threads_per_block = 256;
    int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    float* const data_ptr = data.data_ptr<float>();
    const float* const input_ptr = input.data_ptr<float>();

    bool needs_capture = (g_graph_cache.exec == nullptr) ||
                         (g_graph_cache.device != device_id) ||
                         (g_graph_cache.num_elements != n) ||
                         (g_graph_cache.iterations != iterations) ||
                         (g_graph_cache.data_ptr != data_ptr) ||
                         (g_graph_cache.input_ptr != input_ptr);

    if (needs_capture) {
        // Reset any previous cached graph/stream
        g_graph_cache.reset();

        CHECK_CUDA(cudaStreamCreateWithFlags(&g_graph_cache.stream, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;

        try {
            CHECK_CUDA(cudaStreamBeginCapture(g_graph_cache.stream, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < iterations; ++i) {
                kernel_a_kernel<<<num_blocks, threads_per_block, 0, g_graph_cache.stream>>>(
                    input_ptr, data_ptr, n, i);
                kernel_b_kernel<<<num_blocks, threads_per_block, 0, g_graph_cache.stream>>>(data_ptr, n);
                kernel_c_kernel<<<num_blocks, threads_per_block, 0, g_graph_cache.stream>>>(data_ptr, n);
            }
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamEndCapture(g_graph_cache.stream, &graph));
#if CUDART_VERSION >= 12000
            CHECK_CUDA(cudaGraphInstantiateWithFlags(
                &g_graph_cache.exec,
                graph,
                cudaGraphInstantiateFlagAutoFreeOnLaunch));
#else
            CHECK_CUDA(cudaGraphInstantiate(&g_graph_cache.exec, graph, nullptr, nullptr, 0));
#endif
            CHECK_CUDA(cudaGraphUpload(g_graph_cache.exec, g_graph_cache.stream));
            CHECK_CUDA(cudaStreamSynchronize(g_graph_cache.stream));
            CHECK_CUDA(cudaGraphDestroy(graph));
            g_graph_cache.device = device_id;
            g_graph_cache.num_elements = n;
            g_graph_cache.iterations = iterations;
            g_graph_cache.data_ptr = data_ptr;
            g_graph_cache.input_ptr = input_ptr;
        } catch (...) {
            if (graph != nullptr) {
                cudaGraphDestroy(graph);
            }
            g_graph_cache.reset();
            throw;
        }
    }

    if (g_graph_cache.exec == nullptr || g_graph_cache.stream == nullptr) {
        TORCH_CHECK(false, "CUDA graph cache not initialized");
    }

    {
        PROFILE_KERNEL_LAUNCH("graph_replay");
        CHECK_CUDA(cudaGraphLaunch(g_graph_cache.exec, current_stream));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("separate_kernel_launches", &separate_kernel_launches, "Separate kernel launches (baseline)");
    m.def("graph_replay", &graph_replay, "CUDA graph replay (optimized)");
}
