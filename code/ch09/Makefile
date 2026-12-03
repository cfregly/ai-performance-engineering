# Chapter 9 Makefile - Fusion and CUTLASS examples with dual-arch builds

include ../core/common/cuda_arch.mk

NVCC_FLAGS = $(CUDA_NVCC_ARCH_FLAGS) $(CUDA_NVTX_CFLAGS)
SUFFIX = $(TARGET_SUFFIX)
CUTLASS_ROOT := ../third_party/cutlass
CUTLASS_INCLUDES := -I$(CUTLASS_ROOT)/include -I$(CUTLASS_ROOT)/tools/util/include -I$(CUTLASS_ROOT)/examples/common
NATIVE_CAPTURE_HEADER := ../core/common/headers/cuda_capture.cuh
FP32_GEMM_TARGETS = baseline_cublaslt_gemm optimized_cublaslt_gemm baseline_cutlass_gemm optimized_cutlass_gemm

# Build NVCC binaries for all CUDA sources (exclude PyTorch extension sources)
CUDA_SOURCES = $(filter-out tcgen05_basic.cu tcgen05_pipelined.cu, $(wildcard *.cu))
BASE_TARGETS = $(CUDA_SOURCES:.cu=)
TARGETS = $(addsuffix $(SUFFIX), $(BASE_TARGETS))
VERIFY_TARGETS = $(addsuffix _verify$(SUFFIX), $(BASE_TARGETS))

.PHONY: all clean compare b200 gb10 b300 gb300 profile-nsys profile-ncu profile-hta profile-perf profile-all

all: $(TARGETS)
	@echo "Building Chapter 9 examples with $(ARCH) (CUDA $(CUDA_VERSION))"
	@echo "✓ Targeting $(ARCH_NAME)"
	@echo "✓ Built $(words $(BASE_TARGETS)) CUDA examples"

$(addsuffix $(SUFFIX), $(BASE_TARGETS)): %$(SUFFIX): %.cu $(CUDA_NVTX_DEPS) $(NATIVE_CAPTURE_HEADER)
	@echo "Building $@..."
	@if [ "$*" = "cutlass_gemm_example" ] || [ "$*" = "micro_tiling_matmul" ]; then \
		$(NVCC) $(NVCC_FLAGS) -lcublas -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	elif [ "$*" = "baseline_cutlass_gemm" ] || [ "$*" = "optimized_cutlass_gemm" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp16" ] || [ "$*" = "optimized_cutlass_gemm_fp16" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp8" ] || [ "$*" = "optimized_cutlass_gemm_fp8" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp4" ] || [ "$*" = "optimized_cutlass_gemm_fp4" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp4_all_concepts" ] || [ "$*" = "optimized_cutlass_gemm_fp4_all_concepts" ] || \
	     [ "$*" = "baseline_cute_dsl_nvfp4_gemm" ] || [ "$*" = "optimized_cute_dsl_nvfp4_gemm" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp4_perchannel" ] || [ "$*" = "optimized_cutlass_gemm_fp4_perchannel" ]; then \
		$(NVCC) $(NVCC_FLAGS) $(CUTLASS_INCLUDES) -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	elif [ "$*" = "baseline_cublaslt_gemm" ] || [ "$*" = "optimized_cublaslt_gemm" ] || \
	     [ "$*" = "baseline_cublaslt_gemm_fp16" ] || [ "$*" = "optimized_cublaslt_gemm_fp16" ] || \
	     [ "$*" = "baseline_cublaslt_gemm_fp8" ] || [ "$*" = "optimized_cublaslt_gemm_fp8" ] || \
	     [ "$*" = "baseline_cublaslt_gemm_fp4" ] || [ "$*" = "optimized_cublaslt_gemm_fp4" ] || \
	     [ "$*" = "baseline_cublas_gemm_fp4_perchannel" ] || [ "$*" = "optimized_cublas_gemm_fp4_perchannel" ]; then \
		$(NVCC) $(NVCC_FLAGS) -lcublas -lcublasLt -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	else \
		$(NVCC) $(NVCC_FLAGS) -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	fi

$(VERIFY_TARGETS): %_verify$(SUFFIX): %.cu $(CUDA_NVTX_DEPS) $(NATIVE_CAPTURE_HEADER)
	@echo "Building $@ (verify)..."
	@if [ "$*" = "cutlass_gemm_example" ] || [ "$*" = "micro_tiling_matmul" ]; then \
		$(NVCC) $(NVCC_FLAGS) -DVERIFY=1 -lcublas -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	elif [ "$*" = "baseline_cutlass_gemm" ] || [ "$*" = "optimized_cutlass_gemm" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp16" ] || [ "$*" = "optimized_cutlass_gemm_fp16" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp8" ] || [ "$*" = "optimized_cutlass_gemm_fp8" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp4" ] || [ "$*" = "optimized_cutlass_gemm_fp4" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp4_all_concepts" ] || [ "$*" = "optimized_cutlass_gemm_fp4_all_concepts" ] || \
	     [ "$*" = "baseline_cute_dsl_nvfp4_gemm" ] || [ "$*" = "optimized_cute_dsl_nvfp4_gemm" ] || \
	     [ "$*" = "baseline_cutlass_gemm_fp4_perchannel" ] || [ "$*" = "optimized_cutlass_gemm_fp4_perchannel" ]; then \
		$(NVCC) $(NVCC_FLAGS) -DVERIFY=1 $(CUTLASS_INCLUDES) -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	elif [ "$*" = "baseline_cublaslt_gemm" ] || [ "$*" = "optimized_cublaslt_gemm" ] || \
	     [ "$*" = "baseline_cublaslt_gemm_fp16" ] || [ "$*" = "optimized_cublaslt_gemm_fp16" ] || \
	     [ "$*" = "baseline_cublaslt_gemm_fp8" ] || [ "$*" = "optimized_cublaslt_gemm_fp8" ] || \
	     [ "$*" = "baseline_cublaslt_gemm_fp4" ] || [ "$*" = "optimized_cublaslt_gemm_fp4" ] || \
	     [ "$*" = "baseline_cublas_gemm_fp4_perchannel" ] || [ "$*" = "optimized_cublas_gemm_fp4_perchannel" ]; then \
		$(NVCC) $(NVCC_FLAGS) -DVERIFY=1 -lcublas -lcublasLt -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	else \
		$(NVCC) $(NVCC_FLAGS) -DVERIFY=1 -lcuda -o $@ $< $(CUDA_NVTX_LDFLAGS); \
	fi

compare: clean
	@echo "========================================"
	@echo "Building Chapter 9 samples for both architectures..."
	@echo "========================================"
	@set -e; for arch in $(ARCH_LIST); do \
		echo ""; \
		echo ">>> Building $${arch}..."; \
		$(MAKE) ARCH=$${arch} all; \
	done

b200:
	$(MAKE) ARCH=sm_100 clean
	$(MAKE) ARCH=sm_100 all

gb10:
	$(MAKE) ARCH=sm_121 clean
	$(MAKE) ARCH=sm_121 all

b300:
	$(MAKE) ARCH=sm_103 clean
	$(MAKE) ARCH=sm_103 all

gb300:
	$(MAKE) ARCH=sm_103 clean
	$(MAKE) ARCH=sm_103 all

profile-nsys: all
	@echo "Nsight Systems timeline profiling..."
	@for exe in $(TARGETS); do \
		echo "Profiling $$exe..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt,cudnn,cublas -o nsys_profile_$${exe}_$(ARCH) ./$$exe 2>/dev/null || echo "Profiling $$exe failed"; \
	done

profile-ncu: all
	@echo "Nsight Compute kernel profiling..."
	@for exe in $(TARGETS); do \
		echo "Profiling $$exe..."; \
		ncu --metrics achieved_occupancy,warp_execution_efficiency,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram_read_throughput,dram_write_throughput -o ncu_profile_$${exe}_$(ARCH) ./$$exe 2>/dev/null || echo "Profiling $$exe failed"; \
	done

profile-hta: all
	@echo "HTA (Holistic Tracing Analysis) profiling..."
	@for exe in $(TARGETS); do \
		echo "Profiling $$exe..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt,cudnn,cublas,nccl -o hta_profile_$${exe}_$(ARCH) ./$$exe 2>/dev/null || echo "Profiling $$exe failed"; \
	done

profile-perf: all
	@echo "Perf system-level profiling..."
	@for exe in $(TARGETS); do \
		echo "Profiling $$exe with perf..."; \
		perf record -g -o perf.data_$(ARCH)_$$exe ./$$exe || echo "perf failed for $$exe"; \
		perf report -i perf.data_$(ARCH)_$$exe || true; \
	done

profile-all: all
	@echo "Comprehensive profiling with all tools..."
	@for exe in $(TARGETS); do \
		echo "1. Nsight Systems timeline..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt -o comprehensive_timeline_$${exe}_$(ARCH) ./$$exe 2>/dev/null || true; \
		echo "2. Nsight Compute kernel analysis..."; \
		ncu --metrics achieved_occupancy,warp_execution_efficiency,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram_read_throughput,dram_write_throughput -o comprehensive_kernel_$${exe}_$(ARCH) ./$$exe 2>/dev/null || true; \
		echo "3. Memory profiling..."; \
		nsys profile --force-overwrite=true -t cuda,cudamemcpy -o comprehensive_memory_$${exe}_$(ARCH) ./$$exe 2>/dev/null || true; \
		echo "4. HTA analysis..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt,cudnn,cublas,nccl -o comprehensive_hta_$${exe}_$(ARCH) ./$$exe 2>/dev/null || true; \
	done

clean:
	rm -f *_sm100 *_sm103 *_sm120 *_sm121 *_sm122 *_sm123 *.o *.so *.a
	rm -f nsys_profile_* ncu_profile_* hta_profile_* perf.data_* comprehensive_*

$(addsuffix $(SUFFIX),$(FP32_GEMM_TARGETS)) $(addsuffix _verify$(SUFFIX),$(FP32_GEMM_TARGETS)): fp32_gemm_workload.cuh

CUBLASLT_HEURISTIC_TARGETS = optimized_cublaslt_gemm optimized_cublaslt_gemm_fp16 optimized_cublaslt_gemm_fp8 optimized_cublaslt_gemm_fp4 optimized_cublas_gemm_fp4_perchannel
$(addsuffix $(SUFFIX),$(CUBLASLT_HEURISTIC_TARGETS)) $(addsuffix _verify$(SUFFIX),$(CUBLASLT_HEURISTIC_TARGETS)): ../core/common/headers/cublaslt_heuristic.cuh
