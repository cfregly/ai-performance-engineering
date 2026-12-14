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

# Keep the instrumented binary separate. It must run under Compute Sanitizer.
COMPUTE_SANITIZER ?= compute-sanitizer
.PHONY: diagnose-two-stage-pipeline
diagnose-two-stage-pipeline: two_stage_pipeline.cu ../core/common/nvtx_utils.cuh ../core/common/nvtx_label_utils.cuh $(CUDA_NVTX_DEPS)
	@set -eu; \
	require_options() { \
		tool=$$1; shift; \
		help=$$("$$tool" --help 2>&1) || { echo "Cannot query $$tool: $$help" >&2; exit 1; }; \
		for option do \
			printf '%s\n' "$$help" | grep -Eq "^[[:space:]]*$$option[[:space:]]" || \
				{ echo "$$tool does not support $$option" >&2; exit 1; }; \
		done; \
	}; \
	require_options "$(NVCC)" --fdevice-sanitize --fdevice-time-trace --fdevice-time-trace-granularity; \
	require_options "$(COMPUTE_SANITIZER)" --tool memcheck initcheck --error-exitcode --initcheck-address-space; \
	out="$(CUDA_DIAG_DIR)"; \
	if [ -n "$$out" ]; then mkdir -- "$$out"; else out=$$(mktemp -d); fi; \
	echo "Pipeline diagnostics in $$out"; \
	"$(NVCC)" $(NVCC_FLAGS) -lineinfo --fdevice-time-trace="$$out/device-time-trace.json" \
		--fdevice-time-trace-granularity=1 -lcuda -o "$$out/two_stage_pipeline" "$<" $(CUDA_NVTX_LDFLAGS); \
	test -s "$$out/device-time-trace.json" || { echo "Missing device compiler trace" >&2; exit 1; }; \
	"$(NVCC)" $(NVCC_FLAGS) -lineinfo --fdevice-sanitize=memcheck \
		-lcuda -o "$$out/two_stage_pipeline.memcheck" "$<" $(CUDA_NVTX_LDFLAGS); \
	"$(COMPUTE_SANITIZER)" --tool memcheck --error-exitcode 1 "$$out/two_stage_pipeline.memcheck"; \
	"$(COMPUTE_SANITIZER)" --tool initcheck --initcheck-address-space all --error-exitcode 1 "$$out/two_stage_pipeline"

# Report failures after the sweep so a failed binary cannot hide the remaining results.
CH09_NCU_METRICS := sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum.per_second,dram__bytes_write.sum.per_second

profile-nsys: all
	@echo "Nsight Systems timeline profiling..."
	@status=0; for exe in $(TARGETS); do \
		echo "Profiling $$exe..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt,cudnn,cublas -o nsys_profile_$${exe}_$(ARCH) ./$$exe || status=1; \
	done; exit $$status

profile-ncu: all
	@echo "Nsight Compute kernel profiling..."
	@status=0; for exe in $(TARGETS); do \
		echo "Profiling $$exe..."; \
		ncu --metrics $(CH09_NCU_METRICS) -o ncu_profile_$${exe}_$(ARCH) ./$$exe || status=1; \
	done; exit $$status

profile-hta: all
	@echo "HTA (Holistic Tracing Analysis) profiling..."
	@status=0; for exe in $(TARGETS); do \
		echo "Profiling $$exe..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt,cudnn,cublas,nccl -o hta_profile_$${exe}_$(ARCH) ./$$exe || status=1; \
	done; exit $$status

profile-perf: all
	@echo "Perf system-level profiling..."
	@status=0; for exe in $(TARGETS); do \
		echo "Profiling $$exe with perf..."; \
		perf record -g -o perf.data_$(ARCH)_$$exe ./$$exe && \
		    perf report --stdio -i perf.data_$(ARCH)_$$exe || status=1; \
	done; exit $$status

profile-all: all
	@echo "Comprehensive profiling with all tools..."
	@status=0; for exe in $(TARGETS); do \
		echo "1. Nsight Systems timeline for $$exe..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt -o comprehensive_timeline_$${exe}_$(ARCH) ./$$exe || status=1; \
		echo "2. Nsight Compute kernel analysis..."; \
		ncu --metrics $(CH09_NCU_METRICS) -o comprehensive_kernel_$${exe}_$(ARCH) ./$$exe || status=1; \
		echo "3. Memory profiling..."; \
		nsys profile --force-overwrite=true -t cuda --cuda-memory-usage=true -o comprehensive_memory_$${exe}_$(ARCH) ./$$exe || status=1; \
		echo "4. HTA analysis..."; \
		nsys profile --force-overwrite=true -t cuda,nvtx,osrt,cudnn,cublas,nccl -o comprehensive_hta_$${exe}_$(ARCH) ./$$exe || status=1; \
	done; exit $$status

clean:
	rm -f *_sm100 *_sm103 *_sm120 *_sm121 *_sm122 *_sm123 *.o *.so *.a
	rm -f nsys_profile_* ncu_profile_* hta_profile_* perf.data_* comprehensive_*

$(addsuffix $(SUFFIX),$(FP32_GEMM_TARGETS)) $(addsuffix _verify$(SUFFIX),$(FP32_GEMM_TARGETS)): fp32_gemm_workload.cuh

CUBLASLT_HEURISTIC_TARGETS = optimized_cublaslt_gemm optimized_cublaslt_gemm_fp16 optimized_cublaslt_gemm_fp8 optimized_cublaslt_gemm_fp4 optimized_cublas_gemm_fp4_perchannel
$(addsuffix $(SUFFIX),$(CUBLASLT_HEURISTIC_TARGETS)) $(addsuffix _verify$(SUFFIX),$(CUBLASLT_HEURISTIC_TARGETS)): ../core/common/headers/cublaslt_heuristic.cuh
