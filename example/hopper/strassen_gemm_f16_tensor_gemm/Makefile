# Makefile for CUTLASS-based GEMM examples

# Variables
SPLIT_COMPILE=1
CUTLASS = ../../../cutlass/include/
CUTLASS_COMMON = ../../../cutlass/examples/common
UTIL_INCLUDE = ../../../cutlass/tools/util/include/
GENCODE = --generate-code=arch=compute_90a,code=[compute_90a,sm_90a]
NVCC_FLAGS = -std=c++20 -O3 -Xptxas -v,-O3 $(GENCODE) --split-compile=$(SPLIT_COMPILE) -lineinfo --expt-relaxed-constexpr -DCUTLASS_VERSIONS_GENERATED -DNDEBUG -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 -DCUTLASS_ENABLE_GDC_FOR_SM100=0 --expt-relaxed-constexpr -ftemplate-backtrace-limit=0 -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED -DCUTLASS_TEST_LEVEL=0 -DCUTLASS_TEST_ENABLE_CACHED_RESULTS=1 -DCUTLASS_CONV_UNIT_TEST_RIGOROUS_SIZE_ENABLED=1 -DCUTLASS_DEBUG_TRACE_LEVEL=0 -DCUTLASS_API_v3 #--keep
INCLUDES = -I $(CUTLASS) -I $(CUTLASS_COMMON) -I $(UTIL_INCLUDE)
STRASSEN_CUTLASS =  -I ../../../include

# Conditional flags based on the compiler

COMPILER = /usr/local/cuda/bin/nvcc
CXXFLAGS = $(NVCC_FLAGS)

# Targets
all: strassen_winograd_presum4_hopper_f16_tensorop_gemm_pingpong \
	strassen_winograd_presum4_hopper_f16_tensorop_gemm_cooperative \
	strassen_winograd_presum4_hopper_f16_tensorop_gemm_cooperative_pingpong \
	strassen_winograd_presum4_hopper_f16_tensorop_gemm_level_2_cooperative \
	strassen_winograd_presum4_hopper_f16_tensorop_gemm_level_2_pingpong \
	strassen_winograd_presum4_hopper_f16_tensorop_gemm_level_2_cooperative_pingpong \
	strassen_winograd_presum4_hopper_bf16_tensorop_gemm_pingpong \
	strassen_winograd_presum4_hopper_bf16_tensorop_gemm_cooperative \
	strassen_winograd_presum4_hopper_bf16_tensorop_gemm_cooperative_pingpong \
	strassen_winograd_presum4_hopper_bf16_tensorop_gemm_level_2_cooperative \
	strassen_winograd_presum4_hopper_bf16_tensorop_gemm_level_2_pingpong \
	strassen_winograd_presum4_hopper_bf16_tensorop_gemm_level_2_cooperative_pingpong \
	strassen_winograd_presum4_hopper_fp8_tensorop_gemm_cooperative \
	strassen_winograd_presum4_hopper_fp8_tensorop_gemm_level_2_cooperative \
	strassen_winograd_presum4_hopper_grouped_gemm_pingpong \
	strassen_winograd_presum4_hopper_grouped_gemm_cooperative \
	strassen_winograd_presum4_hopper_moe_gemm_pingpong \
	strassen_winograd_presum4_hopper_moe_gemm_cooperative \
	strassen_winograd_presum4_hopper_moe_gemm_cooperative_pingpong \
	strassen_winograd_presum4_hopper_moe_gemm_pingpong_strassen \
	strassen_winograd_presum4_hopper_moe_gemm_cooperative_strassen \
	strassen_winograd_presum4_hopper_moe_gemm_cooperative_pingpong_strassen \
	cublas_fp16_gemm_bench

strassen_winograd_presum4_hopper_f16_tensorop_gemm_pingpong: hopper_f16_tensorop_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DPINGPONG -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_f16_tensorop_gemm_cooperative: hopper_f16_tensorop_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_f16_tensorop_gemm_cooperative_pingpong: hopper_f16_tensorop_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE_PINGPONG -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_f16_tensorop_gemm_level_2_cooperative: hopper_f16_tensorop_gemm_level_2.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_f16_tensorop_gemm_level_2_pingpong: hopper_f16_tensorop_gemm_level_2.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DPINGPONG -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_f16_tensorop_gemm_level_2_cooperative_pingpong: hopper_f16_tensorop_gemm_level_2.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE_PINGPONG -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_bf16_tensorop_gemm_pingpong: hopper_f16_tensorop_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DPINGPONG -DTENSOROP_ELEM_BF16

strassen_winograd_presum4_hopper_bf16_tensorop_gemm_cooperative: hopper_f16_tensorop_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DTENSOROP_ELEM_BF16

strassen_winograd_presum4_hopper_bf16_tensorop_gemm_cooperative_pingpong: hopper_f16_tensorop_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE_PINGPONG -DTENSOROP_ELEM_BF16

strassen_winograd_presum4_hopper_bf16_tensorop_gemm_level_2_cooperative: hopper_f16_tensorop_gemm_level_2.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DTENSOROP_ELEM_BF16

strassen_winograd_presum4_hopper_bf16_tensorop_gemm_level_2_pingpong: hopper_f16_tensorop_gemm_level_2.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DPINGPONG -DTENSOROP_ELEM_BF16

strassen_winograd_presum4_hopper_bf16_tensorop_gemm_level_2_cooperative_pingpong: hopper_f16_tensorop_gemm_level_2.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE_PINGPONG -DTENSOROP_ELEM_BF16

strassen_winograd_presum4_hopper_fp8_tensorop_gemm_cooperative: hopper_fp8_gemm_with_blockwise_scaling.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) -Xcompiler=-fopenmp $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_fp8_tensorop_gemm_level_2_cooperative: hopper_fp8_gemm_with_blockwise_scaling_level_2.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) -Xcompiler=-fopenmp $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -lcublas -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DTENSOROP_ELEM_FP16

strassen_winograd_presum4_hopper_grouped_gemm_pingpong: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DPINGPONG -DGROUPED

strassen_winograd_presum4_hopper_grouped_gemm_cooperative: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DGROUPED

strassen_winograd_presum4_hopper_moe_gemm_pingpong: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DPINGPONG -DMOE

strassen_winograd_presum4_hopper_moe_gemm_cooperative: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DMOE

strassen_winograd_presum4_hopper_moe_gemm_cooperative_pingpong: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE_PINGPONG -DMOE

strassen_winograd_presum4_hopper_moe_gemm_pingpong_strassen: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DPINGPONG -DMOE -DSTRASSEN_LAYOUT

strassen_winograd_presum4_hopper_moe_gemm_cooperative_strassen: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE -DMOE -DSTRASSEN_LAYOUT

strassen_winograd_presum4_hopper_moe_gemm_cooperative_pingpong_strassen: hopper_grouped_gemm.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< $(INCLUDES) $(STRASSEN_CUTLASS) -o $@ $(CUDA_LIBS) -DSTRASSEN_FOUR_PRESUM_LEVEL1 -DCOOPERATIVE_PINGPONG -DMOE -DSTRASSEN_LAYOUT

cublas_fp16_gemm_bench: ../../cublas/cublas_fp16_gemm_bench.cu
	$(COMPILER) $(CXXFLAGS_COMMON) $(CXXFLAGS) $< -o $@ -lcublas -lcublasLt -lcudart

# Clean up generated files
clean: 
	rm -f strassen_threadblock_hopper_f16_tensorop_gemm
	rm -f cublas_fp16_gemm_bench
	
