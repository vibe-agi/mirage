CXX ?= c++
NVCC ?= nvcc
ARCH ?= sm_121a
RDMA ?= ../../modules/tp2_serving
CUDA_CORE ?= ../../modules/cuda_core
NATIVE_SERVE ?= ../../modules/native_serve
GLM ?= ../../backends/glm53_flash
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic -ffp-contract=off
HEADERS = jangt.hpp moe.hpp ../ergo/ergo_safetensors.hpp
GPU_HEADERS = $(HEADERS) moe_gpu.cuh resident.cuh attention.cuh

.PHONY: all cuda ring test clean
all: k31_probe

k31_probe: probe.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas probe.cpp -o $@

cuda: k31_probe_cuda
ring: k31_probe_ring
K31_FLAGS = -O3 -std=c++20 -arch=$(ARCH) -DK31_CUDA -Werror all-warnings -Xcompiler=-fopenmp,-Wall,-Wextra,-Werror,-ffp-contract=off
k31_probe_cuda: probe.cpp moe_cuda.cu $(HEADERS) moe_gpu.cuh
	$(NVCC) $(K31_FLAGS) probe.cpp moe_cuda.cu -o $@
k31_probe_ring: probe.cpp moe_cuda.cu $(HEADERS) moe_gpu.cuh $(RDMA)/rdma_gather.cu $(wildcard $(RDMA)/rdma_*.hpp)
	$(NVCC) $(K31_FLAGS) -DK31_RING -I$(RDMA) probe.cpp moe_cuda.cu $(RDMA)/rdma_gather.cu -libverbs -lpthread -o $@

test: k31_test
	./k31_test
k31_test: test.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas test.cpp -o $@

kda.o: $(GLM)/cuda/kda.cu
	$(NVCC) $(K31_FLAGS) -I$(GLM)/include -c $< -o $@
k31_attention: attention_test.cu $(GPU_HEADERS) kda.o
	$(NVCC) $(K31_FLAGS) -I$(GLM)/include $< kda.o -o $@
span.o: $(GLM)/cuda/span.cu
	$(NVCC) $(K31_FLAGS) -I$(GLM)/include -c $< -o $@
k31_stage_tensor: EXTRA_NVCC = -DK31_TENSOR
bulk_link.o: bulk_link.cpp bulk_link.hpp $(RDMA)/rdma_gather_plan.hpp
	$(CXX) $(CXXFLAGS) -Werror -I$(RDMA) -c $< -o $@
ifeq ($(shell uname -m),aarch64)
PREFIX_SHA_OBJ = prefix_sha.o
PREFIX_SHA_FLAG = -DMIRAGE_ARM_SHA256
prefix_sha.o: $(NATIVE_SERVE)/arm_sha256.cpp
	$(CXX) $(CXXFLAGS) -Werror -march=armv8-a+crypto -c $< -o $@
endif
k31_stage_roce: EXTRA_NVCC = -DK31_TENSOR -DK31_ROCE $(PREFIX_SHA_FLAG)
k31_stage_roce: EXTRA_LINK = $(PREFIX_SHA_OBJ) bulk_link.o -libverbs -lpthread
k31_stage_roce: bulk_link.o bulk_link.hpp $(PREFIX_SHA_OBJ)
k31_stage k31_stage_tensor k31_stage_roce: stage.cu cold_tensor.cuh tensor_expert.cuh cold.cuh cold_moe.cuh cold_projection.cuh cold_attention.cuh span.o prefix.cuh $(GLM)/include/mirage/backends/glm53_flash/media_core.h batch.cuh grouped.cuh dflash.cuh block.cuh $(GPU_HEADERS) kda.o
	$(NVCC) $(K31_FLAGS) $(EXTRA_NVCC) -I$(GLM)/include stage.cu kda.o span.o $(EXTRA_LINK) -lcublas -o $@
k31_vision: vision.cu resident.cuh moe_gpu.cuh $(HEADERS)
	$(NVCC) $(K31_FLAGS) $< -lcublas -o $@

# The TP worker and its KDA kernels share CUDA's per-thread stream.
# PP builds retain their own kda.o and stream semantics.
TP_FLAGS = $(K31_FLAGS) -DK31_TENSOR --default-stream per-thread -I$(GLM)/include -I$(RDMA)
tp_kda.o: $(GLM)/cuda/kda.cu
	$(NVCC) $(TP_FLAGS) -c $< -o $@
tp_span.o: $(GLM)/cuda/span.cu
	$(NVCC) $(TP_FLAGS) -c $< -o $@
tp_gather.o: $(RDMA)/rdma_gather.cu $(wildcard $(RDMA)/rdma_*.hpp)
	$(NVCC) $(TP_FLAGS) -c $< -o $@
k31_tp: tp_decode.cu prefix.cuh $(GLM)/include/mirage/backends/glm53_flash/media_core.h $(PREFIX_SHA_OBJ) tp_model.cuh tp_prefill.cuh cold_tensor.cuh tensor_expert.cuh cold.cuh cold_moe.cuh cold_projection.cuh cold_attention.cuh batch.cuh grouped.cuh dflash.cuh block.cuh $(GPU_HEADERS) tp_kda.o tp_span.o tp_gather.o
	$(NVCC) $(TP_FLAGS) $(PREFIX_SHA_FLAG) $< $(PREFIX_SHA_OBJ) tp_kda.o tp_span.o tp_gather.o -lcublas -libverbs -lpthread -o $@

V2_FLAGS = -O3 -std=c++20 -gencode arch=compute_$(ARCH:sm_%=%),code=$(ARCH) -DK31_CUDA -DK31_TENSOR -Werror all-warnings -Xcompiler=-fopenmp,-Wall,-Wextra,-Werror,-ffp-contract=off --default-stream per-thread -I$(GLM)/include -I$(RDMA) -I$(CUDA_CORE)
v2_gemv4.o: $(GLM)/cuda/gemv4.cu $(GLM)/include/mirage/backends/glm53_flash/gemv4.h $(GLM)/include/mirage/backends/glm53_flash/pdl.cuh
	$(NVCC) $(V2_FLAGS) -c $< -o $@
rdma_fabric.o: $(RDMA)/rdma_fabric.cu $(RDMA)/rdma_fabric.hpp $(wildcard $(RDMA)/rdma_*.hpp)
	$(NVCC) $(V2_FLAGS) -c $< -o $@
k31_v2: k31_v2.cu v2_router_row.hpp v2_turn_cache.hpp v2_sampling.hpp v2_kernels.cuh v2_dsa.cuh v2_dflash.cuh v2_prefill.cuh $(RDMA)/rdma_fabric.hpp $(wildcard $(CUDA_CORE)/*.cuh) $(HEADERS) $(GLM)/include/mirage/backends/glm53_flash/media_core.h $(GLM)/include/mirage/backends/glm53_flash/pdl.cuh $(GLM)/include/mirage/backends/glm53_flash/kda.h $(GLM)/include/mirage/backends/glm53_flash/gemv4.h $(wildcard $(RDMA)/rdma_*.hpp) $(PREFIX_SHA_OBJ) tp_kda.o tp_span.o v2_gemv4.o rdma_fabric.o
	$(NVCC) $(V2_FLAGS) $(PREFIX_SHA_FLAG) $< $(PREFIX_SHA_OBJ) tp_kda.o tp_span.o v2_gemv4.o rdma_fabric.o -lcublas -libverbs -lpthread -o $@
k31_v2_repack: k31_v2_repack.cu $(HEADERS) $(wildcard $(RDMA)/rdma_*.hpp) tp_gather.o
	$(NVCC) $(V2_FLAGS) $< tp_gather.o -libverbs -lpthread -o $@
v2_kda_chunk_invariance_test: v2_kda_chunk_invariance_test.cu v2_prefill.cuh v2_dsa.cuh v2_kernels.cuh $(RDMA)/rdma_fabric.hpp $(wildcard $(CUDA_CORE)/*.cuh) $(HEADERS) $(GLM)/include/mirage/backends/glm53_flash/pdl.cuh
	$(NVCC) $(V2_FLAGS) $< -lcublas -o $@
v2_blas_chunk_invariance_test: v2_blas_chunk_invariance_test.cu v2_prefill.cuh v2_dsa.cuh v2_kernels.cuh $(RDMA)/rdma_fabric.hpp $(wildcard $(CUDA_CORE)/*.cuh) $(HEADERS) $(GLM)/include/mirage/backends/glm53_flash/pdl.cuh
	$(NVCC) $(V2_FLAGS) $< -lcublas -o $@

clean:
	rm -f k31_tp k31_v2 k31_v2_repack v2_kda_chunk_invariance_test v2_blas_chunk_invariance_test tp_kda.o tp_span.o tp_gather.o v2_gemv4.o rdma_fabric.o
	rm -f k31_probe k31_probe_cuda k31_probe_ring k31_test kda.o span.o bulk_link.o prefix_sha.o k31_stage_roce k31_attention k31_stage k31_stage_tensor k31_vision
