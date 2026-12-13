CXX ?= c++
NVCC ?= nvcc
ARCH ?= sm_121a
RDMA ?= ../../modules/tp2_serving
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
prefix_sha.o: prefix_sha.cpp
	$(CXX) $(CXXFLAGS) -Werror -march=armv8-a+crypto -c $< -o $@
endif
k31_stage_roce: EXTRA_NVCC = -DK31_TENSOR -DK31_ROCE $(PREFIX_SHA_FLAG)
k31_stage_roce: EXTRA_LINK = $(PREFIX_SHA_OBJ) bulk_link.o -libverbs -lpthread
k31_stage_roce: bulk_link.o bulk_link.hpp $(PREFIX_SHA_OBJ)
k31_stage k31_stage_tensor k31_stage_roce: stage.cu cold_tensor.cuh tensor_expert.cuh cold.cuh cold_moe.cuh cold_projection.cuh cold_attention.cuh span.o prefix.cuh $(GLM)/include/mirage/backends/glm53_flash/media_core.h batch.cuh grouped.cuh dflash.cuh block.cuh $(GPU_HEADERS) kda.o
	$(NVCC) $(K31_FLAGS) $(EXTRA_NVCC) -I$(GLM)/include stage.cu kda.o span.o $(EXTRA_LINK) -lcublas -o $@
k31_vision: vision.cu resident.cuh moe_gpu.cuh $(HEADERS)
	$(NVCC) $(K31_FLAGS) $< -lcublas -o $@

clean:
	rm -f k31_probe k31_probe_cuda k31_probe_ring k31_test kda.o span.o bulk_link.o prefix_sha.o k31_stage_roce k31_attention k31_stage k31_stage_tensor k31_vision
