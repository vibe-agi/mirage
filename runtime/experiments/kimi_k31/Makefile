CXX ?= c++
NVCC ?= nvcc
ARCH ?= sm_121a
RDMA ?= ../../modules/tp2_serving
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic -ffp-contract=off
HEADERS = jangt.hpp moe.hpp ../ergo/ergo_safetensors.hpp

.PHONY: all cuda ring test clean
all: k31_probe

k31_probe: probe.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas probe.cpp -o $@

cuda: k31_probe_cuda
ring: k31_probe_ring
K31_FLAGS = -O3 -std=c++20 -arch=$(ARCH) -DK31_CUDA -Werror all-warnings -Xcompiler=-fopenmp,-Wall,-Wextra,-Werror,-ffp-contract=off
k31_probe_cuda: probe.cpp moe_cuda.cu $(HEADERS)
	$(NVCC) $(K31_FLAGS) probe.cpp moe_cuda.cu -o $@
k31_probe_ring: probe.cpp moe_cuda.cu $(HEADERS) $(RDMA)/rdma_gather.cu $(wildcard $(RDMA)/rdma_*.hpp)
	$(NVCC) $(K31_FLAGS) -DK31_RING -I$(RDMA) probe.cpp moe_cuda.cu $(RDMA)/rdma_gather.cu -libverbs -lpthread -o $@

test: k31_test
	./k31_test
k31_test: test.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas test.cpp -o $@

clean:
	rm -f k31_probe k31_probe_cuda k31_probe_ring k31_test
