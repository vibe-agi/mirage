CXX ?= g++
NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
NVCCFLAGS ?= -O3 -std=c++20 -arch=sm_121

.PHONY: all cpu cuda clean test

all: cpu

cpu: exl3_test

exl3_test: exl3_test.cpp exl3_core.cuh
	$(CXX) $(CXXFLAGS) exl3_test.cpp -o exl3_test

cuda: exl3_test_cuda

exl3_test_cuda: exl3_test.cu exl3_core.cuh
	$(NVCC) $(NVCCFLAGS) exl3_test.cu -o exl3_test_cuda

test: exl3_test
	./exl3_test

clean:
	rm -f exl3_test exl3_test_cuda
