CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -fopenmp -Wall -Wextra -Wno-unused-function

all: ergo_phase0_probe

ergo_phase0_probe: ergo_phase0_probe.cpp ergo_safetensors.hpp ergo_exl3_upstream.hpp ../exl3/exl3_core.cuh
	$(CXX) $(CXXFLAGS) ergo_phase0_probe.cpp -o ergo_phase0_probe

clean:
	rm -f ergo_phase0_probe
