// Compile the actual production adapter with only its external CUDA SDK faked.
#define MIRAGE_CUDA_GRAPH_RUNTIME 1
#include "../../cuda_runtime_api.cpp"
