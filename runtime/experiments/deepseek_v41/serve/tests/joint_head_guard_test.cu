#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
extern "C" cudaError_t mirage_v41_bindings_finite_head(const float*,int,int,int,unsigned*,cudaStream_t);
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main() try {
  constexpr int width=3,columns=7,stride=10;
  float* device{};ck(cudaMalloc(&device,2*width*stride*sizeof(float)));
  for(int bad_rank:{-1,0,1}) for(float bad:{std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}) {
    std::array<float,2*width*stride> input{};
    for(int rank=0;rank<2;++rank) for(int r=0;r<width;++r) {
      for(int c=0;c<columns;++c) input[rank*width*stride+r*stride+c]=static_cast<float>(r*columns+c);
      for(int c=columns;c<stride;++c) input[rank*width*stride+r*stride+c]=std::numeric_limits<float>::quiet_NaN();
    }
    for(int rank=0;rank<2;++rank) {unsigned valid=width;std::memcpy(&input[rank*width*stride+columns],&valid,4);}
    if(bad_rank>=0) input[bad_rank*width*stride+(width-1)*stride+columns-1]=bad;
    ck(cudaMemcpy(device,input.data(),sizeof(input),cudaMemcpyHostToDevice));
    for(int rank=0;rank<2;++rank) ck(mirage_v41_bindings_finite_head(device+rank*width*stride,width,columns,stride,
          reinterpret_cast<unsigned*>(device+rank*width*stride+columns),nullptr));
    std::array<float,2*width*stride> output{};ck(cudaMemcpy(output.data(),device,sizeof(output),cudaMemcpyDeviceToHost));
    unsigned valid[2]{};
    for(int rank=0;rank<2;++rank) {
      std::memcpy(valid+rank,&output[rank*width*stride+columns],4);
      const unsigned expected=rank==bad_rank?0:width;
      if(valid[rank]!=expected) throw std::runtime_error("finite guard status differs");
      std::memcpy(&output[rank*width*stride+columns],&input[rank*width*stride+columns],4);
    }
    if(std::memcmp(input.data(),output.data(),sizeof(input)) || std::min(valid[0],valid[1])!=(bad_rank<0?width:0U))
      throw std::runtime_error("finite guard changed logits/padding or rank reduction differs");
  }
  ck(cudaFree(device));std::puts("PASS local finite joint logits, last-row NaN/Inf, padding; real collective propagation is in --joint-decode-gate");return 0;
} catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
