#pragma once
#include "nvfp4_projection.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace nvprobe {
using namespace mirage::backends::deepseek_v41_ffn;
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
struct Device {
 void* ptr{};size_t bytes;
 explicit Device(size_t n):bytes(n){check(cudaMalloc(&ptr,n));check(cudaMemset(ptr,0,n));}
 ~Device(){cudaFree(ptr);} Device(const Device&)=delete;
 template<class T>T* as(){return static_cast<T*>(ptr);}
 void upload(const void* p,size_t n){require(n<=bytes,"upload extent");check(cudaMemcpy(ptr,p,n,cudaMemcpyHostToDevice));}
 template<class T>std::vector<T> read(size_t count){require(count*sizeof(T)<=bytes,"read extent");std::vector<T> h(count);check(cudaMemcpy(h.data(),ptr,count*sizeof(T),cudaMemcpyDeviceToHost));return h;}
};
inline float sf(uint8_t c){require(c<127,"bad E4M3 scale");int e=c>>3,m=c&7;return e?std::ldexp(1.f+m/8.f,e-7):std::ldexp(float(m),-9);}
inline float fp4(uint8_t c){const float t[]={0,.5,1,1.5,2,3,4,6};return std::copysign(t[c&7],c&8?-1.f:1.f);}
inline uint8_t nearest(float v,bool fp8){int maximum=fp8?126:7;v=std::min(v,fp8?448.f:6.f);int best=0;float error=INFINITY;for(int i=0;i<=maximum;++i){float d=std::abs(v-(fp8?sf(i):fp4(i)));if(d<error||(d==error&&(i%2==0))){best=i;error=d;}}return best;}
inline uint8_t code(float v){return nearest(std::abs(v),false)|(std::signbit(v)?8:0);}
inline std::pair<std::vector<uint8_t>,std::vector<uint8_t>> quant(const std::vector<__nv_bfloat16>& x,float global){
 std::vector<uint8_t> q(x.size()/2),s(x.size()/16);
 for(size_t b=0;b<s.size();++b){float mx=0;for(int i=0;i<16;++i)mx=std::max(mx,std::abs(__bfloat162float(x[b*16+i])));s[b]=nearest((mx/6.f)/global,true);float encode=s[b]?1.f/(sf(s[b])*global):0.f;for(int i=0;i<8;++i)q[b*8+i]=code(__bfloat162float(x[b*16+2*i])*encode)|(code(__bfloat162float(x[b*16+2*i+1])*encode)<<4);}
 return {q,s};
}
inline std::vector<uint8_t> readfile(const std::string& path){std::ifstream in(path,std::ios::binary);require(bool(in),"missing input file");return {std::istreambuf_iterator<char>(in),{}};}
inline float scalar(const std::string& path){auto b=readfile(path);require(b.size()==4,"scalar size");float x;std::memcpy(&x,b.data(),4);require(std::isfinite(x)&&x>0,"invalid scalar");return x;}
struct Projection {
 int n,k;float gs,ws;std::vector<uint8_t> weight,scale;
 Device dw,ds,dg,dws;
 Projection(int n_,int k_,std::vector<uint8_t> w,std::vector<uint8_t> s,float g,float w2):n(n_),k(k_),gs(g),ws(w2),weight(std::move(w)),scale(std::move(s)),dw(weight.size()),ds(nvfp4_scale_bytes(n,k)),dg(4),dws(4){
  require(weight.size()==size_t(n)*k/2&&scale.size()==size_t(n)*k/16,"weight shape");
  std::vector<uint8_t> physical(ds.bytes);
  for(int r=0;r<n;++r)for(int b=0;b<k/16;++b){auto offset=nvfp4_scale_offset(r,b,n,k);size_t formula=(r/128)*(k/64)*512+(b/4)*512+(r%32)*16+((r%128)/32)*4+b%4;require(offset==formula,"C++ layout differs from offline permutation");physical[offset]=scale[r*(k/16)+b];}
  dw.upload(weight.data(),weight.size());ds.upload(physical.data(),physical.size());dg.upload(&gs,4);dws.upload(&ws,4);
 }
 Nvfp4ProjectionView view(){return {dw.ptr,ds.ptr,dws.as<float>(),dg.as<float>(),n,k};}
};
inline void oracle(const Projection& p,const std::vector<__nv_bfloat16>& input,const std::vector<__nv_bfloat16>& out){
 auto [q,s]=quant(input,p.gs);double gamma=((p.k+3)*std::ldexp(1.,-24))/(1-(p.k+3)*std::ldexp(1.,-24));
 for(int n=0;n<p.n;++n){double sum=0,abssum=0;for(int k=0;k<p.k;++k){auto ac=(q[k/2]>>(4*(k%2)))&15;auto bc=(p.weight[(n*p.k+k)/2]>>(4*(k%2)))&15;double a=double(fp4(ac))*sf(s[k/16])*p.gs;double b=double(fp4(bc))*sf(p.scale[n*(p.k/16)+k/16])*p.ws;sum+=a*b;abssum+=std::abs(a*b);}double bound=gamma*abssum+std::ldexp(1.,-8)*(std::abs(sum)+gamma*abssum)+std::ldexp(1.,-134);double actual=__bfloat162float(out[n]);if(!std::isfinite(actual)||std::abs(actual-sum)>bound)throw std::runtime_error("FP64 bound failure column="+std::to_string(n)+" actual="+std::to_string(actual)+" oracle="+std::to_string(sum)+" bound="+std::to_string(bound));}
}
inline void hardware(){int count=0;check(cudaGetDeviceCount(&count));require(count>0,"GPU missing: skipped execution is failure");cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,0));require(p.major==12&&p.minor==1,"requires actual SM121");}
}
