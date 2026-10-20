// Port-only native activation gate. Numerical capture cases are Task11.
#include "pipeline_session.hpp"
#include <charconv>
#include <iostream>
#include <map>

using namespace mirage::experiments::deepseek_v41::serve;
int main(int argc,char** argv) try {
  std::map<std::string,std::string> options;
  for(int i=1;i<argc;i+=2) {
    if(i+1>=argc || !options.emplace(argv[i],argv[i+1]).second) throw std::invalid_argument("gate option/value required");
  }
  if(options.size()!=4 || options.at("--case")!="stage-ports")
    throw std::invalid_argument("usage: --case stage-ports --target TARGET --global-rank 0..3 --activation ACTIVATION");
  unsigned global{};const auto& value=options.at("--global-rank");
  const auto parsed=std::from_chars(value.data(),value.data()+value.size(),global);
  if(parsed.ec!=std::errc{} || parsed.ptr!=value.data()+value.size() || global>3) throw std::invalid_argument("invalid global rank");
  // Admission validates names, ordering, dtype, shape and exact subset before
  // activate_pipeline_rank can allocate a CUDA context, bank or expert arena.
  const auto admitted=admit_pipeline_rank(read_pipeline_target(options.at("--target")),global,options.at("--activation"));
  CollectiveHooks hooks;
  // This case never executes a graph. Fail closed if activation unexpectedly
  // requests a collective; numerical cases must install real TP2 communicators.
  hooks.all_reduce_bf16=[](void*,const void*,void*,std::size_t,void*) noexcept{return false;};
  hooks.all_reduce_fp32=hooks.all_reduce_bf16;hooks.all_gather_fp32=hooks.all_reduce_bf16;
  hooks.abort=[]{};
  auto resources=activate_pipeline_rank(admitted,hooks);
  auto session=resources.runtime.open_session();
  validate_pipeline_ports(resources.spec,session);
  if(session.conversation_state_count()!=4 || session.snapshot().max_positions!=1048576)
    throw std::runtime_error("native pipeline bank geometry differs");
  admitted.verify_unchanged();
  std::cout<<"stage-ports PASS global_rank="<<global<<" inputs="<<session.input_count()
           <<" outputs="<<session.output_count()<<" banks=4 positions=1048576 numerical_acceptance=false\n";
  return 0;
} catch(const std::exception& e) {std::cerr<<"stage-ports FAIL: "<<e.what()<<'\n';return 1;}
