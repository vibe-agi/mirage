#include "cluster_store.hpp"
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
#include "peer_connection.hpp"
#endif
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>
int main(int argc,char** argv){
  try{
    if(argc!=6
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
       && argc!=10
#endif
       )throw std::runtime_error("usage: owner_worker ACTIVATION AOT DEPLOYMENT KEY RANK"
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
          " [SHARED_PACKAGE SHARED_RECEIPT_SHA256 SHARED_W13_AOT SHARED_W2_AOT]"
#endif
       );
    std::string_view text(argv[5]);std::uint32_t rank{};
    auto parsed=std::from_chars(text.data(),text.data()+text.size(),rank);
    if(parsed.ec!=std::errc{} || parsed.ptr!=text.data()+text.size())throw std::runtime_error("invalid owner rank");
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
    if(argc==10)return mirage::experiments::glm_moe_dsa::dual_node::run_owner_worker_shared(
        argv[1],argv[2],argv[3],argv[4],rank,argv[6],
        mirage::experiments::glm_moe_dsa::dual_node::parse_digest(argv[7]),argv[8],argv[9]);
#endif
    return mirage::experiments::glm_moe_dsa::dual_node::run_owner_worker(argv[1],argv[2],argv[3],argv[4],rank);
  }catch(const std::exception& e){std::cerr<<"owner_worker_failed="<<e.what()<<'\n';return 1;}
}
