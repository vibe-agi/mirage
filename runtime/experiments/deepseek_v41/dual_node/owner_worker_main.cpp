#include "cluster_store.hpp"

#include <iostream>
#include <stdexcept>

int main(const int argc, char** argv) {
  try {
    if (argc != 4) {
      throw std::runtime_error(
          "usage: owner_worker ACTIVATION DEPLOYMENT KEY");
    }
    return mirage::experiments::deepseek_v41::dual_node::run_owner_worker(
        argv[1], argv[2], argv[3]);
  } catch (const std::exception& error) {
    std::cerr << "deepseek_owner_worker_failed=" << error.what() << '\n';
    return 1;
  }
}
