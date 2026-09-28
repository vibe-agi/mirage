#include "io_engine.hpp"

namespace mirage::detail {

std::unique_ptr<IoEngine> make_direct_pread_engine(
    const std::vector<BoundPackage>& packages);
std::unique_ptr<IoEngine> make_io_uring_direct_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    void* arena,
    std::size_t arena_bytes);

std::unique_ptr<IoEngine> create_io_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    void* arena,
    const std::size_t arena_bytes) {
  if (settings.io_mode == IoMode::direct_pread) {
    return make_direct_pread_engine(packages);
  }
  return make_io_uring_direct_engine(settings, packages, arena, arena_bytes);
}

}  // namespace mirage::detail
