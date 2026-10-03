#include "io_engine.hpp"

namespace mirage::detail {

std::unique_ptr<IoEngine> make_direct_pread_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    std::size_t max_identity);
std::unique_ptr<IoEngine> make_io_uring_direct_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    void* arena,
    std::size_t arena_bytes,
    std::size_t max_identity);

std::unique_ptr<IoEngine> create_io_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    void* arena,
    const std::size_t arena_bytes,
    const std::size_t max_identity) {
  if (settings.io_mode == IoMode::direct_pread) {
    return make_direct_pread_engine(settings, packages, max_identity);
  }
  return make_io_uring_direct_engine(settings, packages, arena, arena_bytes,
                                     max_identity);
}

}  // namespace mirage::detail
