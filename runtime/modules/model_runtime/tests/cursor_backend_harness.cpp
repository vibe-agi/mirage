// A real stdio child for CPU transport interoperability, not a numerical oracle.
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

#include "cursor_backend_service.hpp"

namespace s = mirage::model_service;
namespace {
class CpuSlot final : public s::SlotModel {
 public:
  std::uint64_t max_positions() const override { return 1048576; }
  std::size_t max_run_tokens() const override { return 256; }
  bool supports_sampling() const override { return true; }
  bool supports_fork() const override { return true; }
  void reset() override { tokens_.clear(); }
  std::uint64_t truncate(std::uint64_t position) override {
    tokens_.resize(position);
    return position;
  }
  std::uint64_t fork_from(s::SlotModel& source, std::uint64_t position) override {
    const auto& tokens = static_cast<CpuSlot&>(source).tokens_;
    tokens_.assign(tokens.begin(), tokens.begin() + position);
    return position;
  }
  void set_sampling(const s::SamplingParams& sampling) override { sampling_ = sampling; }
  std::int64_t run(std::span<const std::int64_t> tokens, bool) override {
    if (tokens.empty() || tokens.size() > max_run_tokens() ||
        tokens.size() > max_positions() - tokens_.size())
      throw std::runtime_error("CPU fixture extent differs");
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    auto digest = s::history_digest_seed;
    for (auto token : tokens_) digest = s::history_digest_push(digest, token);
    // Position/seed dependent sampling; each physical slot owns its history.
    return 2 + ((digest ^ sampling_.seed ^ tokens_.size()) % 1022);
  }

 private:
  std::vector<std::int64_t> tokens_;
  s::SamplingParams sampling_;
};
}  // namespace
int main(int argc, char** argv) {
  try {
    std::size_t count=2;
    if(argc!=1) {
      if(argc!=3 || std::string_view(argv[1])!="--slots" ||
          std::string_view(argv[2]).size()!=1 || argv[2][0]<'1' || argv[2][0]>'8')
        throw std::runtime_error("usage: cursor CPU backend [--slots N], N is 1 through 8");
      count=static_cast<std::size_t>(argv[2][0]-'0');
    }
    std::vector<std::unique_ptr<CpuSlot>> storage;
    std::vector<s::SlotModel*> slots;
    for(std::size_t slot=0;slot<count;++slot) {
      storage.push_back(std::make_unique<CpuSlot>());
      slots.push_back(storage.back().get());
    }
    s::SessionEngine engine(slots, 1024);
    s::SessionBackendInfo info{"cursor-cpu-fixture", 1024,
                             std::vector<std::uint64_t>(count,1048576), true, 256};
    s::serve_cursor_stdio(engine, info, std::cin, std::cout);
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "cursor CPU backend failed: " << failure.what() << '\n';
    return 1;
  }
}
