// A real stdio child for CPU transport interoperability, not a numerical oracle.
#include <deque>
#include <iostream>
#include <string>
#include <utility>
#include <fstream>
#include <memory>
#include <string_view>
#include <vector>

#include "cursor_backend_service.hpp"
#ifdef MIRAGE_CURSOR_TARGET_FIXTURE
#include "target_manifest.hpp"
#endif

namespace s = mirage::model_service;
namespace {
class CpuSlot final : public s::SlotModel {
 public:
  s::JointExecutor* executor{};
  std::uint64_t generation{1};
  std::size_t scalar_calls{};
  s::JointExecutor* joint_executor() const noexcept override { return executor; }
  std::optional<s::JointStateSnapshot> joint_state() const override {
    return s::JointStateSnapshot{generation, tokens_.size(), max_positions(), true};
  }
  std::uint64_t max_positions() const override { return 1048576; }
  std::size_t max_run_tokens() const override { return 256; }
  bool supports_sampling() const override { return true; }
  bool supports_fork() const override { return true; }
  // D3 (--multi N): every forward also precomputes the next (feed, token) pairs of its own
  // function (0..5 of them, by position), which later one-token runs with exactly those feeds
  // serve without a forward, as a verify's accepted rows: the stream is the plain one.
  bool multi{};
  void reset() override { tokens_.clear(); ahead_.clear(); ++generation; }
  bool output_ready(std::int64_t feed) const override { return !ahead_.empty() && ahead_.front().first == feed; }
  std::uint64_t truncate(std::uint64_t position) override {
    ahead_.clear();
    tokens_.resize(position);
    ++generation;
    return position;
  }
  std::uint64_t fork_from(s::SlotModel& source, std::uint64_t position) override {
    ahead_.clear();
    const auto& tokens = static_cast<CpuSlot&>(source).tokens_;
    tokens_.assign(tokens.begin(), tokens.begin() + position);
    ++generation;
    return position;
  }
  void set_sampling(const s::SamplingParams& sampling) override { ahead_.clear(); sampling_ = sampling; }
  std::int64_t run(std::span<const std::int64_t> tokens, bool want) override {
    if (multi && want && tokens.size() == 1 && output_ready(tokens[0])) {
      tokens_.push_back(tokens[0]);
      const auto served = ahead_.front().second;
      ahead_.pop_front();
      return served;
    }
    ++scalar_calls;
    const auto result = consume(tokens);
    if (multi && want) {
      auto history = tokens_;
      auto feed = result;
      for (std::size_t j = 0; j < tokens_.size() % 6; ++j) {
        history.push_back(feed);
        const auto token = next_of(history);
        ahead_.emplace_back(feed, token);
        feed = token;
      }
    }
    return result;
  }
  std::int64_t consume(std::span<const std::int64_t> tokens) {
    if (tokens.empty() || tokens.size() > max_run_tokens() ||
        tokens.size() > max_positions() - tokens_.size())
      throw std::runtime_error("CPU fixture extent differs");
    ahead_.clear();
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    return next_of(tokens_);
  }
  // Position/seed dependent sampling; each physical slot owns its history.
  std::int64_t next_of(const std::vector<std::int64_t>& history) const {
    auto digest = s::history_digest_seed;
    for (auto token : history) digest = s::history_digest_push(digest, token);
    return 2 + ((digest ^ sampling_.seed ^ history.size()) % 1022);
  }

 private:
  std::vector<std::int64_t> tokens_;
  std::deque<std::pair<std::int64_t, std::int64_t>> ahead_;
  s::SamplingParams sampling_;
};
class CpuJoint final : public s::JointExecutor {
 public:
  std::vector<std::unique_ptr<CpuSlot>>& slots;
  std::size_t limit, calls{}, rows{};
  bool healthy{true}, bad_last{};
  CpuJoint(std::vector<std::unique_ptr<CpuSlot>>& slots, std::size_t limit) : slots(slots), limit(limit) {}
  std::size_t max_rows() const noexcept override { return limit; }
  void validate(std::span<const s::JointDecodeRow> batch) override {
    if (!healthy || batch.size() < 2 || batch.size() > limit) throw std::runtime_error("CPU joint admission");
    for (const auto& row : batch) {
      const auto state = slots.at(row.slot)->joint_state();
      if (row.generation != state->generation || row.position != state->position)
        throw std::runtime_error("CPU joint state differs");
    }
  }
  s::JointDecodeResult run(std::span<const s::JointDecodeRow> batch) override {
    validate(batch); ++calls; rows += batch.size();
    s::JointDecodeResult result; result.count = batch.size();
    for (std::size_t i = 0; i < batch.size(); ++i) {
      const auto& row = batch[i];
      auto& slot = *slots.at(row.slot); slot.set_sampling(row.sampling);
      result.rows[i] = {row.slot, row.generation, row.position + 1, slot.consume(std::span(&row.token, 1))};
    }
    if (bad_last) ++result.rows[batch.size() - 1].position;
    return result;
  }
  void poison() noexcept override { healthy = false; }
};
}  // namespace
int main(int argc, char** argv) {
  try {
    std::size_t count = 2, joint_rows = 0;
    std::string stats_file;
#ifdef MIRAGE_CURSOR_TARGET_FIXTURE
    std::string target_fixture;
    bool admitted_target_info = false;
#endif
    bool bad_last = false;
    std::size_t multi = 0;
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "--bad-last-row") { bad_last = true; continue; }
#ifdef MIRAGE_CURSOR_TARGET_FIXTURE
      if (arg == "--admitted-target-info") { admitted_target_info = true; continue; }
#endif
      if (++i == argc) throw std::runtime_error("missing CPU fixture argument");
      if (arg == "--target-fixture") {
#ifdef MIRAGE_CURSOR_TARGET_FIXTURE
        target_fixture = argv[i]; continue;
#else
        throw std::runtime_error("target fixtures require the integrated V4.1 test build");
#endif
      }
      if (arg == "--stats-file") { stats_file = argv[i]; continue; }
      if (arg == "--multi") {  // D3: N tokens per advance (2..32)
        const std::string value(argv[i]);
        if (value.empty() || value.size() > 2 || value.find_first_not_of("0123456789") != std::string::npos)
          throw std::runtime_error("invalid CPU fixture multi");
        multi = std::stoul(value);
        if (multi < 2 || multi > 32) throw std::runtime_error("invalid CPU fixture multi");
        continue;
      }
      const std::string_view value(argv[i]);
      if (value.size() != 1 || value[0] < '0' || value[0] > '8') throw std::runtime_error("invalid CPU fixture count");
      const auto n = static_cast<std::size_t>(value[0] - '0');
      if (arg == "--slots" && n >= 1) count = n;
      else if (arg == "--joint-rows" && n != 1) joint_rows = n;
      else throw std::runtime_error("unknown CPU fixture argument");
    }
    if (joint_rows > count) throw std::runtime_error("joint width exceeds slots");
    if (multi && joint_rows) throw std::runtime_error("multi-token advances are schema 3 only");
    std::vector<std::unique_ptr<CpuSlot>> storage;
    CpuJoint executor(storage, joint_rows);
    executor.bad_last = bad_last;
    std::vector<s::SlotModel*> slots;
    for(std::size_t slot=0;slot<count;++slot) {
      storage.push_back(std::make_unique<CpuSlot>());
      storage.back()->executor = joint_rows ? &executor : nullptr;
      storage.back()->multi = multi != 0;
      slots.push_back(storage.back().get());
    }
    s::SessionEngine engine(slots, 1024);
    s::SessionBackendInfo info{"cursor-cpu-fixture", 1024,
                             std::vector<std::uint64_t>(count,1048576), true, 256};
    info.max_output_tokens = multi;
#ifdef MIRAGE_CURSOR_TARGET_FIXTURE
    if (admitted_target_info && target_fixture.empty())
      throw std::runtime_error("admitted target info requires a target fixture");
    if (!target_fixture.empty()) {
      // CPU arithmetic child coverage only: no executable-byte authentication.
      const auto p = mirage::experiments::deepseek_v41::serve::read_target_manifest(target_fixture);
      if (admitted_target_info) {
        info.model_id = p.model_id;
        info.vocab_size = 129280;
      }
      info.provenance = s::SessionBackendInfo::PairProvenance{
          p.schema_version, "mirage.v41.target", p.model_id, p.source_revision, p.kernel_id,
          p.target_sm, p.code_arch, p.overlay_sha256, p.quantization_id, p.build_id,
          p.layout_sha256, p.served_model, p.package_sha256, p.activation_sha256,
          p.block_bytes, p.workspace_bytes_per_token, p.release_build_id, p.architecture_profile, p.composition_sha256, p.source_layout_sha256};
    }
#endif
    struct Stats {
      CpuJoint& executor;
      const std::string& path;
      ~Stats() {
        std::size_t scalar = 0;
        for (const auto& slot : executor.slots) scalar += slot->scalar_calls;
        if (!path.empty()) {
          std::ofstream out(path);
          out << "{\"joint_calls\":" << executor.calls << ",\"joint_rows\":" << executor.rows
              << ",\"scalar_calls\":" << scalar << "}\n";
        }
      }
    } stats{executor, stats_file};
    if (joint_rows) s::serve_joint_cursor_stdio(engine, executor, info, std::cin, std::cout);
    else s::serve_cursor_stdio(engine, info, std::cin, std::cout);
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "cursor CPU backend failed: " << failure.what() << '\n';
    return 1;
  }
}
