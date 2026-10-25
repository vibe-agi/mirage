// J1: JointVerifyDriver (joint_decode_driver.hpp) on a host-only port. One
// verify span over several banks' rows: the per-layer order (Engram, the
// main_hidden export, every bank's attention on its own state, the Window FFN
// of all rows), each row computed from its own bank only, the mandatory
// rollback with per-bank kept rows, and the fail-closed paths (collective
// abort, poisoned driver).
#include "joint_decode_driver.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace sv = mirage::experiments::deepseek_v41::serve;
namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
    ++failures;
  }
}
template <class F> bool throws(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

struct Collective final : sv::CollectivePort {
  std::size_t aborts{}, gathers{};
  std::uint32_t rank() const override { return 0; }
  std::uint32_t world() const override { return 4; }
  void all_reduce_fp32(void*, std::size_t) override {}
  void all_reduce_bf16(void*, std::size_t) override {}
  void all_gather(void*, std::size_t) override { ++gathers; }
  void abort() noexcept override { ++aborts; }
};

// Every row r of bank b carries value[r]; attention adds the bank's own state
// (its slot's history word and the row's absolute position), the FFN adds the
// layer, the head reads the values. A row that read another bank's state or
// position would differ from the closed form below.
struct SpanModel final : sv::JointModelPort {
  std::vector<std::string> events;
  std::array<std::uint64_t, 8> history{101, 202, 303, 404, 505, 606, 707, 808};
  std::array<std::uint64_t, 8> value{};
  std::array<float, 8> logits{};
  std::array<sv::JointSpanBank, 8> banks{};
  std::size_t count{}, width{}, attentions{}, windows{}, exports{}, engrams{}, rollbacks{};
  std::array<std::size_t, 8> kept{};
  bool windows_bound{true}, bad_head{}, banked{};
  int fail_layer{-1};
  std::size_t banked_calls{};

  void joint_span_prepare(std::span<const sv::JointSpanBank> b, std::span<const std::int64_t> tokens) override {
    count = b.size();
    std::copy(b.begin(), b.end(), banks.begin());
    width = tokens.size();
    events.push_back("prepare");
  }
  void joint_span_attention(std::uint32_t layer, std::size_t index, sv::CollectivePort&) override {
    if (static_cast<int>(layer) == fail_layer) throw std::runtime_error("injected attention failure");
    const auto& bank = banks.at(index);
    if (index >= count) throw std::runtime_error("bank index differs");
    for (std::size_t j = 0; j < bank.rows; ++j) value[bank.offset + j] += history[bank.slot] + bank.position + j;
    ++attentions;
    events.push_back("attention" + std::to_string(index));
  }
  // J2: one call over every bank, each bank's rows from its own state.
  bool joint_span_attention_banks(std::uint32_t layer, sv::CollectivePort&) override {
    if (!banked) return false;
    if (static_cast<int>(layer) == fail_layer) throw std::runtime_error("injected attention failure");
    for (std::size_t index = 0; index < count; ++index) {
      const auto& bank = banks.at(index);
      for (std::size_t j = 0; j < bank.rows; ++j) value[bank.offset + j] += history[bank.slot] + bank.position + j;
    }
    ++banked_calls;
    events.push_back("attention_banks");
    return true;
  }
  void joint_span_rollback(std::span<const std::size_t> accepted) override {
    std::copy(accepted.begin(), accepted.end(), kept.begin());
    ++rollbacks;
  }
  void joint_engram(std::uint32_t layer, sv::RowInterval rows, sv::CollectivePort&) override {
    if (rows.begin != 0 || rows.size() != width) throw std::runtime_error("Engram rows differ");
    for (std::size_t r = 0; r < width; ++r) value[r] += layer;
    ++engrams;
    events.push_back("engram");
  }
  void joint_prepare(std::span<const sv::JointModelRow>) override { throw std::runtime_error("joint decode"); }
  void joint_attention(std::uint32_t, std::size_t, const sv::JointModelRow&, sv::CollectivePort&) override {
    throw std::runtime_error("joint decode attention");
  }
  void embed(sv::RowInterval rows, std::span<const std::int64_t> tokens, sv::CollectivePort&) override {
    if (rows.begin != 0 || rows.size() != width || tokens.size() != width) throw std::runtime_error("embed rows");
    for (std::size_t r = 0; r < width; ++r) value[r] = static_cast<std::uint64_t>(tokens[r]);
    events.push_back("embed");
  }
  bool window_layer(std::uint32_t) const override { return windows_bound; }
  void route_device(std::uint32_t, sv::RowInterval rows) override {
    if (rows.begin != 0 || rows.size() != width) throw std::runtime_error("route rows");
  }
  void window(std::uint32_t layer, sv::RowInterval rows) override {
    if (rows.begin != 0 || rows.size() != width) throw std::runtime_error("window rows");
    for (std::size_t r = 0; r < width; ++r) value[r] += 1000 * (layer + 1);
    ++windows;
  }
  void finish_window(std::uint32_t, sv::RowInterval) override { events.push_back("ffn"); }
  void export_main_hidden(std::uint32_t, sv::RowInterval rows, std::size_t row, std::size_t) override {
    if (rows.begin != 0 || rows.size() != width || row != 0) throw std::runtime_error("export rows");
    ++exports;
    events.push_back("export");
  }
  sv::SpanHead span_head(sv::RowInterval rows, std::size_t valid, sv::CollectivePort& p) override {
    if (rows.size() != width || valid != width) throw std::runtime_error("head rows");
    for (std::size_t r = 0; r < width; ++r) logits[r] = static_cast<float>(value[r]);
    p.all_gather(logits.data(), width * sizeof(float));
    events.push_back("head");
    return {{logits.data(), width}, bad_head ? width - 1 : width, sizeof(float)};
  }
  void synchronize() override {}
  void end_span() override { events.push_back("end_span"); }
  // Unused by the joint verify span.
  void engram_prefetch(std::uint64_t, std::span<const std::int64_t>) override { throw std::runtime_error("prefetch"); }
  void begin_chunk(sv::RowInterval) override { throw std::runtime_error("begin_chunk"); }
  void begin_boundary_chunk(sv::RowInterval) override { throw std::runtime_error("boundary"); }
  void read_boundary_rows(sv::RowInterval, std::span<std::byte>, std::span<std::byte>) override {
    throw std::runtime_error("boundary");
  }
  void write_boundary_rows(sv::RowInterval, std::span<const std::byte>, std::span<const std::byte>) override {
    throw std::runtime_error("boundary");
  }
  void engram(std::uint32_t, sv::RowInterval, sv::CollectivePort&) override { throw std::runtime_error("engram"); }
  void attention(std::uint32_t, const sv::AttentionSpan&, sv::CollectivePort&) override {
    throw std::runtime_error("single-bank attention");
  }
  void route(std::uint32_t, std::span<const sv::RowInterval>, std::span<std::uint32_t>) override {
    throw std::runtime_error("route");
  }
  void expert(std::uint32_t, std::uint32_t, const void*) override { throw std::runtime_error("expert set"); }
  void launch(std::uint32_t) override { throw std::runtime_error("launch"); }
  bool predict(std::uint32_t, std::span<const sv::RowInterval>, std::span<std::uint32_t>) override {
    throw std::runtime_error("predict");
  }
  void combine(std::uint32_t, std::span<const sv::RowInterval>, sv::CollectivePort&) override {
    throw std::runtime_error("combine");
  }
  std::uint64_t position() const override { return 0; }
  void set_position(std::uint64_t) override { throw std::runtime_error("the driver never moves a bank"); }
  sv::LogitsView decode(std::int64_t, sv::CollectivePort&) override { throw std::runtime_error("decode"); }
  void route_span(std::uint32_t, sv::RowInterval, std::span<std::uint32_t>, std::span<std::int32_t>) override {
    throw std::runtime_error("route_span");
  }
  void begin_verify(std::uint64_t, std::size_t) override { throw std::runtime_error("single verify"); }
  void rollback_verify(std::size_t) override { throw std::runtime_error("single rollback"); }
  void fence(std::uint32_t) override { throw std::runtime_error("fence"); }
  void wait_fence(std::uint32_t) override { throw std::runtime_error("wait_fence"); }
};

// The value a row must hold: its token, the Engram layers, its own bank's
// state at its own position per layer, the FFN per layer.
std::uint64_t expected(const SpanModel& m, const sv::JointSpanBank& bank, std::size_t j, std::int64_t token) {
  std::uint64_t v = static_cast<std::uint64_t>(token) + 1 + 14;
  for (std::uint32_t layer = 0; layer < 40; ++layer) v += m.history[bank.slot] + bank.position + j + 1000 * (layer + 1);
  return v;
}

void rows_follow_their_own_bank() {
  sv::PrefillConfig config;
  config.world = 4;
  SpanModel m;
  Collective p;
  sv::JointVerifyDriver d(config, m, p, 3);
  const std::array<sv::JointSpanBank, 3> banks{{{2, 9, 500, 4, 0}, {0, 3, 17, 1, 4}, {1, 5, 4000, 3, 5}}};
  const std::array<std::int64_t, 8> tokens{11, 12, 13, 14, 21, 31, 32, 33};
  const auto head = d.run(banks, tokens);
  check(head.usable_rows == 8 && head.logits.data == m.logits.data(), "every row usable, the port's head");
  check(m.attentions == 120 && m.windows == 40 && m.exports == 3 && m.engrams == 2, "40 layers, 3 banks each");
  for (const auto& bank : banks)
    for (std::size_t j = 0; j < bank.rows; ++j)
      check(m.value[bank.offset + j] == expected(m, bank, j, tokens[bank.offset + j]),
            "row " + std::to_string(bank.offset + j) + " computed from its own bank only");
  // Order of layer 0 .. 1: attention of every bank before the layer's FFN.
  const std::vector<std::string> prefix{"prepare", "embed", "attention0", "attention1", "attention2", "ffn",
                                        "engram", "attention0", "attention1", "attention2", "ffn"};
  check(std::equal(prefix.begin(), prefix.end(), m.events.begin()), "per-layer order");
  check(m.events.back() == "end_span" && d.pending(), "the Windows' status read; rows provisional");
  check(throws([&] { d.run(banks, tokens); }), "a second span before the rollback is refused");
  check(throws([&] { d.rollback(std::array<std::size_t, 2>{1, 1}); }), "rollback of another bank count refused");
  check(throws([&] { d.rollback(std::array<std::size_t, 3>{0, 1, 1}); }), "keeping no row refused");
  check(throws([&] { d.rollback(std::array<std::size_t, 3>{5, 1, 1}); }), "keeping more rows than run refused");
  check(d.healthy() && d.pending(), "argument errors leave the provisional span");
  d.rollback(std::array<std::size_t, 3>{2, 1, 3});
  check(!d.pending() && m.rollbacks == 1 && m.kept[0] == 2 && m.kept[1] == 1 && m.kept[2] == 3,
        "per-bank kept rows reach the port");
  check(throws([&] { d.rollback(std::array<std::size_t, 3>{1, 1, 1}); }), "no rollback without a span");
  check(d.stats().calls == 1 && d.stats().banks == 3 && d.stats().rows == 8 && p.aborts == 0, "counters");
  std::puts("joint verify driver: rows follow their own bank");
}

// J2: a port offering the banks call gets one attention call per layer, with
// the same rows as the per-bank calls; a failure inside it fails closed.
void banked_attention() {
  sv::PrefillConfig config;
  config.world = 4;
  const std::array<sv::JointSpanBank, 3> banks{{{2, 9, 500, 4, 0}, {0, 3, 17, 1, 4}, {1, 5, 4000, 3, 5}}};
  const std::array<std::int64_t, 8> tokens{11, 12, 13, 14, 21, 31, 32, 33};
  SpanModel per_bank, banked;
  banked.banked = true;
  Collective p, q;
  sv::JointVerifyDriver a(config, per_bank, p, 3), b(config, banked, q, 3);
  a.run(banks, tokens);
  b.run(banks, tokens);
  check(banked.banked_calls == 40 && banked.attentions == 0 && b.stats().banked_layers == 40 &&
            a.stats().banked_layers == 0 && per_bank.attentions == 120,
        "one banks call per layer instead of one call per bank");
  check(per_bank.value == banked.value, "the banks call's rows equal the per-bank calls'");
  const std::vector<std::string> prefix{"prepare", "embed", "attention_banks", "ffn",
                                        "engram",  "attention_banks", "ffn"};
  check(std::equal(prefix.begin(), prefix.end(), banked.events.begin()), "per-layer order with the banks call");
  b.rollback(std::array<std::size_t, 3>{1, 1, 1});
  SpanModel failing;
  failing.banked = true;
  failing.fail_layer = 3;
  Collective r;
  sv::JointVerifyDriver c(config, failing, r, 3);
  check(throws([&] { c.run(banks, tokens); }) && r.aborts == 1 && !c.healthy(), "a banks call failure fails closed");
  std::puts("joint verify driver: banked attention");
}

void banks_validated_before_work() {
  sv::PrefillConfig config;
  config.world = 4;
  SpanModel m;
  Collective p;
  sv::JointVerifyDriver d(config, m, p, 2);
  const std::array<std::int64_t, 4> tokens{1, 2, 3, 4};
  check(throws([&] { d.run(std::array<sv::JointSpanBank, 1>{{{0, 1, 0, 4, 0}}}, tokens); }), "one bank refused");
  check(throws([&] { d.run(std::array<sv::JointSpanBank, 3>{{{0, 1, 0, 2, 0}, {1, 1, 0, 1, 2}, {2, 1, 0, 1, 3}}},
                           tokens); }),
        "more banks than configured refused");
  check(throws([&] { d.run(std::array<sv::JointSpanBank, 2>{{{0, 1, 0, 2, 0}, {1, 1, 0, 2, 1}}}, tokens); }),
        "overlapping rows refused");
  check(throws([&] { d.run(std::array<sv::JointSpanBank, 2>{{{0, 1, 0, 2, 0}, {0, 1, 0, 2, 2}}}, tokens); }),
        "duplicate banks refused");
  check(throws([&] { d.run(std::array<sv::JointSpanBank, 2>{{{0, 1, 0, 2, 0}, {1, 1, 0, 1, 2}}}, tokens); }),
        "rows not covering the tokens refused");
  check(throws([&] { d.run(std::array<sv::JointSpanBank, 2>{{{0, 0, 0, 2, 0}, {1, 1, 0, 2, 2}}}, tokens); }),
        "a bank without a generation refused");
  check(throws([&] {
          d.run(std::array<sv::JointSpanBank, 2>{{{0, 1, config.max_positions - 1, 2, 0}, {1, 1, 0, 2, 2}}}, tokens);
        }),
        "rows past the capacity refused");
  m.windows_bound = false;
  check(throws([&] { d.run(std::array<sv::JointSpanBank, 2>{{{0, 1, 0, 2, 0}, {1, 1, 0, 2, 2}}}, tokens); }),
        "no joint span without the Windows at every layer");
  check(m.events.empty() && p.aborts == 0 && d.healthy(), "nothing ran, nothing aborted");
  std::puts("joint verify driver: banks validated before work");
}

void failures_fail_closed() {
  sv::PrefillConfig config;
  config.world = 4;
  const std::array<sv::JointSpanBank, 2> banks{{{0, 1, 10, 2, 0}, {1, 1, 20, 2, 2}}};
  const std::array<std::int64_t, 4> tokens{1, 2, 3, 4};
  {
    SpanModel m;
    Collective p;
    sv::JointVerifyDriver d(config, m, p, 2);
    m.fail_layer = 7;
    check(throws([&] { d.run(banks, tokens); }), "an attention failure propagates");
    check(p.aborts == 1 && !d.healthy() && !d.pending(), "the collective aborts, the driver is poisoned");
    m.fail_layer = -1;
    check(throws([&] { d.run(banks, tokens); }), "a poisoned driver refuses work");
    check(d.stats().failures == 1, "failure counted");
  }
  {
    SpanModel m;
    Collective p;
    sv::JointVerifyDriver d(config, m, p, 2);
    m.bad_head = true;
    check(throws([&] { d.run(banks, tokens); }) && p.aborts == 1 && !d.healthy(), "a short head fails closed");
  }
  check(throws([&] {
          SpanModel m;
          Collective p;
          sv::PrefillConfig pipeline = config;
          pipeline.boundary_role = sv::BoundaryRole::producer;
          sv::JointVerifyDriver d(pipeline, m, p, 2);
        }),
        "pipeline stages are refused");
  check(throws([&] {
          SpanModel m;
          Collective p;
          sv::JointVerifyDriver d(config, m, p, 1);
        }),
        "fewer than two banks configured refused");
  std::puts("joint verify driver: failures fail closed");
}

void configuration() {
  check(sv::joint_verify_configuration(3, nullptr) == 0 && sv::joint_verify_configuration(3, "0") == 0, "default off");
  check(sv::joint_verify_configuration(3, "2") == 2 && sv::joint_verify_configuration(3, "3") == 3, "2 or 3 banks");
  check(throws([] { static_cast<void>(sv::joint_verify_configuration(2, "3")); }), "more banks than resident refused");
  for (const char* bad : {"1", "4", "22", "", "x", " 2"})
    check(throws([bad] { static_cast<void>(sv::joint_verify_configuration(3, bad)); }),
          std::string("MIRAGE_V41_JOINT_VERIFY=") + bad + " refused");
  std::puts("joint verify driver: configuration");
}
}  // namespace

int main() {
  rows_follow_their_own_bank();
  banked_attention();
  banks_validated_before_work();
  failures_fail_closed();
  configuration();
  if (failures != 0) return 1;
  std::puts("joint verify driver test passed");
  return 0;
}
