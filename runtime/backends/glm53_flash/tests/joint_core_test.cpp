// CPU checks of joint_core.h (roadmap #3 phase 1): the joint verify command and its every-rank validation, the op
// scope table's joint entry, and the copy layouts the joint graphs record. `joint_core_test --scopes` prints the op
// scope table of slot_core.h (one "op scope" line per op 0 .. 31) for the window analyzer's single-source check.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "mirage/backends/glm53_flash/joint_core.h"

namespace {

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    if (failures <= 30) std::printf("FAIL %s\n", what.c_str());
  }
}
template <class E>
bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const E&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

constexpr int kCmd = 8 + 1024;  // engine.cu kCmdInts
constexpr std::int32_t kTau = 350000;

std::vector<std::int32_t> joint_cmd(std::int32_t m0, std::int32_t m1) {
  std::vector<std::int32_t> c(kCmd, 0);
  glm53_joint::Bank b[2];
  b[0].slot = 0; b[0].mode = m0; b[0].tau_e6 = kTau;
  b[1].slot = 1; b[1].mode = m1; b[1].tau_e6 = kTau;
  glm53_joint::fill_joint(c.data(), b, 2, 2);
  return c;
}

int run_check(const std::vector<std::int32_t>& c, int slots = 2, bool on = true, bool sampling = true, int vrows = 8) {
  return glm53_joint::check_joint(c.data(), kCmd, slots, on, sampling, vrows, kTau);
}

void test_command() {
  for (int m0 = 0; m0 < 2; ++m0)
    for (int m1 = 0; m1 < 2; ++m1) {
      const auto c = joint_cmd(m0, m1);
      const std::string tag = "modes " + std::to_string(m0) + std::to_string(m1);
      check(c[0] == 14 && c[1] == 2 && c[2] == (m0 | (m1 << 1)) && c[3] == 8 && c[4] == 0, tag + ": header");
      check(glm53_slots::command_slot(c.data(), 2) == -1, tag + ": no slot bound");
      check(run_check(c) == glm53_joint::pair_index(m0, m1), tag + ": accepted, its pair graph");
      check(glm53_joint::pair_index(m0, m1) == m0 + 2 * m1, tag + ": pair index");
    }
  using RE = std::runtime_error;
  const auto bad = [&](const std::string& what, const std::function<void(std::vector<std::int32_t>&)>& edit,
                       int slots = 2, bool on = true, bool sampling = true, int vrows = 8) {
    auto c = joint_cmd(0, 1);
    edit(c);
    check(throws<RE>([&] { run_check(c, slots, on, sampling, vrows); }), "refused: " + what);
  };
  const auto none = [](std::vector<std::int32_t>&) {};
  bad("joint graphs off", none, 2, false);
  bad("one slot", none, 1);
  bad("verify width 4", none, 2, true, true, 4);
  bad("a sampled bank without sampling", none, 2, true, false);
  bad("3 banks", [](auto& c) { c[1] = 3; });
  bad("payload words", [](auto& c) { c[3] = 12; });
  bad("bank 0 on slot 1", [](auto& c) { c[8] = 1; });
  bad("bank 1 on slot 0", [](auto& c) { c[12] = 0; });
  bad("bank 1 on slot 2", [](auto& c) { c[12] = 2; });
  bad("mode 2", [](auto& c) { c[9] = 2; });
  bad("cap 4", [](auto& c) { c[14] = 4; });
  bad("tau", [](auto& c) { c[15] = kTau + 1; });
  bad("mode bits differ", [](auto& c) { c[2] = 1; });
  bad("a payload word past the banks", [](auto& c) { c[16] = 7; });
  bad("the last word", [](auto& c) { c[kCmd - 1] = 1; });
  bad("not op 14", [](auto& c) { c[0] = 4; });
  // the header (glm53_slots): a slot word on the joint op, a reserved word
  {
    auto c = joint_cmd(0, 0);
    c[4] = 1;
    check(throws<RE>([&] { glm53_slots::command_slot(c.data(), 2); }), "refused: a slot word on op 14");
    c[4] = 0;
    c[6] = 1;
    check(throws<RE>([&] { glm53_slots::command_slot(c.data(), 2); }), "refused: reserved header word");
  }
  // rank 0 refuses to build a joint command for a slot, or with another bank count
  {
    std::vector<std::int32_t> c(kCmd, 0);
    check(throws<std::logic_error>([&] { glm53_slots::fill_header(c.data(), 14, 2, 0, 8, 0, 2); }),
          "fill_header: op 14 with a slot");
    glm53_joint::Bank b[3];
    check(throws<std::logic_error>([&] { glm53_joint::fill_joint(c.data(), b, 3, 4); }), "fill_joint: 3 banks");
  }
  check(glm53_slots::scope(14) == glm53_slots::Scope::joint, "scope(14) = joint");
  check(glm53_slots::scope(11) == glm53_slots::Scope::slot && glm53_slots::scope(15) == glm53_slots::Scope::slot &&
            glm53_slots::scope(16) == glm53_slots::Scope::invalid,
        "11 and 15 are slot ops; 16 stays invalid");
  check(glm53_joint::tau_word(0.35f) == kTau, "tau word");
}

void test_layouts() {
  // simulate cudaMemcpy2D on host bytes and compare with the direct index math
  const auto copy2d = [](const glm53_joint::Copy2D& x, const char* src, char* dst) {
    for (std::size_t h = 0; h < x.height; ++h) std::memcpy(dst + x.dst_off + h * x.dpitch, src + x.src_off + h * x.spitch, x.width);
  };
  for (int world : {1, 2, 4})
    for (int b = 0; b < 2; ++b) {
      std::vector<float> cands(static_cast<std::size_t>(world) * 16 * 4), bank(static_cast<std::size_t>(world) * 8 * 4, -1.0f);
      for (std::size_t i = 0; i < cands.size(); ++i) cands[i] = static_cast<float>(i);
      copy2d(glm53_joint::cands_bank(b, world), reinterpret_cast<const char*>(cands.data()), reinterpret_cast<char*>(bank.data()));
      bool ok = true;
      for (int w = 0; w < world; ++w)
        for (int r = 0; r < 8; ++r)
          for (int k = 0; k < 4; ++k) ok = ok && bank[(w * 8 + r) * 4 + k] == cands[(w * 16 + 8 * b + r) * 4 + k];
      check(ok, "cands_bank world " + std::to_string(world) + " bank " + std::to_string(b));
    }
  for (int elems : {16, 2048, 6144})
    for (int layers : {1, 30}) {
      const std::size_t n = static_cast<std::size_t>(layers) * 2 * 16 * elems;
      std::vector<std::uint16_t> s0(n), s1(n), want;
      for (std::size_t i = 0; i < n; ++i) { s0[i] = static_cast<std::uint16_t>(i * 7 + 1); s1[i] = static_cast<std::uint16_t>(i * 3 + 2); }
      want = s1;
      for (int l = 0; l < layers; ++l)
        for (int r = 0; r < 8; ++r)
          for (int e = 0; e < elems; ++e)
            want[((static_cast<std::size_t>(l) * 2 + 1) * 16 + r) * elems + e] =
                s0[((static_cast<std::size_t>(l) * 2 + 1) * 16 + 8 + r) * elems + e];
      copy2d(glm53_joint::kda_bank1(elems, layers), reinterpret_cast<const char*>(s0.data()), reinterpret_cast<char*>(s1.data()));
      check(s1 == want, "kda_bank1 elems " + std::to_string(elems) + " layers " + std::to_string(layers));
    }
}

const char* scope_name(glm53_slots::Scope s) {
  switch (s) {
    case glm53_slots::Scope::slot: return "slot";
    case glm53_slots::Scope::engine: return "engine";
    case glm53_slots::Scope::joint: return "joint";
    default: return "invalid";
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--scopes") == 0) {
    for (int op = 0; op < 32; ++op) std::printf("%d %s\n", op, scope_name(glm53_slots::scope(op)));
    return 0;
  }
  test_command();
  test_layouts();
  std::printf("joint_core_test: %s (%d checks, %d failures)\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
  return failures == 0 ? 0 : 1;
}
