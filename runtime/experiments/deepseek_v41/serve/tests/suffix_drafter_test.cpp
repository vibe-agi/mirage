// D1: suffix drafts beside DSpark (serve/suffix_drafter.hpp), host only.
#include "../suffix_drafter.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace tp2 = mirage::tp2_serving;
namespace ds = mirage::experiments::deepseek_v41::serve::dspark;

namespace {

void expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

// Brute force: the longest m <= kMaxMatch such that the last m tokens occur
// ending at an earlier e (most recent e among the longest order that matches).
std::pair<std::size_t, std::size_t> brute(const std::vector<std::int64_t>& t) {
  const auto L = t.size();
  if (L < 2) return {0, 0};
  for (std::size_t o = ds::SuffixIndex::kOrders.size(); o-- > 0;) {
    const auto n = ds::SuffixIndex::kOrders[o];
    if (L < n + 1) continue;
    for (std::size_t e = L - 1; e-- > n - 1;) {
      bool same = true;
      for (std::size_t i = 0; i < n && same; ++i) same = t[e - i] == t[L - 1 - i];
      if (!same) continue;
      std::size_t m = n;
      while (m < ds::SuffixIndex::kMaxMatch && e >= m && t[e - m] == t[L - 1 - m]) ++m;
      return {m, e};
    }
  }
  return {0, 0};
}

void index_matches_brute_force() {
  std::mt19937 rng(7);
  ds::SuffixIndex index;
  std::vector<std::int64_t> shadow;
  for (int step = 0; step < 6000; ++step) {
    const auto r = rng() % 10;
    if (r < 7 || shadow.empty()) {
      // a small alphabet plus copied runs: many repeats of every order
      std::int64_t token;
      if (shadow.size() > 40 && rng() % 3 == 0) token = shadow[rng() % (shadow.size() - 20)];
      else token = static_cast<std::int64_t>(rng() % 6);
      index.append(token);
      shadow.push_back(token);
    } else {
      const auto keep = shadow.size() - std::min<std::size_t>(shadow.size(), rng() % 12);
      index.truncate(keep);
      shadow.resize(keep);
    }
    expect(index.size() == shadow.size(), "index size follows the history");
    const auto got = index.match();
    const auto want = brute(shadow);
    expect(got == want, "match equals brute force at step " + std::to_string(step) + ": got (" +
                            std::to_string(got.first) + "," + std::to_string(got.second) + ") want (" +
                            std::to_string(want.first) + "," + std::to_string(want.second) + ")");
  }
  index.clear();
  expect(index.size() == 0 && index.match().first == 0, "clear empties the index");
  std::cout << "suffix index == brute force (6000 random appends/truncations)\n";
}

// A mock target: greedy "model" = a fixed token sequence (the output to
// produce); the DSpark mock drafts garbage except its first draft.
struct Mock final {
  std::vector<std::int64_t> sequence;  // positions 0..: prompt then output
  std::uint64_t position{};
  std::size_t active{};
  std::uint64_t verify_at{};
  std::size_t verify_rows{};
  std::size_t dspark_right{1};  // DSpark's first `dspark_right` drafts are the target's tokens
  tp2::ReplicaHooks hooks() {
    tp2::ReplicaHooks h;
    h.position = [this] { return position; };
    h.step = [this](std::int64_t, bool) { return sequence.at(++position); };
    h.prefill = [this](std::span<const std::int64_t> tokens, std::span<const std::pair<std::uint64_t, std::int64_t>>) {
      position += tokens.size();
    };
    h.verify = [this](std::span<const std::int64_t> inputs, const std::optional<tp2::SamplingWords>&) {
      verify_at = position;
      verify_rows = inputs.size();
      position += inputs.size();
      std::vector<std::int64_t> drawn;
      for (std::size_t j = 0; j < inputs.size(); ++j) drawn.push_back(sequence.at(verify_at + j + 1));
      return drawn;
    };
    h.commit = [this](std::size_t accepted) { position = verify_at + accepted; };
    h.draft = [this](const tp2::ReplicaDraftRequest& request) {
      tp2::ReplicaDraft d;
      d.count = 5;
      for (std::size_t j = 0; j < 5; ++j) d.drafts[j] = 900000 + static_cast<std::int64_t>(j);
      for (std::size_t j = 0; j < dspark_right; ++j) d.drafts[j] = sequence.at(request.anchor + 2 + j);
      d.confidence.fill(0.0F);
      return d;
    };
    h.draft_truncate = [](std::size_t, std::uint64_t) {};
    h.draft_fork = [](std::size_t, std::size_t, std::uint64_t) {};
    h.draft_clear = [](std::size_t) {};
    return h;
  }
};

// Drives prompt + decode with verify/commit like the replica (k = all drafts).
struct Run final {
  std::size_t forwards{}, tokens{}, suffix_drafts{};
  std::vector<std::vector<std::int64_t>> drafts;
};

Run drive(ds::SuffixMode mode, const std::vector<std::int64_t>& sequence, std::size_t prompt,
          std::size_t dspark_right = 1) {
  const bool suffix_on = mode != ds::SuffixMode::off;
  Mock mock;
  mock.sequence = sequence;
  mock.dspark_right = dspark_right;
  auto hooks = mock.hooks();
  ds::SuffixConfig config;
  config.enabled = suffix_on;
  config.mode = mode;
  ds::SuffixLayer layer(config, 2, [&mock] { return mock.active; });
  layer.install(hooks);
  Run run;
  // the prompt body (all but its last token), then the last prompt token as a step
  hooks.prefill({sequence.data(), prompt - 1}, {});
  auto token = hooks.step(sequence[prompt - 1], true);  // drawn at prompt - 1
  auto anchor = mock.position - 1;
  auto d = hooks.draft({0, anchor, token, 1, true, std::nullopt});
  while (mock.position + tp2::max_draft_rows + 1 < sequence.size()) {
    std::vector<std::int64_t> inputs{token};
    inputs.insert(inputs.end(), d.drafts.begin(), d.drafts.begin() + static_cast<std::ptrdiff_t>(d.count));
    run.drafts.emplace_back(inputs.begin() + 1, inputs.end());
    const auto drawn = hooks.verify(inputs, std::nullopt);
    const auto bound = tp2::accepted_rows(inputs, drawn, drawn.size());
    hooks.commit(bound);
    ++run.forwards;
    run.tokens += bound;
    token = drawn[bound - 1];
    anchor = mock.position - 1;
    d = hooks.draft({0, anchor, token, bound, true, std::nullopt});
    if (d.count != 5 || (dspark_right < 2 && d.drafts[1] != 900001)) ++run.suffix_drafts;
  }
  expect(!suffix_on || layer.history_size(0) == mock.position, "the layer's history follows the session position");
  return run;
}

void copies_are_drafted() {
  // prompt: noise + a 300-token "file"; output: noise, then the file copied
  std::mt19937 rng(11);
  std::vector<std::int64_t> file(300), seq;
  for (auto& t : file) t = 1000 + static_cast<std::int64_t>(rng() % 5000);
  for (int i = 0; i < 50; ++i) seq.push_back(100 + static_cast<std::int64_t>(rng() % 50));
  seq.insert(seq.end(), file.begin(), file.end());
  for (int i = 0; i < 30; ++i) seq.push_back(200 + static_cast<std::int64_t>(rng() % 50));
  const std::size_t prompt = seq.size();
  for (int i = 0; i < 40; ++i) seq.push_back(300 + static_cast<std::int64_t>(rng() % 50));
  seq.insert(seq.end(), file.begin(), file.end());
  for (int i = 0; i < 40; ++i) seq.push_back(400 + static_cast<std::int64_t>(rng() % 50));
  const auto tpf = [](const Run& r) { return static_cast<double>(r.tokens) / static_cast<double>(r.forwards); };
  // replace (2): a weak DSpark (first draft only) is replaced on the copy
  const auto off = drive(ds::SuffixMode::off, seq, prompt);
  const auto on = drive(ds::SuffixMode::replace, seq, prompt);
  const auto on_again = drive(ds::SuffixMode::replace, seq, prompt);
  expect(off.suffix_drafts == 0, "MIRAGE_V41_DSPARK_SUFFIX=0 passes the DSpark drafts through");
  expect(on.drafts == on_again.drafts, "identical calls give identical drafts (rank invariance)");
  std::printf("copy case, replace: tokens/forward DSpark-only %.2f, with suffix %.2f (%zu suffix drafts)\n",
              tpf(off), tpf(on), on.suffix_drafts);
  // 300 copied tokens at <= k_max + 1 per suffix verify: at least half of them suffix steps.
  expect(on.suffix_drafts >= 300 / (2 * (ds::SuffixConfig{}.k_max + 1)) && tpf(on) > tpf(off) * 1.8,
         "the copied file is drafted from the prompt");
  // extend (1): a weak DSpark is left alone; an agreeing DSpark is extended to 7 drafts
  const auto weak = drive(ds::SuffixMode::extend, seq, prompt);
  expect(weak.suffix_drafts == 0 && weak.drafts == off.drafts, "extend never overrides a disagreeing DSpark");
  const auto strong_off = drive(ds::SuffixMode::off, seq, prompt, 5);
  const auto strong = drive(ds::SuffixMode::extend, seq, prompt, 5);
  const auto strong_again = drive(ds::SuffixMode::extend, seq, prompt, 5);
  expect(strong.drafts == strong_again.drafts, "extend: identical calls give identical drafts");
  std::size_t longest = 0;
  for (const auto& d : strong.drafts) longest = std::max(longest, d.size());
  std::printf("copy case, extend: tokens/forward DSpark-only %.2f, extended %.2f (longest draft %zu)\n",
              tpf(strong_off), tpf(strong), longest);
  expect(longest == ds::SuffixConfig{}.k_max && tpf(strong) > tpf(strong_off) * 1.05,
         "an agreeing copy is extended to k_max drafts");
}

void stays_out_of_the_way_without_copies() {
  std::mt19937 rng(5);
  std::vector<std::int64_t> seq;
  for (int i = 0; i < 1200; ++i) seq.push_back(static_cast<std::int64_t>(rng() % 100000));
  const auto off = drive(ds::SuffixMode::off, seq, 200);
  const auto on = drive(ds::SuffixMode::replace, seq, 200);
  const double tpf_off = static_cast<double>(off.tokens) / static_cast<double>(off.forwards);
  const double tpf_on = static_cast<double>(on.tokens) / static_cast<double>(on.forwards);
  std::printf("no-copy case: tokens/forward DSpark-only %.2f, with suffix %.2f (%zu suffix drafts)\n", tpf_off,
              tpf_on, on.suffix_drafts);
  expect(tpf_on >= tpf_off * 0.98, "no copies: the suffix layer does not lose acceptance");
}

void state_hooks_follow_the_target() {
  Mock mock;
  mock.sequence.resize(100);
  for (std::size_t i = 0; i < mock.sequence.size(); ++i) mock.sequence[i] = static_cast<std::int64_t>(i % 7);
  auto hooks = mock.hooks();
  ds::SuffixConfig config;
  config.enabled = true;
  ds::SuffixLayer layer(config, 3, [&mock] { return mock.active; });
  layer.install(hooks);
  hooks.prefill({mock.sequence.data(), 40}, {});
  expect(layer.history_size(0) == 40, "prefill feeds the history");
  hooks.draft_fork(0, 2, 30);
  expect(layer.history_size(2) == 30, "fork copies the prefix");
  hooks.draft_truncate(0, 10);
  expect(layer.history_size(0) == 10, "truncate cuts the history");
  hooks.draft_clear(2);
  expect(layer.history_size(2) == 0, "clear empties the history");
  mock.active = 1;
  mock.position = 5;  // a slot the layer never saw from 0: a gap
  hooks.step(1, true);
  expect(layer.history_size(1) == 0 && layer.counters().gaps == 1, "a gap restarts the history");
  // a draft whose anchor lies beyond the history passes DSpark through
  const auto d = hooks.draft({1, 50, 3, 1, true, std::nullopt});
  expect(d.count == 5 && d.drafts[1] == 900001 && layer.counters().short_histories == 1,
         "unknown history: DSpark drafts unchanged");
  std::cout << "state hooks follow the target\n";
}

long rss_kb() {
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (f == nullptr) return -1;
  char line[256];
  long kb = -1;
  while (std::fgets(line, sizeof line, f) != nullptr)
    if (std::sscanf(line, "VmRSS: %ld kB", &kb) == 1) break;
  std::fclose(f);
  return kb;
}

void memory_per_token() {
  std::mt19937 rng(3);
  const auto before = rss_kb();
  {
    ds::SuffixIndex index;
    const std::size_t n = 200000;
    for (std::size_t i = 0; i < n; ++i) index.append(static_cast<std::int64_t>(rng() % 120000));
    const auto after = rss_kb();
    std::printf("suffix index: %zu random tokens -> RSS +%.1f MB (%.0f B/token; sanitizer build overstates)\n", n,
                static_cast<double>(after - before) / 1024.0,
                1024.0 * static_cast<double>(after - before) / static_cast<double>(n));
  }
}

}  // namespace

// D2 T(k) probe: every want-draft is padded to exactly pad_rows drafts with the
// drawn token; outputs cannot change (the mock verify accepts only the target's
// tokens) and two runs pad identically.
void pad_rows_probe() {
  std::mt19937 rng(9);
  std::vector<std::int64_t> seq;
  for (int i = 0; i < 600; ++i) seq.push_back(static_cast<std::int64_t>(rng() % 100000));
  for (const std::size_t pad : {std::size_t{10}, std::size_t{15}}) {
    Mock mock;
    mock.sequence = seq;
    auto hooks = mock.hooks();
    ds::SuffixConfig config;
    config.enabled = true;
    config.pad_rows = pad;
    ds::SuffixLayer layer(config, 1, [&mock] { return mock.active; });
    layer.install(hooks);
    hooks.prefill({seq.data(), 199}, {});
    auto token = hooks.step(seq[199], true);
    auto d = hooks.draft({0, mock.position - 1, token, 1, true, std::nullopt});
    std::size_t verifies = 0, tokens = 0;
    while (mock.position + tp2::max_draft_rows + 1 < seq.size()) {
      expect(d.count == pad, "the reply is padded to pad_rows drafts");
      for (std::size_t j = 0; j < pad; ++j) expect(d.drafts[j] >= 0, "padded drafts are valid ids");
      std::vector<std::int64_t> inputs{token};
      inputs.insert(inputs.end(), d.drafts.begin(), d.drafts.begin() + static_cast<std::ptrdiff_t>(d.count));
      const auto drawn = hooks.verify(inputs, std::nullopt);
      const auto bound = tp2::accepted_rows(inputs, drawn, drawn.size());
      hooks.commit(bound);
      // every accepted row is the target's own token (exactness)
      for (std::size_t r = 0; r < bound; ++r) expect(drawn[r] == seq.at(mock.verify_at + r + 1), "exact rows");
      ++verifies;
      tokens += bound;
      token = drawn[bound - 1];
      d = hooks.draft({0, mock.position - 1, token, bound, true, std::nullopt});
    }
    std::printf("pad_rows=%zu: %zu verifies at %zu rows, %.2f tokens/verify (random tokens: DSpark's first draft only)\n",
                pad, verifies, pad + 1, static_cast<double>(tokens) / static_cast<double>(verifies));
  }
  std::cout << "pad_rows probe pads every reply\n";
}

int main() {
  index_matches_brute_force();
  pad_rows_probe();
  state_hooks_follow_the_target();
  copies_are_drafted();
  stays_out_of_the_way_without_copies();
  memory_per_token();
  std::cout << "suffix drafter tests PASS\n";
  return 0;
}
