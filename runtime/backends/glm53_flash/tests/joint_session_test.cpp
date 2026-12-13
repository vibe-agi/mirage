// CPU test of the 2-way joint verify's passengers (roadmap #3 phase 1, design §1.7) under the real session engine:
// two slots whose decode bookkeeping is engine.cu GlmSlot's (the same run / truncate / snapshot control flow, the
// passenger helpers of joint_core.h, the shared glm53_slots::SnapPool) on a deterministic fake device, driven through
// model_service::SessionEngine by random interleavings of two concurrent conversations (multi-turn prefix reuse,
// rollback points, D3 multi-token advances, varying input budgets, stop tokens, token budgets, cancels at a token). Every schedule
// runs with the joint verify off and on; each request's emitted tokens and stop reason must be identical, the device
// must always hold the committed history, and every device command must be legal for its state:
//   - a verify reads the device's own anchor register (kOpDraft0 or the previous verify's bonus token), so a passenger
//     whose drafts were not anchored on its pending feed verifies the wrong block and its tokens differ;
//   - a truncate must stay inside the last verify's rows (the KDA states hold nothing older), a restore needs a
//     snapshot of that position owned by the slot.
// A variant whose passenger test ignores the stop rule (budget and stop tokens) must give the same outputs: a wrong
// passenger only wastes a bank.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <cstdio>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "mirage/backends/glm53_flash/joint_core.h"
#include "mirage/backends/glm53_flash/slot_core.h"
#include "session_backend_service.hpp"

namespace ms = mirage::model_service;
namespace gj = glm53_joint;

namespace {

int checks = 0, failures = 0;
void expect(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    if (failures <= 25) std::printf("FAIL %s\n", what.c_str());
  }
}

constexpr std::int64_t kVocab = 64, kEos = 3, kChunk = 16;
constexpr std::size_t kMaxPos = 4096;

std::uint64_t mix(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  return x ^ (x >> 33);
}
// the fake model: the next token after a device history, and how many rows a verify there commits (1 .. 8)
std::int64_t next_token(const std::vector<std::int64_t>& d) {
  std::uint64_t h = d.size();
  for (size_t i = d.size() >= 4 ? d.size() - 4 : 0; i < d.size(); ++i) h = mix(h * 131 + static_cast<std::uint64_t>(d[i]));
  std::int64_t t = static_cast<std::int64_t>(mix(h) % kVocab);
  if (t == kEos && mix(h + 1) % 8 != 0) t = kEos + 1;  // the stop token ~1 in 512: long runs, some early stops
  return t;
}
int commit_rows(const std::vector<std::int64_t>& d) {
  std::uint64_t h = 0x9e37 + d.size();
  for (size_t i = d.size() >= 3 ? d.size() - 3 : 0; i < d.size(); ++i) h = mix(h + static_cast<std::uint64_t>(d[i]));
  return 1 + static_cast<int>(h % gj::kBankRows);
}

// One slot's device state and the commands it accepts (engine.cu's semantics for the decode-relevant ops).
struct FakeDevice {
  std::vector<std::int64_t> d;  // the rows the device holds (positions 0 .. size - 1)
  std::int64_t anchor = -1;     // the first row of the last verify (a truncate stays in [anchor, size])
  std::int64_t anchor_tok = -1; // state + 8: the token the next verify's row 0 is (kOpDraft0 / the last bonus)
  std::string bad;              // the first illegal command
  std::uint64_t verifies = 0, prefilled = 0, restores = 0;
  void fail(const std::string& why) {
    if (bad.empty()) bad = why;
  }
  void reset() { d.clear(); anchor = anchor_tok = -1; }
  void draft0(std::int64_t t) { anchor_tok = t; }
  std::vector<int> verify(std::int64_t p) {  // kOpVerify at position p: rows [anchor_tok, drafts] -> g[0 .. k)
    if (static_cast<std::int64_t>(d.size()) != p) fail("verify at " + std::to_string(p) + " with " + std::to_string(d.size()) + " rows");
    if (anchor_tok < 0) fail("verify without an anchor");
    d.resize(static_cast<size_t>(p));
    d.push_back(anchor_tok);
    const int k = commit_rows(d);
    std::vector<int> g;
    std::vector<std::int64_t> x = d;
    for (int r = 0; r < k; ++r) {
      g.push_back(static_cast<int>(next_token(x)));
      x.push_back(g.back());
    }
    for (int r = 0; r + 1 < k; ++r) d.push_back(g[static_cast<size_t>(r)]);  // the accepted drafts; the bonus is not fed
    anchor = p;
    anchor_tok = g.back();  // the step drafted its next block from the bonus token
    ++verifies;
    return g;
  }
  void truncate(std::int64_t pos, std::int64_t keep) {
    if (anchor < 0 || pos < anchor || pos > static_cast<std::int64_t>(d.size()) || keep != pos - anchor)
      fail("truncate to " + std::to_string(pos) + " (anchor " + std::to_string(anchor) + ", rows " + std::to_string(d.size()) + ")");
    d.resize(static_cast<size_t>(std::max<std::int64_t>(0, pos)));
    anchor_tok = -1;
  }
  void prefill(std::int64_t pos, std::span<const std::int64_t> t) {
    if (static_cast<std::int64_t>(d.size()) != pos) fail("prefill at " + std::to_string(pos));
    d.insert(d.end(), t.begin(), t.end());
    anchor = anchor_tok = -1;
    prefilled += t.size();
  }
};

struct Snapshots {  // Serving::snap: entries every slot shares (owner, rows)
  std::map<int, std::pair<int, std::vector<std::int64_t>>> e;
};

// engine.cu GlmSlot's decode bookkeeping on the fake device (media and sampling off; one prefill command per kChunk).
struct Slot final : ms::SlotModel {
  int id;
  FakeDevice D;
  Snapshots& snaps;
  glm53_slots::SnapPool& pool;
  std::int64_t dev = 0, hist = 0, anchor = -1, drafts_for = -1;
  std::deque<std::pair<std::int64_t, std::int64_t>> ahead;
  std::vector<std::pair<std::int64_t, bool>> marks;
  Slot* partner = nullptr;
  gj::Pending pend;
  bool sloppy = false;  // the passenger test ignores the stop rule
  std::uint64_t joint_steps = 0, passenger_steps = 0;
  Slot(int k, Snapshots& s, glm53_slots::SnapPool& p) : id(k), snaps(s), pool(p) {}
  std::uint64_t max_positions() const override { return kMaxPos; }
  std::size_t max_run_tokens() const override { return kChunk; }
  void end_request() noexcept override { pend.live = false; }
  void set_stop_rule(std::span<const std::int64_t> eos, std::size_t remaining) override { pend.stop_rule(eos, remaining); }
  bool passenger_ready() const {
    if (!sloppy) return gj::passenger_ready(pend, ahead.empty(), hist, dev, kVocab);
    gj::Pending p = pend;
    p.eos.clear();
    p.left = 1;
    return gj::passenger_ready(p, ahead.empty(), hist, dev, kVocab);
  }
  void reset_device() {
    D.reset();
    dev = hist = 0;
    anchor = drafts_for = -1;
    ahead.clear();
    marks.clear();
    pool.forget(id);
    pend.forget();
  }
  void reset() override { reset_device(); }
  void mark_rollback_point(std::uint64_t position, ms::RollbackHint kind) override {
    marks.emplace_back(static_cast<std::int64_t>(position), kind == ms::RollbackHint::shared_prefix);
  }
  void snapshot_here(glm53_slots::SnapTier tier) {
    const glm53_slots::SnapPool::Take t = pool.plan(id, dev, tier);
    if (t.entry < 0) return;
    if (t.copy) {
      pool.release(t.entry);
      snaps.e[t.entry] = {id, D.d};
    }
    pool.commit(t, id, dev, tier);
  }
  void snapshot_here(bool shared) {
    snapshot_here(shared ? glm53_slots::SnapTier::root : glm53_slots::SnapTier::tip);
  }
  std::uint64_t truncate(std::uint64_t n) override {
    ahead.clear();
    marks.clear();
    pend.forget();
    const auto pos = static_cast<std::int64_t>(n);
    pool.drop_after(id, pos);
    if (pos == dev) { hist = dev; return n; }
    if (anchor >= 0 && pos >= anchor && pos <= dev) {
      D.truncate(pos, pos - anchor);
      dev = hist = pos;
      drafts_for = -1;
      return n;
    }
    const int best = pool.best(id, pos);
    if (best < 0) {
      reset_device();
      return 0;
    }
    const std::int64_t at = pool.entry(best).pos;
    const auto it = snaps.e.find(best);
    if (it == snaps.e.end() || it->second.first != id || static_cast<std::int64_t>(it->second.second.size()) != at)
      D.fail("restore of entry " + std::to_string(best) + " at " + std::to_string(at));
    else
      D.d = it->second.second;
    ++D.restores;
    D.anchor = D.anchor_tok = -1;
    dev = hist = at;
    anchor = drafts_for = -1;
    pool.touch(best);
    return static_cast<std::uint64_t>(dev);
  }
  bool output_ready(std::int64_t feed) const override { return !ahead.empty() && ahead.front().first == feed; }
  std::int64_t joint_verify(std::int64_t feed) {  // GlmSlot::joint_verify
    Slot& p = *partner;
    if (drafts_for != feed) D.draft0(feed);
    if (p.drafts_for != p.pend.last_out) p.D.draft0(p.pend.last_out);
    const std::int64_t at_d = dev, at_p = p.dev;
    const std::vector<int> gd = D.verify(at_d), gp = p.D.verify(at_p);  // the joint step: both banks
    p.ahead = gj::ahead_rows(gp.data(), static_cast<int>(gp.size()), p.pend.last_out);
    p.anchor = at_p;
    p.dev = at_p + static_cast<std::int64_t>(gp.size());
    p.drafts_for = gp.back();
    ++p.passenger_steps;
    ahead = gj::ahead_rows(gd.data(), static_cast<int>(gd.size()), -1);
    anchor = at_d;
    dev = at_d + static_cast<std::int64_t>(gd.size());
    hist = at_d + 1;
    drafts_for = gd.back();
    ++joint_steps;
    return gd[0];
  }
  std::int64_t run(std::span<const std::int64_t> ts, bool want) override {
    if (want && ts.size() == 1 && output_ready(ts[0])) {
      ++hist;
      const auto r = ahead.front().second;
      ahead.pop_front();
      pend.returned(r);
      return r;
    }
    ahead.clear();
    if (hist != dev) {
      if (anchor < 0 || hist < anchor) throw std::runtime_error("glm slot: history behind the device state");
      D.truncate(hist, hist - anchor);
      dev = hist;
      drafts_for = -1;
    }
    if (want && ts.size() == 1 && ts[0] >= 0 && ts[0] < kVocab) {
      if (partner && partner->passenger_ready()) {
        const std::int64_t r = joint_verify(ts[0]);
        pend.returned(r);
        return r;
      }
      if (drafts_for != ts[0]) D.draft0(ts[0]);
      const std::int64_t p = dev;
      const std::vector<int> g = D.verify(p);
      const int k = static_cast<int>(g.size());
      ahead = gj::ahead_rows(g.data(), k, -1);
      anchor = p;
      dev = p + k;
      hist = p + 1;
      drafts_for = g[static_cast<size_t>(k - 1)];
      pend.returned(g[0]);
      return g[0];
    }
    for (size_t o = 0; o < ts.size();) {
      std::int64_t n = static_cast<std::int64_t>(std::min<size_t>(kChunk, ts.size() - o));
      for (const auto& m : marks)
        if (m.first > dev && m.first < dev + n) n = m.first - dev;
      const bool last = o + static_cast<size_t>(n) == ts.size();
      D.prefill(dev, ts.subspan(o, static_cast<size_t>(n)));
      dev += n;
      o += static_cast<size_t>(n);
      bool at = false, shared = false, before_root = false;
      for (const auto& m : marks) {
        if (m.first == dev) { at = true; shared = shared || m.second; }
        else if (m.second && m.first > dev) before_root = true;
      }
      if (at) snapshot_here(shared);
      else if (!(want && last) && !(before_root && pool.count(id, glm53_slots::SnapTier::root) == 0) &&
               pool.should_mark_chunk(id, dev))
        snapshot_here(glm53_slots::SnapTier::mark);
    }
    hist = dev;
    anchor = drafts_for = -1;
    if (!want) {
      pend.forget();
      return 0;
    }
    const std::int64_t v = next_token(D.d);
    pend.returned(v);
    return v;
  }
};

std::uint64_t digest(std::span<const std::int64_t> t) {
  std::uint64_t h = ms::history_digest_seed;
  for (const std::int64_t x : t) h = ms::history_digest_push(h, x);
  return h;
}

struct Outcome {
  std::vector<std::vector<std::int64_t>> tokens[2];  // per slot, per request: the emitted tokens
  std::vector<int> stops[2];                         // per slot, per request: the stop reason
  std::uint64_t forwards = 0, joint_steps = 0, passenger_steps = 0, prefilled = 0, restores = 0;
  std::string bad;
};

// One schedule: two conversations (slot 0, slot 1) of pre-drawn requests (independent of the interleaving: a run that
// needs another advance somewhere still asks the same requests), advanced in a random interleaving with random input
// budgets. Outputs are compared per slot.
Outcome play(std::uint64_t seed, bool joint, bool sloppy, bool between = false,
             glm53_slots::SnapConfig snap_cfg = glm53_slots::SnapConfig{}) {
  Snapshots snaps;
  glm53_slots::SnapPool pool(glm53_slots::pool_entries(2, snap_cfg), 2, snap_cfg);
  Slot s0(0, snaps, pool), s1(1, snaps, pool);
  Slot* slot[2] = {&s0, &s1};
  if (joint) {
    s0.partner = &s1;
    s1.partner = &s0;
  }
  s0.sloppy = s1.sloppy = sloppy;
  ms::SessionEngine engine({&s0, &s1}, static_cast<std::uint64_t>(kVocab));
  struct Spec {
    int keep_pct = 0;  // of the history at the start (-1: all of it)
    std::vector<std::int64_t> append;
    std::size_t max_new = 1;
    bool rollback = false;
    int cancel_at = -1;
  };
  std::vector<Spec> specs[2];
  {
    std::mt19937_64 g(seed);
    const auto pick = [&](int lo, int hi) { return static_cast<int>(lo + g() % static_cast<std::uint64_t>(hi - lo + 1)); };
    const int n = pick(3, 6);
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < n; ++i) {
        Spec x;
        x.keep_pct = pick(0, 3) == 0 ? -1 : pick(0, 100);
        for (int t = pick(1, 40); t > 0; --t) x.append.push_back(pick(0, kVocab - 1));
        x.max_new = static_cast<std::size_t>(pick(1, 80));
        x.rollback = pick(0, 2) == 0;
        x.cancel_at = pick(0, 4) == 0 ? pick(0, 30) : -1;
        specs[k].push_back(x);
      }
  }
  std::mt19937_64 rng(seed ^ 0x51ed5c4edULL);  // the interleaving and the budgets
  Outcome out;
  struct Live {
    std::optional<ms::RequestCursorId> id;
    std::vector<std::int64_t> got;
    std::size_t next = 0;
    int cancel_at = -1;
  } live[2];
  const auto start = [&](int k) {
    const Spec& x = specs[k][live[k].next++];
    const std::span<const std::int64_t> h = engine.history(static_cast<size_t>(k));
    const std::size_t keep = x.keep_pct < 0 ? h.size() : h.size() * static_cast<std::size_t>(x.keep_pct) / 100;
    ms::GenerateCommand c{"r" + std::to_string(k) + "." + std::to_string(live[k].next), static_cast<size_t>(k), keep,
                          digest(h.subspan(0, keep)), x.append, {kEos}, x.max_new};
    if (x.rollback && keep + x.append.size() > 2) c.rollback_points = {keep + x.append.size() - 1};
    live[k].id = engine.begin(c);
    live[k].got.clear();
    live[k].cancel_at = x.cancel_at;
  };
  std::atomic_bool no_cancel{false};
  for (int guard = 0; guard < 100000; ++guard) {
    for (int k = 0; k < 2; ++k)
      if (!live[k].id && live[k].next < specs[k].size()) start(k);
    int k = static_cast<int>(rng() % 2);
    if (!live[k].id) k = 1 - k;
    if (!live[k].id) break;
    Live& L = live[k];
    // between: the cancel arrives between advances (the front's disconnect / stop-string cancel: its length depends on
    // the interleaving); else at an exact token (the client stops reading: independent of timing)
    if (between && L.cancel_at >= 0 && static_cast<int>(L.got.size()) >= L.cancel_at) engine.cancel(*L.id);
    ms::GenerateObserver obs;
    obs.token = [&](std::int64_t t) {
      if (!between && L.cancel_at >= 0 && static_cast<int>(L.got.size()) >= L.cancel_at) return false;
      L.got.push_back(t);
      return true;
    };
    const std::size_t budgets[3] = {4, 16, 256};
    const auto r = engine.advance(*L.id, {budgets[rng() % 3], false, 16}, obs, no_cancel);
    if (r) {
      out.tokens[k].push_back(L.got);
      out.stops[k].push_back(static_cast<int>(r->stop));
      L.id.reset();
      const std::span<const std::int64_t> h = engine.history(static_cast<size_t>(k));
      const std::vector<std::int64_t>& d = slot[k]->D.d;
      const bool holds = d.size() >= h.size() && std::equal(h.begin(), h.end(), d.begin());
      if (!holds && out.bad.empty()) out.bad = "slot " + std::to_string(k) + ": the device does not hold the committed history";
    }
  }
  for (Slot* s : slot) {
    if (!s->D.bad.empty() && out.bad.empty()) out.bad = "slot " + std::to_string(s->id) + ": " + s->D.bad;
    out.prefilled += s->D.prefilled;
    out.restores += s->D.restores;
  }
  out.forwards = s0.D.verifies + s1.D.verifies - s0.joint_steps - s1.joint_steps;  // a joint step is one forward
  out.joint_steps = s0.joint_steps + s1.joint_steps;
  out.passenger_steps = s0.passenger_steps + s1.passenger_steps;
  return out;
}

}  // namespace

int main() {
  std::uint64_t solo_forwards = 0, joint_forwards = 0, joint_steps = 0, passenger_steps = 0, requests = 0;
  std::uint64_t solo_prefill = 0, joint_prefill = 0, solo_restores = 0, joint_restores = 0;
  const int schedules = 3000;
  for (int s = 0; s < schedules; ++s) {
    const std::uint64_t seed = 0x5eed0000ULL + static_cast<std::uint64_t>(s);
    const Outcome a = play(seed, false, false), b = play(seed, true, false), c = play(seed, true, true);
    const std::string tag = "schedule " + std::to_string(s);
    expect(a.bad.empty(), tag + " solo: " + a.bad);
    expect(b.bad.empty(), tag + " joint: " + b.bad);
    expect(c.bad.empty(), tag + " joint, stop rule ignored: " + c.bad);
    for (int k = 0; k < 2; ++k) {
      expect(a.tokens[k] == b.tokens[k] && a.stops[k] == b.stops[k], tag + " slot " + std::to_string(k) + ": joint == solo");
      expect(a.tokens[k] == c.tokens[k] && a.stops[k] == c.stops[k],
             tag + " slot " + std::to_string(k) + ": joint (stop rule ignored) == solo");
      requests += a.tokens[k].size();
    }
    solo_forwards += a.forwards;
    joint_forwards += b.forwards;
    joint_steps += b.joint_steps;
    passenger_steps += b.passenger_steps;
    solo_prefill += a.prefilled;
    joint_prefill += b.prefilled;
    solo_restores += a.restores;
    joint_restores += b.restores;
  }
  expect(joint_steps > 0 && passenger_steps == joint_steps, "joint steps happened, one passenger each");
  // cancels between advances: the outputs depend on the interleaving (not compared); every device command stays legal
  // and the device holds the committed history. A passenger's joint step moves its truncate window past the rows its
  // own last verify left (the solo slot only moves it on its next advance): a request that is then cancelled and
  // followed by one keeping a prefix inside the old window restores a snapshot and replays instead of truncating.
  std::uint64_t b_solo_prefill = 0, b_joint_prefill = 0, b_solo_restores = 0, b_joint_restores = 0;
  for (int s = 0; s < schedules; ++s) {
    const std::uint64_t seed = 0xbe7e0000ULL + static_cast<std::uint64_t>(s);
    const Outcome a = play(seed, false, false, true), b = play(seed, true, false, true);
    expect(a.bad.empty() && b.bad.empty(), "between-advance cancels, schedule " + std::to_string(s) + ": " + a.bad + b.bad);
    b_solo_prefill += a.prefilled;
    b_joint_prefill += b.prefilled;
    b_solo_restores += a.restores;
    b_joint_restores += b.restores;
  }
  std::printf("cancels between advances (cost, not compared): prefill tokens solo %llu, joint %llu; restores solo %llu, "
              "joint %llu\n", static_cast<unsigned long long>(b_solo_prefill), static_cast<unsigned long long>(b_joint_prefill),
              static_cast<unsigned long long>(b_solo_restores), static_cast<unsigned long long>(b_joint_restores));
  expect(joint_forwards < solo_forwards, "the joint runs take fewer forwards");
  // Also validate the tiered 20-slot snapshot pool (2R+6M+2T per slot, stride 32) under real SessionEngine
  // solo / joint / sloppy / between-advance cancel schedules: outputs must equal legacy solo identically.
  glm53_slots::SnapConfig tiered_cfg;
  tiered_cfg.policy = glm53_slots::SnapPolicy::tiered;
  tiered_cfg.mark_stride = 32;
  std::uint64_t tiered_restores = 0;
  for (int s = 0; s < 500; ++s) {
    const std::uint64_t seed = 0x71e70000ULL + static_cast<std::uint64_t>(s);
    const Outcome leg = play(seed, false, false, false);
    const Outcome ta = play(seed, false, false, false, tiered_cfg);
    const Outcome tb = play(seed, true, false, false, tiered_cfg);
    const Outcome tc = play(seed, true, true, false, tiered_cfg);
    const std::string tag = "tiered schedule " + std::to_string(s);
    expect(ta.bad.empty() && tb.bad.empty() && tc.bad.empty(), tag + " no illegal commands");
    for (int k = 0; k < 2; ++k) {
      expect(leg.tokens[k] == ta.tokens[k] && leg.stops[k] == ta.stops[k], tag + " tiered solo == legacy solo");
      expect(ta.tokens[k] == tb.tokens[k] && ta.stops[k] == tb.stops[k], tag + " tiered joint == tiered solo");
      expect(ta.tokens[k] == tc.tokens[k] && ta.stops[k] == tc.stops[k], tag + " tiered sloppy == tiered solo");
    }
    tiered_restores += ta.restores + tb.restores;
    if (s < 200) {
      const Outcome td = play(seed ^ 0x1234ULL, true, false, true, tiered_cfg);
      expect(td.bad.empty(), tag + " tiered cancel: " + td.bad);
    }
  }
  expect(tiered_restores > 100, "tiered schedules exercise snapshot restores");
  std::printf("joint_session_test: %s (%d checks, %d failures; %d schedules, %llu requests; verify forwards solo %llu, "
              "joint %llu with %llu joint steps; prefill tokens solo %llu, joint %llu; restores solo %llu, joint %llu)\n",
              failures == 0 ? "PASS" : "FAIL", checks, failures, schedules, static_cast<unsigned long long>(requests),
              static_cast<unsigned long long>(solo_forwards), static_cast<unsigned long long>(joint_forwards),
              static_cast<unsigned long long>(joint_steps), static_cast<unsigned long long>(solo_prefill),
              static_cast<unsigned long long>(joint_prefill), static_cast<unsigned long long>(solo_restores),
              static_cast<unsigned long long>(joint_restores));
  return failures == 0 ? 0 : 1;
}
