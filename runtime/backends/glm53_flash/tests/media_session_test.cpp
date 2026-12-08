// CPU test of the GLM media bookkeeping under the real session engine (roadmap #4 phase 1): SessionEngine
// (runtime/modules/model_runtime/session_backend_service.cpp) drives a snapshot slot with GlmSlot's control flow --
// prefill pieces split at the rollback marks, snapshots there, truncate = exact at the device position, else the
// latest snapshot at or below the kept length (the session replays the rest), else a reset of the device; a one-token
// vocabulary feed is a "verify" step, a one-token media feed takes the prefill way -- and delegates every media
// decision to media_core.h SlotMedia, exactly as GlmSlot does. Checked, with a cache bound of 0 so that every loose
// payload is evicted at the next upload:
//   1. identity tokens are admitted at begin only for held items; staged rows resolve to (item, row) and every piece
//      stays within the staging area;
//   2. a restore below an image and the replay through it find the image's rows (pinned by the kept history) while
//      other uploads evict everything loose;
//   3. one request's uploads never evict each other;
//   4. an evicted item is refused at begin (the front then uploads it again) and accepted after the re-upload;
//   5. a prompt ending in a media token runs through the prefill path, never as a verify anchor;
//   6. after every request the device holds exactly the committed history, and the pins equal the placement runs;
//      recovery clears every pin.
// Build (local or build.sh): g++ -O2 -std=c++20 -Ibackend/include -Iserving -I$JSON backend/tests/media_session_test.cpp
//                            serving/session_backend_service.cpp
#include "mirage/backends/glm53_flash/media_core.h"
#include "session_backend_service.hpp"

#include <atomic>
#include <cstdio>
#include <functional>
#include <optional>
#include <map>
#include <string>
#include <vector>

namespace {

namespace gm = glm53_media;
namespace ms = mirage::model_service;

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

constexpr std::int64_t kVocab = 1024;
constexpr int kHidden = 8;

struct SnapSlot final : ms::SlotModel {
  gm::SlotMedia* media = nullptr;
  std::vector<std::int64_t> device;  // the tokens the device state holds (positions < dev)
  std::int64_t dev = 0, hist = 0;
  std::vector<std::int64_t> marks;
  std::map<std::int64_t, std::vector<std::int64_t>> snaps;  // position -> device tokens (at most kSnaps)
  static constexpr std::size_t kSnaps = 3;
  std::size_t chunk = 8, staged_max = 0, pieces = 0, verifies = 0, media_singles = 0, resets = 0;

  bool is_vocab(std::int64_t t) const { return t >= 0 && t < kVocab; }
  std::uint64_t max_positions() const override { return 4096; }
  std::size_t max_run_tokens() const override { return chunk; }
  bool accepts_input_token(std::int64_t t) override { return media && media->admit(t); }
  void end_request() noexcept override {
    if (media) media->end_request();
  }
  void reset_device() {
    device.clear();
    dev = hist = 0;
    marks.clear();
    snaps.clear();
    ++resets;
  }
  void reset() override {
    reset_device();
    if (media) media->reset();
  }
  void mark_rollback_point(std::uint64_t position, ms::RollbackHint) override {
    marks.push_back(static_cast<std::int64_t>(position));
  }
  std::uint64_t truncate(std::uint64_t n) override {
    marks.clear();
    const auto pos = static_cast<std::int64_t>(n);
    if (media) media->truncate(pos);
    for (auto it = snaps.begin(); it != snaps.end();) it = it->first > pos ? snaps.erase(it) : std::next(it);
    if (pos == dev) {
      hist = dev;
      return n;
    }
    auto best = snaps.upper_bound(pos);
    if (best == snaps.begin()) {
      reset_device();
      return 0;
    }
    --best;
    device = best->second;
    dev = hist = best->first;
    return static_cast<std::uint64_t>(dev);
  }
  std::int64_t next() const {  // the "model": a hash of everything the device holds, identity tokens included
    std::uint64_t h = 1469598103934665603ULL;
    for (const auto t : device) h = (h ^ static_cast<std::uint64_t>(t)) * 1099511628211ULL;
    return 2 + static_cast<std::int64_t>(h % 1000);
  }
  std::int64_t run(std::span<const std::int64_t> ts, bool want) override {
    if (want && ts.size() == 1 && is_vocab(ts[0])) {  // a verify step anchored at a vocabulary token
      ++verifies;
      device.push_back(ts[0]);
      hist = ++dev;
      return next();
    }
    if (want && ts.size() == 1) ++media_singles;
    for (std::size_t o = 0; o < ts.size();) {
      std::int64_t n = static_cast<std::int64_t>(std::min(chunk, ts.size() - o));
      for (const auto m : marks)
        if (m > dev && m < dev + n) n = m - dev;
      const auto piece = ts.subspan(o, static_cast<std::size_t>(n));
      if (media) {
        const auto plan = media->piece(dev, piece, kVocab, chunk);
        staged_max = std::max(staged_max, plan.rows.size());
        for (std::size_t i = 0; i < piece.size(); ++i) {  // the embed kernel's view: the staged row of each media ref
          if (plan.cmd[i] >= 0) {
            if (plan.cmd[i] != piece[i]) throw std::runtime_error("vocabulary token changed by the plan");
            continue;
          }
          const auto& [item, row] = plan.rows.at(static_cast<std::size_t>(-1 - plan.cmd[i]));
          if (static_cast<std::int64_t>(gm::kIdentityBase + item->base + row) != piece[i] || !item->payload)
            throw std::runtime_error("staged row differs from the identity token");
        }
      } else {
        for (const auto t : piece)
          if (!is_vocab(t)) throw std::runtime_error("a token outside the vocabulary without media");
      }
      ++pieces;
      device.insert(device.end(), piece.begin(), piece.end());
      dev += n;
      o += static_cast<std::size_t>(n);
      if (std::find(marks.begin(), marks.end(), dev) != marks.end()) {
        if (snaps.size() >= kSnaps && !snaps.contains(dev)) snaps.erase(snaps.begin());  // oldest position out
        snaps[dev] = device;
      }
    }
    hist = dev;
    return want ? next() : 0;
  }
};

gm::Desc desc(std::uint32_t h28, std::uint32_t w28) {
  gm::Desc d;
  d.format = "embed_bf16";
  d.height = 28 * h28;
  d.width = 28 * w28;
  d.grid = {1, 2 * h28, 2 * w28};
  d.tokens = h28 * w28;
  d.bytes = static_cast<std::uint64_t>(d.tokens) * kHidden * 2;
  return d;
}

struct Media {
  gm::Desc d;
  std::shared_ptr<const std::vector<std::uint8_t>> payload;
  std::string key;
  std::uint64_t base = 0;
};
Media make(std::uint32_t h28, std::uint32_t w28, int salt) {
  Media m;
  m.d = desc(h28, w28);
  auto p = std::make_shared<std::vector<std::uint8_t>>(m.d.bytes);
  for (std::size_t i = 0; i < p->size(); ++i) (*p)[i] = static_cast<std::uint8_t>(i * 131 + salt);
  m.payload = p;
  m.key = gm::media_key(m.d, p->data(), p->size());
  return m;
}
// media_put as engine.cu's callback does it: a cached ack or a store
void put(gm::Registry& reg, Media& m) {
  if (const auto hit = reg.cached(m.key, m.d)) {
    m.base = hit->base;
    return;
  }
  m.base = reg.store(m.key, m.d, m.payload).base;
}
std::vector<std::int64_t> rows(const Media& m) {
  std::vector<std::int64_t> v;
  for (std::uint32_t r = 0; r < m.d.tokens; ++r) v.push_back(static_cast<std::int64_t>(gm::kIdentityBase + m.base + r));
  return v;
}
std::vector<std::int64_t> cat(std::initializer_list<std::vector<std::int64_t>> parts) {
  std::vector<std::int64_t> v;
  for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
  return v;
}
std::uint64_t digest(std::span<const std::int64_t> tokens) {
  std::uint64_t d = ms::history_digest_seed;
  for (const auto t : tokens) d = ms::history_digest_push(d, t);
  return d;
}

struct Rig {
  gm::Registry reg{0xfeed, 0, {"embed_bf16"}, 8000, kHidden};  // cache bound 0: loose payloads go at the next upload
  gm::SlotMedia media{reg};
  SnapSlot slot;
  ms::SessionEngine engine{{&slot}, static_cast<std::uint64_t>(kVocab)};
  std::atomic_bool cancel{false};
  Rig() { slot.media = &media; }
  std::vector<std::int64_t> history() const { return {engine.history(0).begin(), engine.history(0).end()}; }
  // a request keeping the longest common prefix with the history (as the front does); returns (reused, tokens)
  std::pair<std::size_t, std::vector<std::int64_t>> request(const char* id, const std::vector<std::int64_t>& prompt,
                                                            std::vector<std::uint64_t> points = {}, std::size_t max_new = 3) {
    const auto h = history();
    std::size_t keep = 0;
    while (keep < h.size() && keep + 1 < prompt.size() && h[keep] == prompt[keep]) ++keep;
    ms::GenerateCommand c{id, 0, keep, digest(std::span(h).subspan(0, keep)),
                          std::vector<std::int64_t>(prompt.begin() + static_cast<std::ptrdiff_t>(keep), prompt.end()),
                          {1}, max_new};
    c.rollback_points = std::move(points);
    std::vector<std::int64_t> out;
    ms::GenerateObserver obs;
    obs.token = [&](std::int64_t t) {
      out.push_back(t);
      return true;
    };
    // advance by advance (budget = one run), calling `between` after the first one: a media_put that arrives in the
    // middle of a request, which the cursor protocol allows
    const auto id_ = engine.begin(c);
    std::optional<ms::GenerateResult> r;
    for (int k = 0; !r; ++k) {
      r = engine.advance(id_, {slot.chunk}, obs, cancel);
      if (k == 0 && between) between();
    }
    between = nullptr;
    return {r->reused, out};
  }
  std::function<void()> between;
  void invariants(const std::string& when) {
    expect(slot.device == history() || slot.device.size() == history().size() + 1,  // + an unconsumed decode feed
           when + ": the device holds the committed history");
    std::map<std::uint64_t, std::int64_t> runs;
    for (const auto& [start, run] : media.placements().runs()) ++runs[run.base];
    for (std::uint64_t base = 0; base < reg.next_base();) {
      const gm::Item* it = reg.by_base(base);
      if (!it) break;
      expect(it->pins == runs[base], when + ": pins of base " + std::to_string(base) + " equal its runs");
      base += it->desc.tokens;
    }
  }
};

void restore_below_an_image() {
  Rig g;
  Media a = make(4, 4, 1), b = make(4, 4, 2), c = make(2, 4, 3), d = make(2, 2, 4), e = make(2, 2, 5);
  put(g.reg, a);
  // request 1: text, image a (16 rows), text; a shared-prefix point before the image (a snapshot there)
  const auto p1 = cat({{5, 6}, rows(a), {7, 8}});
  auto [reused1, out1] = g.request("r1", p1, {2});
  expect(reused1 == 0 && out1.size() == 3, "request 1 ran");
  g.invariants("after request 1");
  expect(g.reg.by_base(a.base)->pins == 3, "the history pins a (one run per prefill piece: [2, 8), [8, 16), [16, 18))");
  // other uploads under a cache bound of 0 never touch pinned a
  put(g.reg, c);
  put(g.reg, d);
  g.reg.end_request();  // those uploads' request never came (the front gave up): they are loose
  expect(g.reg.by_base(a.base)->payload != nullptr, "pinned a kept through other uploads");
  // request 2: the conversation is cut right at the image end: keep = 18, below request 1's turn snapshot (19), so
  // the latest snapshot at or below it is the shared point 2 and the session replays [2, 18) through all of a's rows
  put(g.reg, e);  // an upload right before: evicts loose c and d, not a
  expect(!g.reg.by_base(c.base)->payload && !g.reg.by_base(d.base)->payload && g.reg.by_base(a.base)->payload,
         "loose uploads evicted, pinned a kept");
  auto h = g.history();
  auto p2 = std::vector<std::int64_t>(h.begin(), h.begin() + 18);  // [5, 6, a x 16]
  p2.push_back(99);
  p2.push_back(100);
  bool ok = true;
  try {
    auto [reused2, out2] = g.request("r2", p2);
    expect(reused2 == 2, "the restore lands below the image (reused " + std::to_string(reused2) + ")");
  } catch (const std::exception& ex) {
    ok = false;
    expect(false, std::string("request 2 threw: ") + ex.what());
  }
  expect(ok && g.slot.resets == 0, "restore below the image without a reset");
  g.invariants("after the replay through the image");
  // the same cut again, with an upload arriving between the replay's advances: the image being replayed stays
  // pinned by the kept history (truncate keeps runs below the kept length), the loose upload goes
  Media f = make(2, 2, 6), f2 = make(2, 2, 7);
  put(g.reg, f);
  g.reg.end_request();  // f is loose
  h = g.history();
  auto p2b = std::vector<std::int64_t>(h.begin(), h.begin() + 18);
  p2b.push_back(101);
  p2b.push_back(102);
  g.between = [&] { put(g.reg, f2); };  // evicts every loose payload: f, and a if it were not pinned
  try {
    auto [reused2b, out2b] = g.request("r2b", p2b);
    expect(reused2b == 2 && out2b.size() == 3, "replay with an upload between its advances");
  } catch (const std::exception& ex) {
    expect(false, std::string("a replay lost its image to an upload between advances: ") + ex.what());
  }
  expect(!g.reg.by_base(f.base)->payload && g.reg.by_base(a.base)->payload, "loose f evicted, replayed a kept");
  g.invariants("after a replay with an upload between its advances");
  expect(g.slot.staged_max <= g.slot.chunk, "every piece stays within the staging area");
  // request 3: another image of the same size at the same place: keep stops at the image start
  put(g.reg, b);
  const auto p3 = cat({{5, 6}, rows(b), {7, 8}});
  auto [reused3, out3] = g.request("r3", p3);
  expect(reused3 == 2, "a same-size different image keeps nothing past its start");
  g.invariants("after a same-size different image");
  // recovery: nothing stays pinned
  g.engine.recover(0);
  for (const auto* m : {&a, &b, &c, &d, &e}) expect(g.reg.by_base(m->base)->pins == 0, "recover unpins everything");
}

// The replay's first advance holds only text (the snapshot is 9 tokens before the image), an upload arrives before the
// second: the image must still be pinned by the kept history, although no replayed piece has touched it yet.
void upload_between_replay_advances() {
  Rig g;
  Media a = make(4, 4, 21), f = make(2, 2, 22), f2 = make(2, 2, 23);
  put(g.reg, a);
  const auto p1 = cat({{5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, rows(a), {15, 16}});  // image at [10, 26)
  g.request("r1", p1, {1});  // snapshot at 1 (shared point), turn snapshot at 27
  put(g.reg, f);
  g.reg.end_request();
  auto h = g.history();
  auto p2 = std::vector<std::int64_t>(h.begin(), h.begin() + 26);  // cut at the image end: restore to 1, replay [1, 26)
  p2.push_back(17);
  p2.push_back(18);
  g.between = [&] { put(g.reg, f2); };  // after the first advance (replay [1, 9): text only)
  try {
    auto [reused, out] = g.request("r2", p2);
    expect(reused == 1 && out.size() == 3, "replay across an upload between advances (reused " + std::to_string(reused) + ")");
  } catch (const std::exception& ex) {
    expect(false, std::string("the image was evicted between the replay's advances: ") + ex.what());
  }
  expect(!g.reg.by_base(f.base)->payload && g.reg.by_base(a.base)->payload, "loose f evicted, kept image a held");
  g.invariants("after an upload between replay advances");
}

void uploads_and_eviction() {
  Rig g;
  Media a = make(4, 4, 11), b = make(4, 2, 12), x = make(2, 2, 13);
  // one request's two uploads under a cache bound of 0: neither evicts the other, begin admits both
  put(g.reg, a);
  put(g.reg, b);
  const auto p = cat({{5}, rows(a), {6}, rows(b), {7}});
  auto [reused, out] = g.request("two", p);
  expect(out.size() == 3, "a request with two fresh uploads runs");
  g.invariants("after two images");
  // a new conversation (keep 0): a and b unpinned at the truncate, evicted by the next upload
  put(g.reg, x);
  g.request("text", {9, 9, 9});
  put(g.reg, x);
  g.reg.end_request();
  Media y = make(2, 2, 14);
  put(g.reg, y);
  expect(!g.reg.by_base(a.base)->payload && !g.reg.by_base(b.base)->payload, "an old conversation's images evicted");
  // a request with an evicted item is refused at begin (history unchanged), then runs after the re-upload
  const auto before = g.history();
  bool refused = false;
  try {
    g.request("evicted", cat({{5}, rows(a), {6}}));
  } catch (const ms::RequestRejected& ex) {
    refused = std::string(ex.what()) == "token is outside the vocabulary";
  }
  expect(refused && g.history() == before, "an evicted item is refused before any state change");
  put(g.reg, a);  // the front uploads it again: the same base
  auto [r2, out2] = g.request("reuploaded", cat({{5}, rows(a), {6}}));
  expect(out2.size() == 3, "accepted after the re-upload");
  g.invariants("after the re-upload");
  // a prompt that ends inside an image: its last token runs alone (a 9-token append in 8-token runs), a one-token media
  // feed that takes the prefill way, never a verify anchor
  const auto h = g.history();
  auto p3 = h;
  p3.insert(p3.end(), {1, 2, 3, 4, 5, 6, 7, 8});  // keep = the whole history: the append is these 8 + the media token
  p3.push_back(static_cast<std::int64_t>(gm::kIdentityBase + a.base + 3));
  g.slot.media_singles = 0;
  const auto verifies = g.slot.verifies;
  auto [r3, out3] = g.request("ends-in-media", p3);
  expect(g.slot.media_singles == 1 && out3.size() == 3, "a final media token runs as a prefill");
  expect(g.slot.verifies - verifies == 2, "only the generated tokens verify");
  g.invariants("after a media-final prompt");
}

}  // namespace

int main() {
  try {
    restore_below_an_image();
    upload_between_replay_advances();
    uploads_and_eviction();
  } catch (const std::exception& ex) {
    std::printf("FAIL exception: %s\n", ex.what());
    ++failures;
  }
  if (failures != 0) {
    std::printf("media session: %d FAILED\n", failures);
    return 1;
  }
  std::printf("media session: ALL PASS\n");
  return 0;
}
