// Host-only logic of the GLM engine's media path (roadmap #4 phase 1, ~/.claude/jobs/.../vision-design.md §6):
// SHA-256 (FIPS 180-4), the canonical media key, the identity-token registry, the placements that pin an item while
// the slot's history holds it, and the per-command staging plan. No CUDA: engine.cu includes it for rank 0's media
// bookkeeping and tests/media_core_test.cpp checks the same code on a CPU.
//
// Identity tokens. Every uploaded item (an image's tower rows, later its canvas) gets an engine-assigned base from a
// monotonic counter; row r of the item is the token kIdentityBase + base + r, in [2^31, 2^32). Ranges are never
// reused during the engine's lifetime and the same key (SHA-256 of the canonical header + payload, verified by the
// engine) always maps to the same base, also after its payload was evicted and uploaded again. Equal identity tokens
// therefore mean equal media content, so keep / keep_digest / snapshots / replay need no new key format. The
// identity space holds 2^31 rows per engine lifetime; when it is exhausted new media is refused until a restart.
//
// Staging. A prefill command carries at most the command size (Serving::cmd_tok: 1024 unless
// MIRAGE_GLM53_CMD_TOKENS) tokens. Its identity tokens become negative row references -(1 + s) into a per-command
// staging area of the same size on every rank; rank 0 copies the referenced
// rows there and one op-13 broadcast delivers them to ranks 1-3 before the prefill runs. The design's persistent
// 16,384-row slab with rank-0 placement and eviction is replaced by this: followers hold only the running command's
// rows, so there is no cross-rank cache to keep coherent. The payloads (rank 0, host) are what persists.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glm53_media {

constexpr std::uint64_t kIdentityBase = 0x80000000ULL;   // identity tokens: kIdentityBase + base + row
constexpr std::uint64_t kIdentitySpace = 0x80000000ULL;  // rows per engine lifetime (tokens stay below 2^32)

// ------------------------------------------------------------------------------------------------ SHA-256
#ifdef MIRAGE_ARM_SHA256
// Optional host object for Arm SHA2. Keep the intrinsics out of nvcc.
void arm_sha256_block(std::uint32_t* state, const std::uint8_t* p, const std::uint32_t* k);
#endif
class Sha256 {
 public:
  Sha256() { reset(); }
  void reset() {
    static constexpr std::uint32_t init[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::memcpy(h_, init, sizeof h_);
    used_ = 0;
    total_ = 0;
  }
  void update(const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_ += n;
    if (used_ != 0) {
      const std::size_t take = std::min(n, sizeof buf_ - used_);
      std::memcpy(buf_ + used_, p, take);
      used_ += take;
      p += take;
      n -= take;
      if (used_ == sizeof buf_) {
        block(buf_);
        used_ = 0;
      }
    }
    for (; n >= 64; p += 64, n -= 64) block(p);
    if (n != 0) {
      std::memcpy(buf_, p, n);
      used_ = n;
    }
  }
  std::array<std::uint8_t, 32> finish() {
    const std::uint64_t bits = total_ * 8;
    const std::uint8_t pad = 0x80;
    update(&pad, 1);
    const std::uint8_t zero = 0;
    while (used_ != 56) update(&zero, 1);
    std::uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = static_cast<std::uint8_t>(bits >> (56 - 8 * i));
    update(len, 8);
    std::array<std::uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 4; ++j) out[4 * i + j] = static_cast<std::uint8_t>(h_[i] >> (24 - 8 * j));
    return out;
  }
  static std::string hex(const std::array<std::uint8_t, 32>& d) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
      s[2 * i] = digits[d[i] >> 4];
      s[2 * i + 1] = digits[d[i] & 15];
    }
    return s;
  }

 private:
  static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const std::uint8_t* p) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
#ifdef MIRAGE_ARM_SHA256
    arm_sha256_block(h_, p, k);
#else
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t{p[4 * i]} << 24) | (std::uint32_t{p[4 * i + 1]} << 16) |
             (std::uint32_t{p[4 * i + 2]} << 8) | std::uint32_t{p[4 * i + 3]};
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const std::uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
#endif
  }
  std::uint32_t h_[8];
  std::uint8_t buf_[64];
  std::size_t used_ = 0;
  std::uint64_t total_ = 0;
};

inline std::string sha256_hex(const void* data, std::size_t n) {
  Sha256 s;
  s.update(data, n);
  return Sha256::hex(s.finish());
}

inline bool is_sha256_hex(const std::string& s) {
  return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

// ------------------------------------------------------------------------------------------------ media items
// What a media_put describes. embed_bf16 (test-only, MIRAGE_GLM53_MEDIA_EMBED_INPUT=1): T rows of `hidden` BF16 (the
// tower's output, e.g. the CPU reference's), row-major little-endian. rgb8 (phase 2, the native tower): the uint8
// canvas H x W x 3, row-major. Both carry the canvas dims and grid_thw = [1, H / 14, W / 14] (T = gh * gw / 4).
struct Desc {
  std::string format;
  std::uint32_t tokens = 0, height = 0, width = 0;
  std::array<std::uint32_t, 3> grid{};
  std::uint64_t bytes = 0;
  bool operator==(const Desc& o) const {
    return format == o.format && tokens == o.tokens && height == o.height && width == o.width && grid == o.grid &&
           bytes == o.bytes;
  }
};

// The canonical key: SHA-256 over this ASCII header followed by the payload (glm_media.py media_key computes the
// same bytes on the front).
inline std::string key_header(const Desc& d) {
  char b[160];
  std::snprintf(b, sizeof b, "mirage-media-v1|%s|%u|%u|%u|%u|%u|%u|", d.format.c_str(), d.tokens, d.height, d.width,
                d.grid[0], d.grid[1], d.grid[2]);
  return b;
}

inline std::string media_key(const Desc& d, const void* payload, std::size_t n) {
  Sha256 s;
  const std::string h = key_header(d);
  s.update(h.data(), h.size());
  s.update(payload, n);
  return Sha256::hex(s.finish());
}

// Field consistency; "" when valid. patch 14, merge 2: an image canvas is a multiple of 28 per side.
inline std::string validate(const Desc& d, const std::vector<std::string>& formats, std::uint32_t max_tokens, int hidden) {
  if (std::find(formats.begin(), formats.end(), d.format) == formats.end()) return "media format is not accepted";
  if (d.tokens == 0 || d.tokens > max_tokens) return "media token count is out of range";
  if (d.grid[0] != 1) return "media grid_thw[0] must be 1 (images)";
  if (d.height == 0 || d.width == 0 || d.height % 28 != 0 || d.width % 28 != 0) return "media canvas is not 28-aligned";
  if (d.grid[1] != d.height / 14 || d.grid[2] != d.width / 14) return "media grid differs from the canvas";
  if (static_cast<std::uint64_t>(d.grid[1]) * d.grid[2] / 4 != d.tokens) return "media token count differs from the grid";
  std::uint64_t want = 0;
  if (d.format == "embed_bf16") want = static_cast<std::uint64_t>(d.tokens) * static_cast<std::uint64_t>(hidden) * 2;
  else if (d.format == "rgb8") want = static_cast<std::uint64_t>(d.height) * d.width * 3;
  else return "media format is unknown";
  if (d.bytes != want) return "media byte count differs from its format";
  return "";
}

// Thrown for a media_put the registry refuses (no state changed): the cursor service answers media_rejected.
struct Rejected : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Item {
  std::string key;
  Desc desc;
  std::uint64_t base = 0;                                   // identity rows [kIdentityBase + base, + tokens)
  // The item's tower rows, T x hidden BF16, whatever the upload's format (embed_bf16: the upload itself; rgb8: the
  // native tower's output for the uploaded canvas). nullptr: evicted (a re-upload restores it, same base).
  std::shared_ptr<const std::vector<std::uint8_t>> payload;
  std::uint64_t last_use = 0;
  std::int64_t pins = 0;   // placement runs that reference the item (the slot's history holds it)
  // Protection from eviction (roadmap #3: several slots run requests at once, so one request's end must not unprotect
  // another's media). admits: the running requests whose admission holds the item (one per slot at most; each slot's
  // end_request releases only its own). uploads: stores / cached acks no request has admitted yet -- the request
  // about to begin uses them; its first admission of the item claims one. upload_gen: the registry's request-end count
  // at the item's last upload; an upload no request claimed lapses after as many request ends (on any slots) as slots
  // share the registry -- with one slot at the next end_request (the single-slot rule this replaces), with two it
  // survives the other slot's end, and it still lapses when only one slot is ever used (the front's slot 0).
  std::uint32_t admits = 0;
  std::uint32_t uploads = 0;
  std::uint64_t upload_gen = 0;
  bool admitted() const { return admits > 0 || uploads > 0; }
};

// Rank 0's media registry. Payloads count against `cache_bytes` only while unpinned and not admitted; a pinned
// payload is never evicted (a replay of the history may need its rows), so the history bounds what stays. All held
// payloads together may not pass `hard_bytes` (default 4 x cache_bytes + 1 GiB): a store beyond it is refused.
class Registry {
 public:
  Registry(std::uint64_t epoch, std::uint64_t cache_bytes, std::vector<std::string> formats, std::uint32_t max_tokens,
           int hidden, std::uint64_t hard_bytes = 0)
      : epoch_(epoch), cache_bytes_(cache_bytes),
        hard_bytes_(hard_bytes ? hard_bytes : 4 * cache_bytes + (std::uint64_t{1} << 30)), formats_(std::move(formats)),
        max_tokens_(max_tokens), hidden_(hidden) {}

  std::uint64_t epoch() const { return epoch_; }
  const std::vector<std::string>& formats() const { return formats_; }
  std::uint32_t max_tokens() const { return max_tokens_; }
  int hidden() const { return hidden_; }
  std::uint64_t next_base() const { return next_base_; }
  std::size_t size() const { return items_.size(); }

  // A known key with its payload: the cached ack, no upload needed (touches the LRU clock). Throws Rejected when the
  // key is known with another description (cannot happen for an honest SHA-256).
  struct Ack {
    std::uint64_t base = 0;
    std::uint32_t tokens = 0;
    bool cached = false;
  };
  std::optional<Ack> cached(const std::string& key, const Desc& d) {
    const auto it = items_.find(key);
    if (it == items_.end()) return std::nullopt;
    if (!(it->second.desc == d)) throw Rejected("media key is known with another description");
    if (!it->second.payload) return std::nullopt;
    it->second.last_use = ++clock_;
    uploaded(it->second);
    return Ack{it->second.base, d.tokens, true};
  }
  // Store a payload the caller read and verified (media_key(d, payload) == key). A new key takes the next base; a
  // known one keeps its base. Evicts unpinned payloads (LRU) down to the cache bound, never the stored one. `rows`:
  // the tower rows of an rgb8 upload (T x hidden BF16; the canvas itself is not kept); an embed_bf16 upload is its
  // own rows (no `rows`).
  Ack store(const std::string& key, const Desc& d, std::shared_ptr<const std::vector<std::uint8_t>> payload,
            std::shared_ptr<const std::vector<std::uint8_t>> rows = nullptr) {
    if (const std::string why = validate(d, formats_, max_tokens_, hidden_); !why.empty()) throw Rejected(why);
    if (!is_sha256_hex(key)) throw Rejected("media sha256 differs");
    if (!payload || payload->size() != d.bytes) throw Rejected("media payload size differs");
    if (d.format == "rgb8") {
      if (!rows || rows->size() != rows_bytes(d)) throw Rejected("media rgb8 upload without its tower rows");
      payload = std::move(rows);
    } else if (rows) {
      throw Rejected("media rows given for a format that is its own rows");
    }
    auto it = items_.find(key);
    if (it != items_.end() && !(it->second.desc == d)) throw Rejected("media key is known with another description");
    evict(it == items_.end() ? nullptr : &it->second, payload->size());
    if (payload_bytes() + payload->size() - (it != items_.end() && it->second.payload ? it->second.payload->size() : 0) >
        hard_bytes_)
      throw Rejected("media cache full (the history and the running request hold too much media)");
    if (it == items_.end()) {
      if (next_base_ + d.tokens > kIdentitySpace) throw Rejected("media identity space exhausted (restart the engine)");
      Item item;
      item.key = key;
      item.desc = d;
      item.base = next_base_;
      next_base_ += d.tokens;
      it = items_.emplace(key, std::move(item)).first;
      by_base_.emplace(it->second.base, key);
    }
    it->second.payload = std::move(payload);
    it->second.last_use = ++clock_;
    uploaded(it->second);
    return Ack{it->second.base, d.tokens, false};
  }

  struct Ref {
    Item* item = nullptr;
    std::uint32_t row = 0;
  };
  // The item and row of an identity token, or nullopt (a vocabulary token, or a range never assigned).
  std::optional<Ref> resolve(std::int64_t token) {
    if (token < static_cast<std::int64_t>(kIdentityBase)) return std::nullopt;
    const std::uint64_t rel = static_cast<std::uint64_t>(token) - kIdentityBase;
    if (rel >= next_base_) return std::nullopt;
    auto it = by_base_.upper_bound(rel);
    if (it == by_base_.begin()) return std::nullopt;
    --it;
    Item& item = items_.at(it->second);
    if (rel - item.base >= item.desc.tokens) return std::nullopt;
    return Ref{&item, static_cast<std::uint32_t>(rel - item.base)};
  }
  static bool is_identity(std::int64_t token) {
    return token >= static_cast<std::int64_t>(kIdentityBase) &&
           token < static_cast<std::int64_t>(kIdentityBase + kIdentitySpace);
  }
  // One slot's running request: the items its admissions hold (SlotMedia keeps one).
  struct Admission {
    int slot = 0;
    std::vector<Item*> held;
  };
  // A slot sharing the registry (SlotMedia's constructor): its admission set. At most 32 slots.
  Admission attach() {
    if (slots_ >= 32) throw std::logic_error("media registry: more than 32 slots");
    return Admission{slots_++, {}};
  }
  // SessionEngine::begin's admission of an identity token (SlotModel::accepts_input_token) for the request in `a`:
  // the token resolves and its payload is retained. The item is then protected until that request's end_request; its
  // first admission there claims one pending upload (the request's own).
  bool admit(Admission& a, std::int64_t token) {
    const auto ref = resolve(token);
    if (!ref || !ref->item->payload) return false;
    Item* item = ref->item;
    if (std::find(a.held.begin(), a.held.end(), item) == a.held.end()) {
      a.held.push_back(item);
      ++item->admits;
      if (item->uploads > 0) --item->uploads;
    }
    item->last_use = ++clock_;
    return true;
  }
  // That request ended: its admissions are released; uploads nobody claimed lapse after as many request ends as there
  // are slots since their last upload (nobody came for them).
  void end_request(Admission& a) {
    for (Item* item : a.held) --item->admits;
    a.held.clear();
    ++ends_;
    const std::uint64_t lapse = static_cast<std::uint64_t>(slots_ > 1 ? slots_ : 1);
    for (auto& [key, item] : items_)
      if (item.uploads > 0 && ends_ - item.upload_gen >= lapse) item.uploads = 0;
  }
  // Direct use with one implicit slot (the registry's own admission set, slot 0: the single-slot rule).
  bool admit(std::int64_t token) { return admit(own_, token); }
  void end_request() { end_request(own_); }
  void pin(std::uint64_t base, std::int64_t delta) {
    auto it = by_base_.find(base);
    if (it == by_base_.end()) throw std::logic_error("media pin of an unknown base");
    Item& item = items_.at(it->second);
    item.pins += delta;
    if (item.pins < 0) throw std::logic_error("media pin count below zero");
  }
  const Item* by_base(std::uint64_t base) const {
    const auto it = by_base_.find(base);
    return it == by_base_.end() ? nullptr : &items_.at(it->second);
  }
  std::uint64_t rows_bytes(const Desc& d) const { return static_cast<std::uint64_t>(d.tokens) * hidden_ * 2; }
  std::uint64_t payload_bytes() const {
    std::uint64_t n = 0;
    for (const auto& [key, item] : items_)
      if (item.payload) n += item.payload->size();
    return n;
  }

 private:
  // Drop loose payloads (unpinned, not admitted, not `keep`), least recently used first, until the loose bytes plus
  // `incoming` fit the cache bound.
  void evict(const Item* keep, std::uint64_t incoming) {
    std::uint64_t loose = 0;  // evictable payload bytes
    for (const auto& [key, item] : items_)
      if (item.payload && item.pins == 0 && !item.admitted() && &item != keep) loose += item.payload->size();
    while (loose > 0 && loose + incoming > cache_bytes_) {
      Item* victim = nullptr;
      for (auto& [key, item] : items_)
        if (item.payload && item.pins == 0 && !item.admitted() && &item != keep &&
            (!victim || item.last_use < victim->last_use))
          victim = &item;
      if (!victim) break;
      loose -= victim->payload->size();
      victim->payload.reset();
    }
  }
  void uploaded(Item& item) const {  // a store or a cached ack: protected until a request admits it (or lapses)
    ++item.uploads;
    item.upload_gen = ends_;
  }
  int slots_ = 0;          // SlotMedia attached (Admission::slot = 0 .. slots_ - 1)
  std::uint64_t ends_ = 0;  // request ends so far (any slot)
  Admission own_;     // direct admit / end_request (slot 0)
  std::uint64_t epoch_, cache_bytes_, hard_bytes_;
  std::vector<std::string> formats_;
  std::uint32_t max_tokens_;
  int hidden_;
  std::uint64_t next_base_ = 0, clock_ = 0;
  std::unordered_map<std::string, Item> items_;
  std::map<std::uint64_t, std::string> by_base_;
};

// ------------------------------------------------------------------------------------------------ placements
// The identity-token runs the slot's device state holds (or the kept history it is replaying), by position: run
// [start, end) holds rows of the item at `base`. Each run pins its item once. GlmSlot calls assign() for every
// prefill piece (the piece's positions take exactly its tokens' runs) and truncate(n) when the kept history ends at n,
// so the runs mirror the history's identity tokens and a replay of [restored, n) never meets an evicted payload.
class Placements {
 public:
  struct Run {
    std::int64_t end;
    std::uint64_t base;
    bool operator==(const Run&) const = default;
  };
  // Positions [pos, pos + tokens.size()) now hold `tokens` (identity runs pinned, everything else in the range
  // dropped). Re-assigning the same tokens (a replay) leaves the runs and pins unchanged.
  void assign(Registry& reg, std::int64_t pos, std::span<const std::int64_t> tokens) {
    std::vector<std::pair<std::int64_t, Run>> want;  // the piece's runs
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto ref = reg.resolve(tokens[i]);
      if (!ref) continue;
      const std::int64_t p = pos + static_cast<std::int64_t>(i);
      const std::uint64_t base = ref->item->base;
      if (!want.empty() && want.back().second.end == p && want.back().second.base == base) want.back().second.end = p + 1;
      else want.push_back({p, Run{p + 1, base}});
    }
    const std::int64_t end = pos + static_cast<std::int64_t>(tokens.size());
    if (have(pos, end) == want) return;
    erase(reg, pos, end);
    for (const auto& [start, run] : want) {
      runs_.emplace(start, run);
      reg.pin(run.base, 1);
    }
  }
  // The history ends at n: runs past it are dropped (unpinned), a run across n is cut.
  void truncate(Registry& reg, std::int64_t n) { erase(reg, n, INT64_MAX); }
  void clear(Registry& reg) { erase(reg, INT64_MIN, INT64_MAX); }
  const std::map<std::int64_t, Run>& runs() const { return runs_; }

 private:
  std::vector<std::pair<std::int64_t, Run>> have(std::int64_t lo, std::int64_t hi) const {
    std::vector<std::pair<std::int64_t, Run>> out;
    for (const auto& [start, run] : runs_)
      if (run.end > lo && start < hi) out.push_back({std::max(start, lo), Run{std::min(run.end, hi), run.base}});
    return out;
  }
  void erase(Registry& reg, std::int64_t lo, std::int64_t hi) {  // drop [lo, hi), splitting runs across the bounds
    std::vector<std::pair<std::int64_t, Run>> keep;
    for (auto it = runs_.begin(); it != runs_.end();) {
      const std::int64_t start = it->first;
      const Run run = it->second;
      if (run.end <= lo || start >= hi) {
        ++it;
        continue;
      }
      it = runs_.erase(it);
      reg.pin(run.base, -1);
      if (start < lo) keep.push_back({start, Run{lo, run.base}});
      if (run.end > hi) keep.push_back({hi, Run{run.end, run.base}});
    }
    for (const auto& [start, run] : keep) {
      runs_.emplace(start, run);
      reg.pin(run.base, 1);
    }
  }
  std::map<std::int64_t, Run> runs_;
};

// ------------------------------------------------------------------------------------------------ staging plan
// One prefill command: vocabulary tokens pass unchanged, identity tokens become -(1 + s) where s is the staging row
// of their (item, row) in first-appearance order (a row repeated in the command is staged once). Throws
// std::runtime_error for a token that is neither (the session admitted every token, so this is a bookkeeping fault).
struct Plan {
  std::vector<std::int32_t> cmd;
  std::vector<std::pair<const Item*, std::uint32_t>> rows;  // staging row s -> (item, row)
};
inline Plan plan_piece(Registry& reg, std::span<const std::int64_t> tokens, std::int64_t vocab, std::size_t max_rows) {
  Plan plan;
  plan.cmd.reserve(tokens.size());
  std::map<std::pair<std::uint64_t, std::uint32_t>, std::int32_t> staged;
  for (const std::int64_t t : tokens) {
    if (t >= 0 && t < vocab) {
      plan.cmd.push_back(static_cast<std::int32_t>(t));
      continue;
    }
    const auto ref = reg.resolve(t);
    if (!ref) throw std::runtime_error("glm slot: token " + std::to_string(t) + " is neither vocabulary nor media");
    if (!ref->item->payload) throw std::runtime_error("glm slot: media rows of a fed item were evicted (unpinned)");
    const auto k = std::make_pair(ref->item->base, ref->row);
    auto it = staged.find(k);
    if (it == staged.end()) {
      if (plan.rows.size() >= max_rows) throw std::runtime_error("glm slot: media staging overflow");
      it = staged.emplace(k, static_cast<std::int32_t>(plan.rows.size())).first;
      plan.rows.emplace_back(ref->item, ref->row);
    }
    plan.cmd.push_back(-(1 + it->second));
  }
  return plan;
}

// ------------------------------------------------------------------------------------------------ one slot
// The media bookkeeping of one serving slot. GlmSlot (engine.cu) delegates every media decision to it and
// tests/media_session_test.cpp drives the same object through the real SessionEngine, so the call sequence the
// session produces (admission at begin, truncate before a replay, reset on recovery, end_request) is checked on a CPU.
class SlotMedia {
 public:
  explicit SlotMedia(Registry& reg) : reg_(reg), adm_(reg.attach()) {}
  Registry& registry() { return reg_; }
  // SlotModel::accepts_input_token: an identity token of a held item (protected until this slot's end_request()).
  bool admit(std::int64_t token) { return reg_.admit(adm_, token); }
  // SlotModel::end_request: this slot's request released its admissions (another slot's stay)
  void end_request() { reg_.end_request(adm_); }
  // SlotModel::truncate(n): the history ends at n; runs below n stay pinned even when the device restores a snapshot
  // below them, because the session replays history[restored, n) with the same tokens next.
  void truncate(std::int64_t n) { placed_.truncate(reg_, n); }
  // SlotModel::reset (recovery): the session's history is gone, nothing stays pinned.
  void reset() { placed_.clear(reg_); }
  // One prefill piece at `pos`: the command's tokens and the rows to stage; the piece's positions now hold `tokens`.
  Plan piece(std::int64_t pos, std::span<const std::int64_t> tokens, std::int64_t vocab, std::size_t max_rows) {
    Plan plan = plan_piece(reg_, tokens, vocab, max_rows);
    placed_.assign(reg_, pos, tokens);
    return plan;
  }
  const Placements& placements() const { return placed_; }

 private:
  Registry& reg_;
  Registry::Admission adm_;
  Placements placed_;
};

}  // namespace glm53_media
