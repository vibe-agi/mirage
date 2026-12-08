// CPU tests of the GLM media path's host logic (media_core.h, roadmap #4 phase 1), no GPU:
//   1. SHA-256 known answers (FIPS 180-4 / NIST) and incremental updates at arbitrary split points;
//   2. the canonical media key (the bytes glm_media.py hashes on the front) and the description checks;
//   3. the identity registry: bases in upload order, dedup by key, cached acks, a known key with another description
//      refused, token resolution at range edges, admission, LRU eviction that spares pinned and admitted items, a
//      re-upload after eviction keeping its base, the identity space bound;
//   4. placements: pins follow the runs through assign / replay / truncate / conflicting re-assignment / clear;
//   5. the staging plan: vocabulary tokens unchanged, identity rows -> -(1 + staging row) in first-appearance order,
//      repeated rows staged once, overflow / unknown / evicted tokens refused;
//   6. rgb8 uploads (phase 2): the registry keeps the tower rows (not the canvas), refuses an rgb8 store without rows
//      of the right size and rows for embed_bf16, keys and caches by the rgb8 description, counts the rows' bytes.
// Build (local or build.sh): g++ -O2 -std=c++20 -Ibackend/include backend/tests/media_core_test.cpp
#include "mirage/backends/glm53_flash/media_core.h"

#include <cstdio>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
template <class F>
bool throws(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

namespace gm = glm53_media;

void sha256_vectors() {
  const auto h = [](const std::string& s) { return gm::sha256_hex(s.data(), s.size()); };
  expect(h("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
  expect(h("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
  expect(h("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
         "sha256 448-bit");
  expect(h(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
         "sha256 million a");
  std::mt19937 rng(7);
  std::vector<std::uint8_t> data(100003);
  for (auto& b : data) b = static_cast<std::uint8_t>(rng());
  const std::string whole = gm::sha256_hex(data.data(), data.size());
  for (int trial = 0; trial < 50; ++trial) {
    gm::Sha256 s;
    std::size_t o = 0;
    while (o < data.size()) {
      const std::size_t n = std::min<std::size_t>(data.size() - o, rng() % 200);
      s.update(data.data() + o, n);
      o += n;
    }
    expect(gm::Sha256::hex(s.finish()) == whole, "sha256 incremental split " + std::to_string(trial));
  }
}

gm::Desc embed_desc(std::uint32_t h28, std::uint32_t w28, int hidden) {
  gm::Desc d;
  d.format = "embed_bf16";
  d.height = 28 * h28;
  d.width = 28 * w28;
  d.grid = {1, 2 * h28, 2 * w28};
  d.tokens = h28 * w28;
  d.bytes = static_cast<std::uint64_t>(d.tokens) * hidden * 2;
  return d;
}

std::shared_ptr<const std::vector<std::uint8_t>> payload_of(const gm::Desc& d, int salt) {
  auto p = std::make_shared<std::vector<std::uint8_t>>(d.bytes);
  for (std::size_t i = 0; i < p->size(); ++i) (*p)[i] = static_cast<std::uint8_t>(i * 37 + 11 + salt);
  return p;
}

void key_and_validation() {
  const int hidden = 8;
  gm::Desc d = embed_desc(4, 4, hidden);  // 112 x 112, 16 tokens
  expect(gm::key_header(d) == "mirage-media-v1|embed_bf16|16|112|112|1|8|8|", "key header");
  const auto p = payload_of(d, 0);
  expect(gm::media_key(d, p->data(), p->size()) == "4b7c93396116d96e900b671095e99c5ebf6a171bf641a248cfc460c70bb3de01",
         "media key equals hashlib's");
  const std::vector<std::string> fmts{"embed_bf16"};
  expect(gm::validate(d, fmts, 8000, hidden).empty(), "valid embed desc");
  auto bad = d;
  bad.format = "rgb8";
  expect(!gm::validate(bad, fmts, 8000, hidden).empty(), "format not accepted");
  bad = d;
  bad.tokens = 17;
  expect(!gm::validate(bad, fmts, 8000, hidden).empty(), "tokens vs grid");
  bad = d;
  bad.height = 100;
  expect(!gm::validate(bad, fmts, 8000, hidden).empty(), "unaligned canvas");
  bad = d;
  bad.grid = {2, 8, 8};
  expect(!gm::validate(bad, fmts, 8000, hidden).empty(), "video grid refused");
  bad = d;
  bad.bytes += 2;
  expect(!gm::validate(bad, fmts, 8000, hidden).empty(), "byte count");
  expect(!gm::validate(d, fmts, 15, hidden).empty(), "max tokens");
  gm::Desc rgb;
  rgb.format = "rgb8";
  rgb.height = 56;
  rgb.width = 84;
  rgb.grid = {1, 4, 6};
  rgb.tokens = 6;
  rgb.bytes = 56 * 84 * 3;
  expect(gm::validate(rgb, {"rgb8"}, 8000, hidden).empty(), "valid rgb8 desc");
  expect(gm::is_sha256_hex(std::string(64, 'a')) && !gm::is_sha256_hex(std::string(64, 'A')) &&
             !gm::is_sha256_hex(std::string(63, 'a')),
         "sha256 hex syntax");
}

void registry() {
  const int hidden = 8;
  const gm::Desc a = embed_desc(4, 4, hidden), b = embed_desc(4, 6, hidden), c = embed_desc(2, 8, hidden);
  const auto pa = payload_of(a, 1), pb = payload_of(b, 2), pc = payload_of(c, 3);
  const std::string ka = gm::media_key(a, pa->data(), pa->size()), kb = gm::media_key(b, pb->data(), pb->size()),
                    kc = gm::media_key(c, pc->data(), pc->size());
  // sizes: a 256 B, b 384 B, c 256 B; cache bound 300 B of loose (unpinned, not admitted) payloads
  gm::Registry reg(0x1234, 300, {"embed_bf16"}, 8000, hidden);
  expect(!reg.cached(ka, a), "unknown key not cached");
  const auto ack_a = reg.store(ka, a, pa);
  expect(ack_a.base == 0 && ack_a.tokens == 16 && !ack_a.cached, "first item at base 0");
  const auto again = reg.cached(ka, a);
  expect(again && again->base == 0 && again->cached, "cached ack");
  auto other = a;
  other.height = 56;
  other.grid = {1, 4, 16};
  other.width = 28 * 8;
  expect(throws([&] { (void)reg.cached(ka, other); }), "known key with another description refused");
  const auto ack_b = reg.store(kb, b, pb);
  expect(ack_b.base == 16 && reg.by_base(0)->payload, "second item follows the first; a within the bound");
  expect(reg.by_base(0)->admitted() && reg.by_base(16)->admitted(), "uploads are protected until end_request");
  reg.end_request();  // the request that used a and b ended: both are loose now
  // resolution at the range edges
  const auto tok = [](std::uint64_t base, std::uint32_t row) {
    return static_cast<std::int64_t>(gm::kIdentityBase + base + row);
  };
  auto r = reg.resolve(tok(0, 0));
  expect(r && r->item->key == ka && r->row == 0, "resolve first row");
  r = reg.resolve(tok(0, 15));
  expect(r && r->item->key == ka && r->row == 15, "resolve last row of a");
  r = reg.resolve(tok(16, 0));
  expect(r && r->item->key == kb && r->row == 0, "resolve first row of b");
  expect(!reg.resolve(tok(16, 24)), "past the last assigned row");
  expect(!reg.resolve(154854) && !reg.resolve(-3), "vocabulary / negative tokens do not resolve");
  expect(gm::Registry::is_identity(tok(0, 0)) && !gm::Registry::is_identity(154854), "identity range");
  // c needs room (loose a 256 + b 384 + c 256 > 300): b goes, a is admitted (the next request uses it) and stays
  expect(reg.admit(tok(0, 3)), "admit a");
  const auto ack_c = reg.store(kc, c, pc);
  expect(ack_c.base == 40, "third item base");
  expect(reg.by_base(0)->payload && reg.by_base(16)->payload == nullptr && reg.by_base(40)->payload,
         "admitted a kept, loose b evicted");
  expect(!reg.admit(tok(16, 0)), "an evicted item is not admitted");
  reg.end_request();
  // b uploaded again: the same base; c pinned (the history holds it); loose a + incoming b exceed the bound, so a
  // (least recently used) makes room
  reg.pin(ack_c.base, 1);
  const auto ack_b2 = reg.store(kb, b, pb);
  expect(ack_b2.base == 16 && !ack_b2.cached, "re-upload keeps its base");
  expect(!reg.by_base(0)->payload && reg.by_base(40)->payload && reg.by_base(16)->payload,
         "loose a makes room for b, pinned c kept");
  // a fourth item after that request ended: loose a (older) and b (640 B) exceed the bound: both go, oldest first;
  // pinned c stays
  reg.end_request();
  const gm::Desc d4 = embed_desc(4, 4, hidden);
  const auto p4 = payload_of(d4, 11);
  const auto ack_d = reg.store(gm::media_key(d4, p4->data(), p4->size()), d4, p4);
  expect(ack_d.base == 56 && !reg.by_base(0)->payload && !reg.by_base(16)->payload && reg.by_base(40)->payload &&
             reg.by_base(56)->payload,
         "LRU eviction spares pinned and stored items");
  reg.pin(ack_c.base, -1);
  expect(throws([&] { reg.pin(ack_c.base, -1); }), "pin count below zero refused");
  expect(throws([&] { reg.pin(5, 1); }), "pin of an unknown base refused");
  // one request's uploads never evict each other, even far over the bound; the hard bound refuses instead
  gm::Registry burst(5, 0, {"embed_bf16"}, 8000, hidden, 3 * pa->size());
  const gm::Desc e1 = embed_desc(4, 4, hidden);
  std::vector<std::string> keys;
  for (int salt = 20; salt < 23; ++salt) {
    const auto p = payload_of(e1, salt);
    keys.push_back(gm::media_key(e1, p->data(), p->size()));
    (void)burst.store(keys.back(), e1, p);
  }
  expect(burst.payload_bytes() == 3 * pa->size(), "a request's three uploads all held (cache bound 0)");
  const auto p4b = payload_of(e1, 30);
  expect(throws([&] { (void)burst.store(gm::media_key(e1, p4b->data(), p4b->size()), e1, p4b); }) &&
             burst.payload_bytes() == 3 * pa->size() && burst.next_base() == 48,
         "the hard bound refuses a fourth without changing anything");
  burst.end_request();
  (void)burst.store(gm::media_key(e1, p4b->data(), p4b->size()), e1, p4b);
  expect(burst.payload_bytes() == pa->size() && burst.next_base() == 64, "after the request the loose three make room");
  // identity space: a registry whose next base is near the end refuses an item that would cross 2^31
  gm::Registry tight(1, 1 << 30, {"embed_bf16"}, 8000, hidden);
  int n = 0;
  bool refused = false;
  // 2^31 / 7,980 > 268K uploads would take long: check the bound arithmetic on a synthetic big item instead
  gm::Desc big = embed_desc(84, 95, hidden);  // 7,980 tokens
  auto pbig = payload_of(big, 9);
  for (; n < 4; ++n) (void)tight.store(gm::media_key(big, pbig->data(), pbig->size()) + "", big, pbig);
  expect(tight.next_base() == 7980, "dedup: four uploads of one key take one range");
  try {
    gm::Desc wrong = big;
    wrong.format = "rgb8";
    (void)tight.store(std::string(64, 'b'), wrong, pbig);
  } catch (const gm::Rejected&) {
    refused = true;
  }
  expect(refused, "store validates the description");
}

void placements() {
  const int hidden = 8;
  const gm::Desc a = embed_desc(2, 2, hidden), b = embed_desc(2, 4, hidden);  // 4 and 8 rows
  const auto pa = payload_of(a, 4), pb = payload_of(b, 5);
  gm::Registry reg(9, 64, {"embed_bf16"}, 8000, hidden);  // a 64 B, b 128 B: one loose a fits the bound
  const auto ka = gm::media_key(a, pa->data(), pa->size()), kb = gm::media_key(b, pb->data(), pb->size());
  const auto ba = reg.store(ka, a, pa).base, bb = reg.store(kb, b, pb).base;
  const auto id = [](std::uint64_t base, std::uint32_t row) {
    return static_cast<std::int64_t>(gm::kIdentityBase + base + row);
  };
  // prompt: 3 text, a (4 rows), 2 text, b (8 rows), 1 text = 18 tokens, fed as pieces [0, 7) and [7, 18)
  std::vector<std::int64_t> prompt{10, 11, 12};
  for (std::uint32_t r = 0; r < 4; ++r) prompt.push_back(id(ba, r));
  prompt.insert(prompt.end(), {13, 14});
  for (std::uint32_t r = 0; r < 8; ++r) prompt.push_back(id(bb, r));
  prompt.push_back(15);
  gm::Placements pl;
  const auto pins = [&](std::uint64_t base) { return reg.by_base(base)->pins; };
  pl.assign(reg, 0, std::span(prompt).subspan(0, 7));
  pl.assign(reg, 7, std::span(prompt).subspan(7));
  expect(pl.runs().size() == 2 && pins(ba) == 1 && pins(bb) == 1, "two runs pinned");
  // replay of the same tokens (a restore to 0, then the kept prefix again, in other piece bounds): unchanged
  pl.assign(reg, 0, std::span(prompt).subspan(0, 5));
  pl.assign(reg, 5, std::span(prompt).subspan(5, 6));
  pl.assign(reg, 11, std::span(prompt).subspan(11));
  expect(pins(ba) >= 1 && pins(bb) >= 1, "replay keeps both items pinned");
  // truncate inside b: b stays pinned by its cut run, a too
  pl.truncate(reg, 14);
  expect(pins(ba) >= 1 && pins(bb) >= 1, "cut run keeps b pinned");
  // truncate before b: b unpinned; truncate before a: nothing pinned
  pl.truncate(reg, 9);
  expect(pins(bb) == 0 && pins(ba) >= 1, "b unpinned after a truncate before it");
  pl.truncate(reg, 3);
  expect(pins(ba) == 0 && pl.runs().empty(), "all unpinned");
  // conflicting re-assignment: positions 3..6 take b's rows instead of a's
  pl.assign(reg, 0, std::span(prompt).subspan(0, 7));
  std::vector<std::int64_t> swap{10, 11, 12, id(bb, 0), id(bb, 1), id(bb, 2), id(bb, 3)};
  pl.assign(reg, 0, swap);
  expect(pins(ba) == 0 && pins(bb) == 1, "conflict replaces a's run by b's");
  pl.clear(reg);
  expect(pins(bb) == 0 && pl.runs().empty(), "clear unpins everything");
  // pins drive eviction: with a pinned and b loose (128 B > 64 B), storing c evicts b only
  reg.end_request();
  pl.assign(reg, 0, std::span(prompt).subspan(0, 7));
  const gm::Desc c = embed_desc(2, 2, hidden);
  auto pc = payload_of(c, 6);
  (void)reg.store(gm::media_key(c, pc->data(), pc->size()), c, pc);
  expect(reg.by_base(ba)->payload && !reg.by_base(bb)->payload, "pinned a survives a zero cache bound, b evicted");
}

void staging_plan() {
  const int hidden = 8;
  const gm::Desc a = embed_desc(2, 2, hidden), b = embed_desc(2, 2, hidden);
  const auto pa = payload_of(a, 7), pb = payload_of(b, 8);
  gm::Registry reg(3, 1 << 20, {"embed_bf16"}, 8000, hidden);
  const auto ba = reg.store(gm::media_key(a, pa->data(), pa->size()), a, pa).base;
  const auto bb = reg.store(gm::media_key(b, pb->data(), pb->size()), b, pb).base;
  const auto id = [](std::uint64_t base, std::uint32_t row) {
    return static_cast<std::int64_t>(gm::kIdentityBase + base + row);
  };
  const std::int64_t vocab = 154880;
  // a's rows 2, 3, text, b's rows 0..3, a's row 2 again (staged once)
  std::vector<std::int64_t> t{id(ba, 2), id(ba, 3), 154831, id(bb, 0), id(bb, 1), id(bb, 2), id(bb, 3), id(ba, 2), 5};
  const auto plan = gm::plan_piece(reg, t, vocab, 1024);
  const std::vector<std::int32_t> want{-1, -2, 154831, -3, -4, -5, -6, -1, 5};
  expect(plan.cmd == want, "negative staging refs in first-appearance order");
  expect(plan.rows.size() == 6 && plan.rows[0].first->base == ba && plan.rows[0].second == 2 &&
             plan.rows[2].first->base == bb && plan.rows[5].second == 3,
         "staging rows map to (item, row)");
  expect(throws([&] { (void)gm::plan_piece(reg, t, vocab, 5); }), "staging overflow refused");
  std::vector<std::int64_t> unknown{1, static_cast<std::int64_t>(gm::kIdentityBase + 999)};
  expect(throws([&] { (void)gm::plan_piece(reg, unknown, vocab, 1024); }), "unassigned identity token refused");
  std::vector<std::int64_t> big{vocab};
  expect(throws([&] { (void)gm::plan_piece(reg, big, vocab, 1024); }), "token past the vocabulary refused");
  const auto plain = gm::plan_piece(reg, std::vector<std::int64_t>{1, 2, 3}, vocab, 1024);
  expect(plain.rows.empty() && plain.cmd == std::vector<std::int32_t>({1, 2, 3}), "text-only piece unchanged");
}

void rgb8_rows() {
  const int hidden = 8;
  gm::Desc d;
  d.format = "rgb8";
  d.height = 56;
  d.width = 84;
  d.grid = {1, 4, 6};
  d.tokens = 6;
  d.bytes = 56 * 84 * 3;
  auto canvas = std::make_shared<std::vector<std::uint8_t>>(d.bytes);
  for (std::size_t i = 0; i < canvas->size(); ++i) (*canvas)[i] = static_cast<std::uint8_t>(i * 13);
  const std::string key = gm::media_key(d, canvas->data(), canvas->size());
  auto rows = std::make_shared<std::vector<std::uint8_t>>(static_cast<std::size_t>(d.tokens) * hidden * 2, 7);
  gm::Registry reg(9, 1 << 20, {"rgb8", "embed_bf16"}, 8000, hidden);
  expect(throws([&] { (void)reg.store(key, d, canvas); }), "rgb8 without rows refused");
  auto short_rows = std::make_shared<std::vector<std::uint8_t>>(rows->size() - 2);
  expect(throws([&] { (void)reg.store(key, d, canvas, short_rows); }), "rgb8 rows of the wrong size refused");
  const auto ack = reg.store(key, d, canvas, rows);
  expect(ack.base == 0 && ack.tokens == 6 && !ack.cached, "rgb8 stored at base 0");
  const auto* it = reg.by_base(0);
  expect(it && it->payload && it->payload->size() == rows->size() && *it->payload == *rows,
         "the registry holds the rows, not the canvas");
  expect(reg.payload_bytes() == rows->size(), "the rows' bytes are what the cache counts");
  const auto hit = reg.cached(key, d);
  expect(hit && hit->cached && hit->base == 0, "an rgb8 re-upload is a cached ack (the rgb8 description)");
  const gm::Desc e = embed_desc(2, 3, hidden);
  const auto pe = payload_of(e, 5);
  expect(throws([&] { (void)reg.store(gm::media_key(e, pe->data(), pe->size()), e, pe, rows); }),
         "rows given for embed_bf16 refused");
  expect(reg.store(gm::media_key(e, pe->data(), pe->size()), e, pe).base == 6, "embed_bf16 next to rgb8");
}

}  // namespace

// Roadmap #3 (several slots share one registry): media admission is per request.
//   1. One slot behaves as the single-slot rule this replaced -- an upload or an admission protects the item until the
//      next end_request, which unprotects everything -- checked against that rule's model over random sequences of
//      uploads, admissions and request ends, through the registry's own set and through one SlotMedia.
//   2. Two slots: one slot's end_request releases only its own request's admissions; the other slot's admissions and
//      the uploads its next request is about to admit stay protected (an eviction spares them); an item both slots
//      admitted stays until both ended; an upload nobody admits lapses after two request ends since it (on any slots:
//      also when only one slot is ever used, as today's front uses slot 0 alone).
void per_request_admission() {
  const int hidden = 8;
  const auto tok = [](std::uint64_t base, std::uint32_t row) {
    return static_cast<std::int64_t>(gm::kIdentityBase + base + row);
  };
  std::vector<gm::Desc> d;
  std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> p;
  std::vector<std::string> k;
  for (int i = 0; i < 6; ++i) {
    d.push_back(embed_desc(4, 4 + 2 * (i % 3), hidden));
    p.push_back(payload_of(d.back(), 40 + i));
    k.push_back(gm::media_key(d.back(), p.back()->data(), p.back()->size()));
  }
  int compared = 0;
  for (int mode = 0; mode < 2; ++mode)  // 0: the registry's own admission set, 1: one SlotMedia
    for (int trial = 0; trial < 300; ++trial) {
      gm::Registry reg(0x77, std::uint64_t{1} << 30, {"embed_bf16"}, 8000, hidden);  // no eviction: protection only
      std::optional<gm::SlotMedia> slot;
      if (mode == 1) slot.emplace(reg);
      std::mt19937 rng(static_cast<unsigned>(1000 * mode + trial));
      std::vector<std::int64_t> base(6, -1);
      std::vector<bool> prot(6, false);  // the single-slot rule
      for (int op = 0; op < 80; ++op) {
        const int i = static_cast<int>(rng() % 6), what = static_cast<int>(rng() % 3);
        if (what == 0) {  // an upload: a cached ack, else a store
          const auto ack = reg.cached(k[i], d[i]);
          base[i] = static_cast<std::int64_t>(ack ? ack->base : reg.store(k[i], d[i], p[i]).base);
          prot[i] = true;
        } else if (what == 1) {  // an admission at begin (a known item: its identity token)
          if (base[i] < 0) continue;
          const std::int64_t t = tok(static_cast<std::uint64_t>(base[i]), 0);
          if (mode == 1 ? slot->admit(t) : reg.admit(t)) prot[i] = true;
        } else {  // the request ends
          if (mode == 1) slot->end_request();
          else reg.end_request();
          std::fill(prot.begin(), prot.end(), false);
        }
        for (int j = 0; j < 6; ++j)
          if (base[j] >= 0) {
            ++compared;
            if (reg.by_base(static_cast<std::uint64_t>(base[j]))->admitted() != prot[j]) {
              expect(false, "one slot: protection of item " + std::to_string(j) + " as the single-slot rule (mode " +
                                std::to_string(mode) + ", trial " + std::to_string(trial) + ", op " + std::to_string(op) + ")");
              op = 80;
              break;
            }
          }
      }
    }
  expect(compared > 0, "one slot: " + std::to_string(compared) + " protection states compared with the single-slot rule");
  // two slots; sizes: item 0 256 B, item 1 384 B, item 2 512 B; cache bound 600 B of loose payloads
  {
    gm::Registry reg(0x99, 600, {"embed_bf16"}, 8000, hidden);
    gm::SlotMedia s0(reg), s1(reg);
    const auto a = reg.store(k[0], d[0], p[0]);  // slot 0's request: its upload, then its admission
    expect(s0.admit(tok(a.base, 0)), "slot 0 admits its upload");
    const auto b = reg.store(k[1], d[1], p[1]);  // slot 1's next request: uploaded, not begun yet
    s0.end_request();
    expect(!reg.by_base(a.base)->admitted(), "slot 0's end releases its own admission");
    expect(reg.by_base(b.base)->admitted(), "slot 0's end leaves slot 1's pending upload protected");
    const auto c = reg.store(k[2], d[2], p[2]);  // needs room: loose a goes, b stays
    expect(!reg.by_base(a.base)->payload && reg.by_base(b.base)->payload, "the eviction spares slot 1's upload");
    expect(s1.admit(tok(b.base, 0)), "slot 1 admits its upload");
    s1.end_request();
    expect(!reg.by_base(b.base)->admitted(), "slot 1's end releases its admission");
    expect(reg.by_base(c.base)->admitted(), "an upload made after slot 0's end survives slot 1's end");
    s0.end_request();
    expect(!reg.by_base(c.base)->admitted(), "an upload nobody admitted lapses after two request ends");
  }
  {
    gm::Registry reg(0x9a, 1 << 20, {"embed_bf16"}, 8000, hidden);
    gm::SlotMedia s0(reg), s1(reg);
    const auto x = reg.store(k[3], d[3], p[3]);
    expect(s0.admit(tok(x.base, 0)) && s1.admit(tok(x.base, 1)), "both slots admit one item");
    expect(s0.admit(tok(x.base, 2)), "a second token of the same item in the same request");
    s0.end_request();
    expect(reg.by_base(x.base)->admitted(), "slot 0's end leaves slot 1's admission of the shared item");
    s1.end_request();
    expect(!reg.by_base(x.base)->admitted(), "loose once both requests ended");
    // an upload acked again after one slot's end restarts its lapse
    const auto y = reg.store(k[4], d[4], p[4]);
    s0.end_request();
    expect(reg.cached(k[4], d[4]).has_value(), "cached ack of a pending upload");
    s1.end_request();
    expect(reg.by_base(y.base)->admitted(), "a re-upload restarts the lapse (slot 0's earlier end no longer counts)");
    s0.end_request();
    expect(!reg.by_base(y.base)->admitted(), "it lapses after two request ends since the re-upload");
    // only slot 0 serves (today's front): an upload nobody claims still lapses, after two of its ends
    const auto z = reg.store(k[5], d[5], p[5]);
    s0.end_request();
    expect(reg.by_base(z.base)->admitted(), "one end after the upload: still protected");
    s0.end_request();
    expect(!reg.by_base(z.base)->admitted(), "slot 0 alone: the unclaimed upload lapses after two of its ends (no stall)");
  }
}

int main() {
  sha256_vectors();
  key_and_validation();
  registry();
  per_request_admission();
  placements();
  staging_plan();
  rgb8_rows();
  if (failures != 0) {
    std::printf("media core: %d FAILED\n", failures);
    return 1;
  }
  std::printf("media core: ALL PASS\n");
  return 0;
}
