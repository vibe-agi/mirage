// Persistent CUDA pipeline stage. The parent sends one command at a time
// on private pipes. No rank receives checkpoint code or executable payloads.
#include "prefix.cuh"
#include "cold.cuh"
#ifdef K31_ROCE
#include "bulk_link.hpp"
#endif
#include <iostream>
#include <memory>

using namespace mirage::k31;

namespace {
struct Stage {
  Arena arena;
#ifdef K31_ROCE
  std::unique_ptr<BulkLink> link;
#endif
  Work work;
  Batch<small_batch> small{arena};
  Batch<large_batch> large{arena};
  int begin, end, cap, pos = 0;
  std::vector<Block> stack;
  std::optional<Head> head;
  std::optional<Draft> draft;
  float* taps;
  int valid_draft = 0;
  int width(int layer, bool capture = true) const {
    return frame_size(layer) + (taps && capture ? taps_before(layer) * hidden : 0);
  }
  std::vector<std::pair<int, uint8_t*>> snaps;
  size_t kda_count = 0;
  // During verification keep one full recurrent checkpoint. Subsequent
  // speculative boundaries store only the inputs needed to replay the
  // convolution and recurrence. Long-lived prefix slots remain independent.
  struct Replay {
    BF raw[3 * wide], forget[wide], beta[heads];
  };
  int verify_first = 0;
  int captured = -1;
  Stage(const std::string& dir, int first, int last, int capacity, int snapshots, bool with_head,
        bool speculate)
      : work(arena, capacity), begin(first), end(last), cap(capacity),
        taps(speculate ? arena.alloc(tap_width) : nullptr) {
    if (first < 0 || first > last || last > layers || snapshots < 0 || snapshots > 32)
      throw std::invalid_argument("invalid pipeline geometry");
    stack.reserve(end - begin);
    for (int i = first; i < last; ++i) {
      Shard f(arena, shard_path(dir, i), layer_prefix(i));
      stack.emplace_back(f, i, cap);
      if (stack.back().kda)
        ++kda_count;
      std::fprintf(stderr, "loaded layer %d (%zu bytes)\n", i, f.bytes);
    }
    if (with_head) {
      Shard f(arena, shard_path(dir, layers), "language_model.");
      head.emplace(f);
      if (speculate) {
        Shard d(arena, dir + "/dflash2/model.safetensors", "");
        draft.emplace(d, snapshots);
      }
    }
    verify_first = speculate && snapshots >= draft_len + 1 ? snapshots - (draft_len - 1) : snapshots;
    for (int i = 0; i < snapshots; i++) {
      size_t bytes = i > verify_first ? sizeof(Replay) : Kda::bytes;
      snaps.emplace_back(-1, kda_count ? arena.alloc<uint8_t>(kda_count * bytes) : nullptr);
    }
    checked(cudaDeviceSynchronize());
    size_t free = 0, total = 0;
    checked(cudaMemGetInfo(&free, &total));
    std::fprintf(stderr, "ready [%d,%d) KDA=%zu DSA=%zu capacity=%d free=%.2fGiB\n", begin, end, kda_count,
                 stack.size() - kda_count, cap, free / double(1ULL << 30));
  }
  void reset() {
    for (auto& b : stack)
      if (b.kda)
        b.kda->clear();
    for (auto& s : snaps)
      s.first = -1;
    pos = 0;
    valid_draft = 0;
    captured = -1;
  }
  bool draft_ready() const { return !draft || valid_draft >= std::min(pos, draft_window); }
  void snapshot(int id, bool save) {
    if (save && !draft_ready())
      throw std::runtime_error("incomplete draft checkpoint");
    int& stamp = snaps.at(id).first;
    if (!save && (stamp < 0 || stamp > pos))
      throw std::runtime_error("bad snapshot");
    if (save && id >= verify_first) {
      if (id > verify_first && (captured != id || snaps[id - 1].first != pos - 1))
        throw std::runtime_error("nonsequential draft boundary");
      for (int j = id + 1; j < int(snaps.size()); ++j)
        snaps[j].first = -1;
    }
    if (!save || id <= verify_first) {
      size_t k = 0;
      for (auto& l : stack)
        if (l.kda) {
          void* rec = l.kda->state;
          void* dst = snaps[std::min(id, verify_first)].second + k * Kda::bytes;
          checked(cudaMemcpyAsync(save ? dst : rec, save ? rec : dst, Kda::bytes, cudaMemcpyDeviceToDevice));
          for (int j = verify_first + 1; j <= id; j++) {
            const auto& delta = reinterpret_cast<const Replay*>(snaps[j].second)[k];
            l.kda->update(delta.raw, delta.forget, delta.beta, work.w);
          }
          k++;
        }
    }
    captured = -1;
    if (draft)
      draft->checkpoint(id, save);
    if (save)
      stamp = pos;
    else {
      pos = stamp;
      valid_draft = std::min(pos, draft_window);
      // MLA KV is append-only. Later rows cannot be reused after a branch.
      for (auto& s : snaps)
        if (s.first > pos)
          s.first = -1;
    }
  }
  void embed(int id, float* dest) {
    if (!head || id < 0 || id >= vocab)
      throw std::invalid_argument("invalid token or missing embedding");
    cast(head->embed + size_t(id) * hidden, work.frame, hidden);
    checked(cudaGetLastError());
    checked(cudaMemcpy(dest, work.frame, hidden * sizeof(float), cudaMemcpyDeviceToHost));
  }
  // No persistent scratch reservation. Only address space beyond the end
  // of this input may be used. Saved checkpoints reference earlier rows.
  bool bulk(int n, bool capture, bool send, bool direct = false) {
#ifndef K31_ROCE
    if (direct)
      throw std::runtime_error("RoCE not compiled");
#endif
    if (n < 64 || n > 1024 || pos + n > 65536)
      return false;
    const int valid = n;
    // Small cuBLAS tiles (notably 96 rows) select a different reduction.
    // Keep the Tensor Core shape in the same family as full 1024-row slabs.
#ifdef K31_TENSOR
    n = (n + 127) & ~127;
#else
    n = (n + 31) & ~31;
#endif
    BF* unused[2]{};
    int banks = 0;
    for (auto& l : stack) {
      if (l.dsa)
        unused[banks++] = l.dsa->kv;
      if (banks == 2)
        break;
    }
    if (!banks)
      return false;
    capture = capture && taps;
    int offset = (pos + n + 1) & ~1;
    if (offset >= cap)
      return false;
    size_t bytes = size_t(cap - offset) * kv_width * sizeof(BF);
    size_t frames = size_t(n) *
                        (frame_size(end) + (capture ? tap_width : 0) + 2 * hidden + blocks(layers) + 1) *
                        sizeof(float) +
                    2048;
    // Two latent arrays per top-k route, compression, router scores,
    // indices and the largest padded group allocation. Include the LUT
    // and alignment in the fixed reserve. These arrays do not coexist
    // with the attention projections.
    constexpr size_t per_row = (2 * top * latent + latent + experts + 5 * top) * sizeof(float);
    constexpr size_t padding = size_t(experts) * (reuse - 1) * latent * sizeof(float);
    size_t scratch = size_t(n) * per_row + std::max<size_t>(padding + (1u << 20), 180u << 20);
    if (begin == 0) {
      // Dense projections can materialize a full BF16 weight matrix
      // together with the gate, up, input and product buffers.
      scratch = std::max<size_t>(scratch, size_t(dense_width) * hidden * 2 +
                                              size_t(n) * (3 * dense_width + hidden) * 4);
    }
    if (bytes < frames || bytes < scratch || (banks == 1 && bytes < frames + scratch))
      return false;
    auto bank = [&](int i) {
      return Workspace{reinterpret_cast<uint8_t*>(unused[i] + size_t(offset) * kv_width), bytes};
    };
    ColdBlock cb(bank(0), n, end, capture);
    // Frames live throughout the stage. The next DSA slab can supply
    // independent temporary space without reserving any extra memory.
    if (banks > 1)
      cb.scratch = bank(1);
    // Consume complete rows before producing a reply. Do not retain a
    // second full batch of host activations while CUDA owns the frames.
    constexpr int rows = 8;
    int in_width = width(begin, capture), out_width = width(end, capture);
    Vec slab;
    float* host;
#ifdef K31_ROCE
    if (direct) {
      if (!link || (send && out_width > 11 * hidden) || in_width > 11 * hidden)
        throw std::runtime_error("invalid RoCE batch");
      host = static_cast<float*>(link->buffer());
    } else
#endif
    {
      slab.resize(rows * std::max(in_width, out_width));
      host = slab.data();
    }
    if (valid < n)
      checked(cudaMemsetAsync(cb.frames + valid * cb.ld, 0, (n - valid) * cb.ld * sizeof(float)));
    for (int i = 0; i < valid; i += rows) {
      int take = std::min(rows, valid - i);
#ifdef K31_ROCE
      if (direct && begin)
        link->receive(pos + i, take * in_width * sizeof(float));
      else
#endif
      {
        if (!std::cin.read(reinterpret_cast<char*>(host), take * in_width * sizeof(float)))
          throw std::runtime_error("short prefill input");
      }
      checked(cudaMemcpy2D(cb.frames + i * cb.ld, cb.ld * 4, host, in_width * 4, frame_size(begin) * 4, take,
                           cudaMemcpyHostToDevice));
      if (capture && taps_before(begin))
        checked(cudaMemcpy2D(cb.features + i * tap_width, tap_width * 4, host + frame_size(begin),
                             in_width * 4, taps_before(begin) * hidden * 4, take, cudaMemcpyHostToDevice));
    }
    for (auto& l : stack)
      cb.step(l, work, pos, valid);
    if (draft) {
      if (capture) {
        auto ar = cb.scratch;
        auto* packed = ar.take<BF>(128 * tap_width);
        auto* x = ar.take(128 * hidden);
        auto* kv = ar.take(128 * kv_width);
        draft->append_bulk(cb.features, pos, valid, packed, x, kv);
        valid_draft = std::min(draft_window, valid_draft + valid);
      } else
        valid_draft = 0;
    }
    checked(cudaGetLastError());
    work.check_routes();
    pos += valid;
    std::cout << "ok " << pos << " " << (send && !direct ? valid * out_width : 0) << "\n";
    for (int i = 0; send && i < valid; i += rows) {
      int take = std::min(rows, valid - i);
      checked(cudaMemcpy2D(host, out_width * 4, cb.frames + i * cb.ld, cb.ld * 4, cb.ld * 4, take,
                           cudaMemcpyDeviceToHost));
      if (capture && taps_before(end))
        checked(cudaMemcpy2D(host + cb.ld, out_width * 4, cb.features + i * tap_width, tap_width * 4,
                             taps_before(end) * hidden * 4, take, cudaMemcpyDeviceToHost));
#ifdef K31_ROCE
      if (direct)
        link->send(pos - valid + i, take * out_width * sizeof(float));
      else
#endif
        std::cout.write(reinterpret_cast<const char*>(host), take * out_width * sizeof(float));
    }
    std::cout.flush();
    if (!std::cout)
      throw std::runtime_error("prefill output closed");
    return true;
  }
  void step(const float* input, float* out, bool logits, int count, bool capture) {
    if (pos + count > cap)
      throw std::out_of_range("context exhausted");
    capture = capture && taps;
    auto frame = [&](int b) {
      return count == 1 ? work.frame : count == large_batch ? large.frame(b) : small.frame(b);
    };
    auto features = [&](int b) {
      return count == 1 ? taps : count == large_batch ? large.taps(b) : small.taps(b);
    };
    for (int b = 0; b < count; b++) {
      auto* row = input + b * width(begin, capture);
      checked(cudaMemcpy(frame(b), row, frame_size(begin) * sizeof(float), cudaMemcpyHostToDevice));
      if (capture && taps_before(begin))
        checked(cudaMemcpy(features(b), row + frame_size(begin), taps_before(begin) * hidden * sizeof(float),
                           cudaMemcpyHostToDevice));
    }
    captured = -1;
    Replay* replay = nullptr;
    if (count == 1 && verify_first < int(snaps.size()) && snaps[verify_first].first >= 0) {
      int next = verify_first + 1 + pos - snaps[verify_first].first;
      if (next > verify_first && next < int(snaps.size()) && snaps[next - 1].first == pos) {
        replay = reinterpret_cast<Replay*>(snaps[next].second);
        captured = next;
      }
    }
    for (auto& l : stack) {
      if (count == large_batch)
        large.step(l, work, pos, capture);
      else if (count == small_batch)
        small.step(l, work, pos, capture);
      else {
        int j = taps_before(l.layer);
        l.step(work, pos, capture && j < taps_before(l.layer + 1) ? taps + j * hidden : nullptr);
        if (replay && l.kda) {
          checked(cudaMemcpyAsync(replay->raw, work.w.raw, sizeof(replay->raw), cudaMemcpyDeviceToDevice));
          checked(
              cudaMemcpyAsync(replay->forget, work.w.f, sizeof(replay->forget), cudaMemcpyDeviceToDevice));
          checked(cudaMemcpyAsync(replay->beta, work.w.beta, sizeof(replay->beta), cudaMemcpyDeviceToDevice));
          ++replay;
        }
      }
    }
    if (draft) {
      if (capture) {
        draft->append(features(0), pos, count);
        valid_draft = std::min(draft_window, valid_draft + count);
      } else
        valid_draft = 0;
    }
    checked(cudaGetLastError());
    if (logits) {
      if (!head || end != layers)
        throw std::invalid_argument("head requested before final layer");
      if (count > 1)
        checked(cudaMemcpyAsync(work.frame, frame(count - 1), frame_size(layers) * sizeof(float),
                                cudaMemcpyDeviceToDevice));
      head->step(work);
      checked(cudaGetLastError());
      checked(cudaMemcpy(out, head->logits, vocab * sizeof(float), cudaMemcpyDeviceToHost));
    } else if (out) {
      for (int b = 0; b < count; b++) {
        auto* row = out + b * width(end, capture);
        checked(cudaMemcpy(row, frame(b), frame_size(end) * sizeof(float), cudaMemcpyDeviceToHost));
        if (capture && taps_before(end))
          checked(cudaMemcpy(row + frame_size(end), features(b), taps_before(end) * hidden * sizeof(float),
                             cudaMemcpyDeviceToHost));
      }
    }
    pos += count;
  }
};

template <class T> void read_buffer(std::vector<T>& v) {
  if (!std::cin.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T)))
    throw std::runtime_error("short input frame");
}
void reply(int pos, const Vec& data = {}) {
  std::cout << "ok " << pos << " " << data.size() << "\n";
  if (!data.empty())
    std::cout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
  std::cout.flush();
  if (!std::cout)
    throw std::runtime_error("stage disconnected");
}
} // namespace

int main(int argc, char** argv) try {
  if (argc != 7 && argc != 8)
    throw std::runtime_error("usage: k31_stage DIR BEGIN END CAPACITY SNAPSHOTS HEAD [DFLASH]");
  std::ios::sync_with_stdio(false);
  Stage stage(argv[1], std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
              std::stoi(argv[6]) != 0, argc == 8 && std::stoi(argv[7]) != 0);
  reply(stage.pos);
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    char op;
    int p, n;
    if (!(in >> op))
      throw std::runtime_error("empty stage command");
    if (op == 'Q')
      break;
#ifdef K31_ROCE
    if (op == 'N') {
      int rank;
      if (!(in >> rank) || stage.link || stage.pos || rank < 0 || rank > 3 || stage.begin != 24 * rank ||
          stage.end != std::min(24 * (rank + 1), layers) || stage.cap != (1 << 20))
        throw std::runtime_error("unexpected RoCE setup");
      stage.link = std::make_unique<BulkLink>(rank);
      reply(stage.pos);
      continue;
    }
    if (op == 'T' || op == 't') {
      if (!(in >> p >> n) || p != stage.pos || !stage.bulk(n, op == 'T', stage.end < layers, true))
        throw std::runtime_error("invalid RoCE prefill command");
      continue;
    }
#endif
    if (op == 'R')
      stage.reset();
    else if (op == 'S' || op == 'L') {
      if (!(in >> n))
        throw std::runtime_error("missing checkpoint index");
      stage.snapshot(n, op == 'S');
    } else if (op == 'H' || op == 'I' || op == 'W') {
      int slot = 0;
      std::string key;
      if (!(in >> slot >> n >> key) || n > stage.cap)
        throw std::invalid_argument("bad prefix metadata");
      bool ok = false;
      if (const char* root = std::getenv("MIRAGE_K31_PREFIX_DIR"); root && *root) {
        PrefixFile cache(root, slot, stage.begin, stage.end, n, stage.taps != nullptr, key);
        if (op == 'H')
          ok = cache.match();
        else {
          bool save = op == 'W';
          if (save && (stage.pos != n || !stage.draft_ready()))
            throw std::runtime_error("bad prefix save position");
          if (!save)
            stage.reset();
          ok = cache.transfer(save, stage.stack, stage.draft ? &*stage.draft : nullptr, n);
          if (!save) {
            if (ok) {
              stage.pos = n;
              stage.valid_draft = draft_window;
            } else
              stage.reset();
          }
        }
      }
      reply(stage.pos, Vec{ok ? 1.f : 0.f});
      continue;
    } else if (op == 'D') {
      if (!(in >> n) || !stage.draft || !stage.draft_ready() || stage.pos + draft_len > stage.cap)
        throw std::invalid_argument("draft unavailable");
      auto guesses = stage.draft->propose(*stage.head, n, stage.pos);
      reply(stage.pos, Vec(guesses.begin(), guesses.end()));
      continue;
    } else if (op == 'E') {
      if (!(in >> n) || n < 1 || n > 1025)
        throw std::invalid_argument("bad embedding count");
      std::vector<int32_t> ids(n);
      read_buffer(ids);
      Vec v(n * hidden);
      for (int i = 0; i < n; ++i)
        stage.embed(ids[i], v.data() + i * hidden);
      reply(stage.pos, v);
      continue;
    } else if (op == 'F' || op == 'G' || op == 'P' || op == 'f' || op == 'p' || op == 'V') {
      const bool greedy = op == 'V';
      if (greedy)
        op = 'G';
      bool capture = op != 'f' && op != 'p';
      if (op == 'f')
        op = 'F';
      if (op == 'p')
        op = 'P';
      if (!(in >> p >> n) || p != stage.pos || n < 1 || n > 1024 || p + n > stage.cap)
        throw std::runtime_error("invalid forward position or length");
      if (op != 'G' && stage.bulk(n, capture, op == 'F'))
        continue;
      Vec x(n * stage.width(stage.begin, capture));
      read_buffer(x);
      Vec y(op == 'F' ? n * stage.width(stage.end, capture) : op == 'G' ? vocab : 0);
      for (int i = 0; i < n;) {
        int count = n - i >= large_batch ? large_batch : n - i >= small_batch ? small_batch : 1;
        bool last = op == 'G' && i + count == n;
        float* dest =
            op == 'F' ? y.data() + i * stage.width(stage.end, capture) : (last ? y.data() : nullptr);
        stage.step(x.data() + i * stage.width(stage.begin, capture), dest, last, count, capture);
        i += count;
      }
      stage.work.check_routes();
      if (greedy) {
        // Same first-index tie break as Python. Every vocabulary ID is
        // exactly representable on the existing float32 response channel.
        int best = 0;
        for (int id = 0; id < vocab; id++) {
          if (!std::isfinite(y[id])) {
            best = -1;
            break;
          }
          if (y[id] > y[best])
            best = id;
        }
        reply(stage.pos, Vec{float(best)});
      } else
        reply(stage.pos, y);
      continue;
    } else
      throw std::runtime_error("unknown command");
    checked(cudaDeviceSynchronize());
    reply(stage.pos);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "K3.1 stage: %s\n", e.what());
  return 1;
}
