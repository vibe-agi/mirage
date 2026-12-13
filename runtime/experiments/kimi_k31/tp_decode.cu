// 4-rank EP/TP text worker. Each rank owns a quarter of the heads,
// complete output rows and 224 original JANGT experts per MoE layer.
#include "tp_prefill.cuh"
#include "prefix.cuh"
#include "rdma_idle_gate.hpp"
#include <iostream>
namespace mirage::k31 {
namespace {
namespace tp = mirage::tp2_serving;
using Blob = std::vector<std::byte>;
std::vector<Blob> exchange(const Blob& local) {
  std::cout << "link " << local.size() << "\n";
  if (!local.empty())
    std::cout.write(reinterpret_cast<const char*>(local.data()), local.size());
  std::cout.flush();
  std::vector<Blob> all(4);
  for (auto& b : all) {
    uint32_t n = 0;
    if (!std::cin.read(reinterpret_cast<char*>(&n), 4) || n > 65536)
      throw std::runtime_error("bad handshake");
    b.resize(n);
    if (n && !std::cin.read(reinterpret_cast<char*>(b.data()), n))
      throw std::runtime_error("short handshake");
  }
  return all;
}
auto setup(int rank, tp::RdmaIdleGate& idle) {
  tp::RdmaGatherConfig cfg;
  cfg.world = 4;
  cfg.rank = rank;
  cfg.max_bytes = TpLink::max_count * sizeof(float);
  cfg.idle_gate = &idle;
  cfg.idle_nap = std::chrono::milliseconds(50);
  cfg.idle_strict = true;
  cfg.slots = 4;
  cfg.progress_timeout = std::chrono::seconds(30);
  auto r = tp::create_rdma_gather(cfg);
  std::vector<std::vector<tp::RdmaAddress>> a;
  for (auto& b : exchange(tp::encode_addresses(r->addresses())))
    a.push_back(tp::decode_addresses(b));
  auto plan = tp::plan_ring(a, cfg.devices_per_link);
  r->connect(exchange(r->open(plan, a)));
  exchange({});
  r->start();
  return r;
}
} // namespace
} // namespace mirage::k31

using namespace mirage::k31;
namespace {
constexpr int leader = 3;
constexpr size_t local_state = Kda::bytes / world;

struct Model {
  Arena mem;
  int rank, capacity, slots, position = 0;
  Work work;
  Workspace bulk_space{mem.alloc<uint8_t>(tp_workspace_bytes), tp_workspace_bytes};
  TpRows<1> one{mem};
  TpRows<16> prefill{mem};
  TpRows<proposal_batch> five{mem};
  std::vector<Block> stack;
  std::optional<Head> head;
  std::optional<Draft> draft;
  std::vector<uint8_t*> checkpoints;
  std::vector<int> stamps;
  float* scores = nullptr;
  tp::RdmaIdleGate idle;
  std::unique_ptr<tp::RdmaGather> transport;
  std::optional<TpLink> link;

  Model(const std::string& folder, const std::string& raw, int r, int cap, int keep, bool speculate)
      : rank(r), capacity(cap), slots(keep), work(mem, cap) {
    if (rank < 0 || rank >= world || cap > 65536 || keep < 2 || keep > 4)
      throw std::invalid_argument("invalid TP dimensions");
    stack.reserve(layers);
    int recurrent = 0;
    for (int i = 0; i < layers; i++) {
      Shard file(mem, shard_path(folder, i), layer_prefix(i), false, rank);
      stack.emplace_back(file, i, cap);
      if (stack.back().kda)
        recurrent++;
      if ((i + 1) % 12 == 0 || i == layers - 1)
        std::cerr << "TP rank " << rank << " loaded " << i + 1 << " layers\n";
    }
    int count = slots + (speculate ? proposal_batch - 1 : 0);
    stamps.assign(count, -1);
    // The next forward invalidates all draft rollback points before using
    // prefill scratch. Persistent snapshots must stay in separate storage.
    auto temp = bulk_space;
    for (int i = 0; i < count; i++)
      checkpoints.push_back(i < slots ? mem.alloc<uint8_t>(local_state * recurrent)
                                      : temp.take<uint8_t>(local_state * recurrent));
    if (rank == leader) {
      Shard f(mem, shard_path(raw, layers), "language_model.");
      head.emplace(f);
      if (speculate) {
        Shard d(mem, raw + "/dflash2/model.safetensors", "");
        draft.emplace(d, count);
        scores = mem.alloc(proposal_batch * vocab);
      }
    }
    checked(cudaDeviceSynchronize());
    transport = setup(rank, idle);
    link.emplace(rank, *transport, mem);
    size_t free, total;
    checked(cudaMemGetInfo(&free, &total));
    std::cerr << "TP rank " << rank << " ready, free " << free / double(1ull << 30) << " GiB\n";
  }

  void reset() {
    for (auto& b : stack)
      if (b.kda)
        b.kda->clear();
    std::fill(stamps.begin(), stamps.end(), -1);
    position = 0;
  }
  void snapshot(int id, bool save) {
    int& stamp = stamps.at(id);
    if (save && id >= slots)
      throw std::invalid_argument("reserved TP verification slot");
    if (!save && (stamp < 0 || stamp > position))
      throw std::invalid_argument("stale TP checkpoint");
    int k = 0;
    for (auto& b : stack)
      if (b.kda) {
        void* dst = checkpoints[id] + local_state * k++;
        void* src = b.kda->state;
        checked(cudaMemcpyAsync(save ? dst : src, save ? src : dst, local_state, cudaMemcpyDeviceToDevice));
      }
    if (draft)
      draft->checkpoint(id, save);
    if (save)
      stamp = position;
    else {
      position = stamp;
      for (auto& p : stamps)
        if (p > position)
          p = -1;
    }
  }
  bool disk(char op, int slot, int n, const std::string& key) {
    const char* folder = std::getenv("MIRAGE_K31_PREFIX_DIR");
    if (!folder)
      return false;
    PrefixFile file(folder, slot, rank, layers, n, draft.has_value(), key);
    if (op == 'H')
      return file.match();
    if (op == 'W') {
      if (position != n)
        throw std::runtime_error("TP prefix does not match state");
      return file.transfer(true, stack, draft ? &*draft : nullptr, n);
    }
    reset();
    if (!file.transfer(false, stack, draft ? &*draft : nullptr, n)) {
      reset();
      return false;
    }
    position = n;
    return true;
  }
  void embed(const int* ids, int n, float* frames) {
    constexpr int chunk = TpLink::max_count / hidden;
    for (int start = 0; start < n; start += chunk) {
      int size = std::min(chunk, n - start);
      if (rank == leader) {
        for (int b = 0; b < size; b++) {
          int id = ids[start + b];
          auto* dst = link->send + b * hidden;
          if (id >= 0)
            cast(head->embed + size_t(id) * hidden, dst, hidden);
          else {
            // The frontend has already decoded and validated the image.
            Vec row(hidden);
            if (!std::cin.read(reinterpret_cast<char*>(row.data()), hidden * 4))
              throw std::runtime_error("short visual embedding");
            checked(cudaMemcpy(dst, row.data(), hidden * 4, cudaMemcpyHostToDevice));
          }
        }
      } else
        checked(cudaMemsetAsync(link->send, 0, size * hidden * 4));
      link->gather(size * hidden);
      checked(cudaMemcpy2DAsync(frames + start * full_frame, full_frame * 4,
                                link->recv + leader * size * hidden, hidden * 4, hidden * 4, size,
                                cudaMemcpyDeviceToDevice));
    }
  }
  void bulk(const int* ids, int valid, int padded) {
    TpCold slab(*link, bulk_space, padded, draft.has_value());
    embed(ids, valid, slab.cb.frames);
    if (padded > valid)
      checked(cudaMemsetAsync(slab.cb.frames + valid * full_frame, 0, (padded - valid) * full_frame * 4));
    for (auto& block : stack)
      slab.step(block, work, position, valid);
    if (draft) {
      auto ar = slab.scratch;
      auto* packed = ar.take<BF>(128 * tap_width);
      auto* x = ar.take(128 * hidden);
      auto* kv = ar.take(128 * kv_width);
      draft->append_bulk(slab.cb.features, position, valid, packed, x, kv);
    }
    position += valid;
  }
  template <int N>
  void evaluate(TpRows<N>& rows, const int* ids, int verify, int count, char mode, Vec& result) {
    embed(ids, N, rows.frames);
    int k = 0;
    for (auto& block : stack) {
      rows.step(
          block, *link, work, position,
          [&](const Kda& a, int b) {
            if (verify >= 0 && verify + b < count - 1)
              checked(cudaMemcpyAsync(checkpoints.at(slots + verify + b) + local_state * k, a.state,
                                      local_state, cudaMemcpyDeviceToDevice));
          },
          draft.has_value());
      if (block.kda)
        k++;
    }
    // The full BF16 head lives beside the draft. Share its reads over
    // the proposal group without changing any target dot product order.
    if constexpr (N == proposal_batch) {
      if (head && mode == 'V') {
        if (!scores || !head->head.bf)
          throw std::runtime_error("missing verification head");
        RowPtr<float, N> x, y;
        for (int i = 0; i < N; i++) {
          auto& tmp = rows.w[i];
          head->tail.run(rows.frame(i), blocks(layers) + 1, tmp);
          x.p[i] = tmp.input;
          y.p[i] = scores + i * vocab;
        }
        batched_gemv<1><<<vocab / warps, threads>>>(head->head.bf, nullptr, x, y, hidden);
        checked(cudaGetLastError());
      }
    }
    if (draft && verify < 0)
      draft->append(rows.features, position, N);
    for (int b = 0; b < N; b++) {
      if (draft && verify >= 0)
        draft->append(rows.taps(b), position + b, 1);
      if (verify >= 0 && verify + b < count - 1) {
        int slot = slots + verify + b;
        stamps.at(slot) = position + b + 1;
        if (draft)
          draft->checkpoint(slot, true);
      }
      if (rank != leader || mode == 'P' || (mode == 'G' && b != N - 1))
        continue;
      float* output = scores;
      if (N != proposal_batch || mode != 'V') {
        checked(cudaMemcpyAsync(work.frame, rows.frame(b), full_frame * 4, cudaMemcpyDeviceToDevice));
        head->step(work);
        checked(cudaGetLastError());
        output = head->logits;
      } else
        output += b * vocab;
      auto logits = read_back(output, vocab);
      if (mode == 'V') {
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
          throw std::runtime_error("invalid TP logits");
        result.push_back(float(std::max_element(logits.begin(), logits.end()) - logits.begin()));
      } else
        result = std::move(logits);
    }
    position += N;
  }
  Vec run(char mode, int pos, const std::vector<int>& ids) {
    int n = int(ids.size());
    if (position != pos || pos + n > capacity || n <= 0 || n > tp_batch ||
        (mode == 'V' && n > proposal_batch))
      throw std::invalid_argument("TP position or length mismatch");
    for (int id : ids)
      if (id < (mode == 'V' ? 0 : -1) || id >= vocab)
        throw std::invalid_argument("TP token out of range");
    std::fill(stamps.begin() + slots, stamps.end(), -1);
    Vec result;
    int padded = n <= 256 ? 256 : tp_batch;
    if (mode == 'P' && n >= 64 && position + padded <= capacity) {
      bulk(ids.data(), n, padded);
    } else
      for (int j = 0; j < n;) {
        int batch = n - j >= 16 ? 16 : (n - j >= proposal_batch ? proposal_batch : 1);
        char op = mode == 'G' && j + batch != n ? 'P' : mode;
        int mark = mode == 'V' ? j : -1;
        if (batch == 16)
          evaluate(prefill, ids.data() + j, mark, n, op, result);
        else if (batch == proposal_batch)
          evaluate(five, ids.data() + j, mark, n, op, result);
        else
          evaluate(one, ids.data() + j, mark, n, op, result);
        j += batch;
      }
    work.check_routes();
    if (!transport->failure().empty())
      throw std::runtime_error(transport->failure());
    return result;
  }
};
void reply(int position, const Vec& result = {}) {
  checked(cudaStreamSynchronize(cudaStreamPerThread));
  std::cout << "ok " << position << " " << result.size() << "\n";
  if (!result.empty())
    std::cout.write(reinterpret_cast<const char*>(result.data()), result.size() * 4);
  std::cout.flush();
  if (!std::cout)
    throw std::runtime_error("TP controller disconnected");
}
} // namespace
int main(int argc, char** argv) try {
  if (argc != 7)
    throw std::invalid_argument("usage: k31_tp DIR RAW RANK CAPACITY CHECKPOINTS DFLASH");
  std::ios::sync_with_stdio(false);
  Model model(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
              std::stoi(argv[6]) != 0);
  reply(0);
  std::string line;
  while (true) {
    model.idle.set_idle();
    if (!std::getline(std::cin, line))
      break;
    model.idle.activate();
    std::istringstream in(line);
    char op;
    int n, pos;
    if (!(in >> op))
      throw std::invalid_argument("missing TP command");
    if (op == 'Q')
      break;
    Vec result;
    if (op == 'R')
      model.reset();
    else if (op == 'S' || op == 'L') {
      if (!(in >> n))
        throw std::invalid_argument("missing TP checkpoint");
      model.snapshot(n, op == 'S');
    } else if (op == 'H' || op == 'I' || op == 'W') {
      int slot;
      std::string key;
      if (!(in >> slot >> n >> key) || n > model.capacity)
        throw std::invalid_argument("invalid TP prefix");
      result.push_back(model.disk(op, slot, n, key) ? 1.f : 0.f);
    } else if (op == 'D') {
      if (!(in >> n) || !model.draft || model.position + draft_len > model.capacity)
        throw std::invalid_argument("invalid TP draft request");
      auto out = model.draft->propose(*model.head, n, model.position);
      result.assign(out.begin(), out.end());
    } else if (op == 'P' || op == 'G' || op == 'V') {
      if (!(in >> pos >> n) || n < 1 || n > tp_batch)
        throw std::invalid_argument("invalid TP request");
      std::vector<int> tokens(n);
      if (!std::cin.read(reinterpret_cast<char*>(tokens.data()), n * 4))
        throw std::runtime_error("missing TP token IDs");
      result = model.run(op, pos, tokens);
    } else
      throw std::invalid_argument("unknown TP command");
    reply(model.position, result);
  }
} catch (const std::exception& e) {
  std::cerr << "Kimi TP worker: " << e.what() << "\n";
  return 1;
}
