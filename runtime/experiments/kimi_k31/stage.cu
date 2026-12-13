// Persistent CUDA pipeline stage. The parent sends one command at a time
// on private pipes. No rank receives checkpoint code or executable payloads.
#include "block.cuh"
#include <iostream>
#include <memory>

using namespace mirage::k31;

namespace {
struct Stage {
  Arena arena;
  Work work;
  int begin, end, cap, pos = 0;
  std::vector<Block> stack;
  std::optional<Head> head;
  std::vector<std::pair<int, uint8_t*>> snaps;
  size_t kda_count = 0;
  Stage(const std::string& dir, int first, int last, int capacity, int snapshots, bool with_head)
      : work(arena, capacity), begin(first), end(last), cap(capacity) {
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
    }
    for (int i = 0; i < snapshots; ++i)
      snaps.emplace_back(-1, kda_count ? arena.alloc<uint8_t>(kda_count * Kda::bytes) : nullptr);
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
  }
  void snapshot(int id, bool save) {
    auto& [stamp, ptr] = snaps.at(id);
    if (!save && (stamp < 0 || stamp > pos))
      throw std::runtime_error("bad snapshot");
    size_t off = 0;
    for (auto& l : stack)
      if (l.kda) {
        void* rec = l.kda->state;
        void* dst = ptr + off;
        checked(cudaMemcpyAsync(save ? dst : rec, save ? rec : dst, Kda::bytes, cudaMemcpyDeviceToDevice));
        off += Kda::bytes;
      }
    if (save)
      stamp = pos;
    else {
      pos = stamp;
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
    checked(cudaMemcpy(dest, work.frame, hidden * sizeof(float), cudaMemcpyDeviceToHost));
  }
  void step(const float* input, float* out, bool logits) {
    if (pos >= cap)
      throw std::out_of_range("context exhausted");
    checked(cudaMemcpy(work.frame, input, frame_size(begin) * sizeof(float), cudaMemcpyHostToDevice));
    for (auto& b : stack)
      b.step(work, pos);
    checked(cudaGetLastError());
    if (logits) {
      if (!head || end != layers)
        throw std::invalid_argument("head requested before final layer");
      head->step(work);
      checked(cudaMemcpy(out, head->logits, vocab * sizeof(float), cudaMemcpyDeviceToHost));
    } else if (out) {
      checked(cudaMemcpy(out, work.frame, frame_size(end) * sizeof(float), cudaMemcpyDeviceToHost));
    }
    ++pos;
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
  if (argc != 7)
    throw std::runtime_error("usage: k31_stage DIR BEGIN END CAPACITY SNAPSHOTS HEAD");
  std::ios::sync_with_stdio(false);
  Stage stage(argv[1], std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
              std::stoi(argv[6]) != 0);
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
    if (op == 'R')
      stage.reset();
    else if (op == 'S' || op == 'L') {
      if (!(in >> n))
        throw std::runtime_error("missing checkpoint index");
      stage.snapshot(n, op == 'S');
    } else if (op == 'E') {
      if (!(in >> n) || n < 1 || n > 256)
        throw std::invalid_argument("bad embedding count");
      std::vector<int32_t> ids(n);
      read_buffer(ids);
      Vec v(n * hidden);
      for (int i = 0; i < n; ++i)
        stage.embed(ids[i], v.data() + i * hidden);
      reply(stage.pos, v);
      continue;
    } else if (op == 'F' || op == 'G' || op == 'P') {
      if (!(in >> p >> n) || p != stage.pos || n < 1 || n > 256 || p + n > stage.cap)
        throw std::runtime_error("invalid forward position or length");
      Vec x(n * frame_size(stage.begin));
      read_buffer(x);
      Vec y(op == 'F' ? n * frame_size(stage.end) : op == 'G' ? vocab : 0);
      for (int i = 0; i < n; ++i) {
        bool last = op == 'G' && i == n - 1;
        float* dest = op == 'F' ? y.data() + i * frame_size(stage.end) : (last ? y.data() : nullptr);
        stage.step(x.data() + i * frame_size(stage.begin), dest, last);
      }
      if (op == 'P')
        checked(cudaDeviceSynchronize());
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
