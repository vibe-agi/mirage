#include "moe.hpp"
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>

using namespace mirage::k31;

#ifdef K31_CUDA
Vec check_gpu(const Moe&, const Vec&, const std::array<Route, top>&, const std::vector<Expert>&,
              const std::vector<Vec>&, const Vec&, int, const Output*);
#endif

int main(int argc, char** argv) try {
  int rank = -1;
  if (argc > 2 && std::string(argv[1]) == "--ep-rank") {
    if (std::string(argv[2]).size() != 1 || argv[2][0] < '0' || argv[2][0] > '3')
      throw std::invalid_argument("expected EP rank 0..3");
    rank = argv[2][0] - '0';
    argv += 2;
    argc -= 2;
  }
  if (argc < 3 || argc > 5) {
    std::fprintf(stderr, "Usage: probe [--ep-rank R] SHARD LAYER [DUMP.f32 [INPUT.f32]]\n");
    return 2;
  }
  int layer = 0;
  const char* end = argv[2] + std::strlen(argv[2]);
  auto parsed = std::from_chars(argv[2], end, layer);
  if (parsed.ec != std::errc{} || parsed.ptr != end || layer < 1 || layer > 92)
    throw std::invalid_argument("expected MoE layer 1..92");
  if (argc >= 4 && std::filesystem::exists(argv[3]) &&
      (std::filesystem::equivalent(argv[3], argv[1]) ||
       (argc == 5 && std::filesystem::equivalent(argv[3], argv[4]))))
    throw std::invalid_argument("the dump would overwrite an input");
#ifdef K31_RING
  if (rank < 0)
    throw std::invalid_argument("ring probe requires --ep-rank");
#endif
  Vec x = probe_input();
  if (argc == 5) {
    std::ifstream in(argv[4], std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(x.data()), hidden * sizeof(float)) || in.peek() != EOF)
      throw std::runtime_error("expected exactly 7168 input floats");
    for (float v : x)
      if (!std::isfinite(v))
        throw std::runtime_error("non-finite input");
  }
  Reader file(argv[1]);
  Moe layer_weights(file, layer);
  auto routes = route(layer_weights.gate, layer_weights.bias, x);
  std::printf("layer %d top16", layer);
  for (auto r : routes)
    std::printf(" %d", r.id);
  std::puts("");

  // Stage the selected experts only. The fixed input also exercises one
  // representative per available bit width without changing the router.
  std::vector<int> ids;
  std::vector<float> coefficients;
  for (auto r : routes) {
    if (rank >= 0 && r.id / (experts / 4) != rank)
      continue;
    ids.push_back(r.id);
    coefficients.push_back(r.weight);
  }
  if (argc < 5 && rank < 0) {
    for (int q : {3, 4, 5, 6, 8}) {
      for (int e = 0; e < experts; ++e) {
        if (layer_weights.bits[e] * 4 != q)
          continue;
        if (!file.has(layer_weights.name + "experts." + std::to_string(e) + ".w1.jt_packed"))
          continue;
        if (std::find(ids.begin(), ids.end(), e) == ids.end())
          ids.push_back(e);
        break;
      }
    }
  }
  std::vector<Expert> weights;
  std::vector<Vec> results;
  Vec h = layer_weights.compress(x), sum(latent, 0);
  for (size_t i = 0; i < ids.size(); ++i) {
    weights.push_back(layer_weights.load(file, ids[i]));
    results.push_back(weights.back()(h));
    if (i < coefficients.size())
      for (int j = 0; j < latent; ++j)
        sum[j] += results.back()[j] * coefficients[i];
  }
  std::optional<Output> tail;
  if (rank < 0)
    tail.emplace(file, layer_weights.name);
#ifdef K31_RING
  if (rank == 0)
    tail.emplace(file, layer_weights.name);
#endif
  Vec y = rank < 0 ? tail->combine(sum, x) : sum;
  double norm = 0;
  for (float v : y)
    norm += double(v) * v;
  if (!std::isfinite(norm))
    throw std::runtime_error("non-finite MoE result");
  std::printf("experts");
  for (int id : ids)
    std::printf(" %d", id);
  std::printf("\nCPU %zu outputs, L2=%.9g\n", y.size(), std::sqrt(norm));
#ifdef K31_CUDA
  y = check_gpu(layer_weights, x, routes, weights, results, y, rank, tail ? &*tail : nullptr);
#endif
  if (argc >= 4) {
    std::ofstream dump;
    dump.exceptions(std::ios::failbit | std::ios::badbit);
    dump.open(argv[3], std::ios::binary);
    auto save = [&](const Vec& v) {
      dump.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
    };
    save(y);
    if (rank < 0) {
      save(h);
      for (const Vec& v : results)
        save(v);
    }
    dump.close();
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
