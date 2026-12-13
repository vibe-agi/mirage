#include "attention.cuh"
#include <optional>

using namespace mirage::k31;

int main(int argc, char** argv) try {
  if (argc < 4 || argc > 5)
    throw std::runtime_error("usage: k31_attention raw layer output.f32 [count]");
  int l = std::stoi(argv[2]), steps = argc == 5 ? std::stoi(argv[4]) : 6;
  if (l < 0 || l >= 93 || steps < 1 || steps > max_context)
    throw std::invalid_argument("invalid attention test dimensions");
  Arena ar;
  Shard file(ar, shard_path(argv[1], l), layer_prefix(l), true);
  Scratch w(ar);
  SparseScratch sp(ar, steps);
  std::optional<Kda> kda;
  std::optional<Dsa> dsa;
  if (file.has("self_attn.A_log"))
    kda.emplace(file);
  else
    dsa.emplace(file, steps);
  std::ofstream output(argv[3], std::ios::binary);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  Vec x(hidden);
  const int rounds = steps < 20 ? 2 : 1;
  Vec first;
  for (int pass = 0; pass < rounds; ++pass) {
    if (kda)
      kda->clear();
    for (int pos = 0; pos < steps; ++pos) {
      for (int i = 0; i < hidden; ++i)
        x[i] = float(((i * 73 + pos * 31 + 19) & 255) - 128) / 128.f;
      checked(cudaMemcpy(w.input, x.data(), hidden * sizeof(float), cudaMemcpyHostToDevice));
      if (kda)
        kda->step(w, w.input, w.out);
      else
        dsa->step(w, sp, w.input, w.out, pos);
      checked(cudaGetLastError());
      auto v = read_back(w.out, hidden);
      if (!pass) {
        if (rounds > 1)
          first.insert(first.end(), v.begin(), v.end());
        output.write(reinterpret_cast<const char*>(v.data()), hidden * sizeof(float));
      } else if (!std::equal(v.begin(), v.end(), first.begin() + pos * hidden))
        throw std::runtime_error("replay mismatch");
      if (pos == 0 || pos == steps - 1) {
        double norm = std::inner_product(v.begin(), v.end(), v.begin(), 0.);
        if (!std::isfinite(norm) || norm == 0)
          throw std::runtime_error("invalid attention output");
        std::printf("%s layer %d pass %d pos %d L2 %.8f\n", kda ? "KDA" : "DSA", l, pass, pos,
                    std::sqrt(norm));
      }
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
