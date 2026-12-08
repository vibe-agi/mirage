// Host M7 reference for the GLM sampling gates (docs/plans/glm-sampling-design.md §9, G0 and G3):
//
//   m7_ref ROW.f32 RESULT.json [--p-min 0.001] [--sigma-max 5]
//       ROW.f32: the gathered FP32 logits row the engine drew from (glm_engine --sample-sweep N --dump-row ROW.f32);
//       RESULT.json: the run's result (its "sweep" object: position, and per sampled setting the parameters, seed0 and
//       the N drawn tokens, draw j with seed seed0 + j). Gate 0: every draw equals the definition's token for its
//       (seed, position). Gate 4: the drawn-token histogram fits the exact distribution q_i / N (chi-square with bins
//       of expected count < 5 pooled: p > p-min; every token's |count - n p| < sigma-max standard deviations; no draw
//       outside the nucleus). Prints one line per setting and a final JSON line; exit 0 iff every setting passes.
//   m7_ref ROW.f32 T TOP_P TOP_K SEED POSITION
//       one draw with the literal definition: the token and its trace fields.
//
// Build: g++ -O2 -std=c++20 -ffp-contract=off -Ibackend/include -Isampler/include -Isampler/src -I$JSON (build.sh).
#include "m7_reference.hpp"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
namespace m7 = glm53_m7;

std::vector<float> read_row(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const auto bytes = static_cast<std::size_t>(in.tellg());
  if (bytes == 0 || bytes % 4 != 0) throw std::runtime_error(path + ": not an FP32 row");
  std::vector<float> row(bytes / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(bytes));
  return row;
}

int one_draw(const std::vector<float>& row, char** argv) {
  m7::v4::SamplerParams p{};
  p.mode = 1;
  p.temperature = std::strtof(argv[2], nullptr);
  p.top_p = std::strtof(argv[3], nullptr);
  p.top_k = static_cast<std::uint32_t>(std::strtoul(argv[4], nullptr, 10));
  p.seed = std::strtoull(argv[5], nullptr, 10);
  p.position = std::strtoull(argv[6], nullptr, 10);
  const m7::Reference r = m7::reference(row, p);
  std::printf("{\"token\": %lld, \"greedy\": %lld, \"sampled\": %s, \"degenerate\": %s, \"positive\": %u, "
              "\"total_mass\": %llu, \"kept_mass\": %llu, \"threshold\": %llu, \"nucleus_mass\": %llu, "
              "\"draw\": %llu, \"nucleus_count\": %u, \"boundary_id\": %u, \"boundary_key\": %u}\n",
              static_cast<long long>(r.token), static_cast<long long>(r.greedy), r.sampled ? "true" : "false",
              r.degenerate ? "true" : "false", r.positive, static_cast<unsigned long long>(r.total_mass),
              static_cast<unsigned long long>(r.kept_mass), static_cast<unsigned long long>(r.threshold),
              static_cast<unsigned long long>(r.nucleus_mass), static_cast<unsigned long long>(r.draw),
              r.nucleus_count, r.boundary_id, r.boundary_key);
  return 0;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc == 7) return one_draw(read_row(argv[1]), argv);
  if (argc < 3) {
    std::fprintf(stderr, "usage: m7_ref ROW.f32 RESULT.json [--p-min P] [--sigma-max S]\n"
                         "       m7_ref ROW.f32 T TOP_P TOP_K SEED POSITION\n");
    return 2;
  }
  double p_min = 0.001, sigma_max = 5.0;
  for (int i = 3; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--p-min") == 0) p_min = std::atof(argv[i + 1]);
    else if (std::strcmp(argv[i], "--sigma-max") == 0) sigma_max = std::atof(argv[i + 1]);
  }
  const std::vector<float> row = read_row(argv[1]);
  json doc = json::parse(std::ifstream(argv[2]));
  const json& sw = doc.contains("sweep") ? doc.at("sweep") : doc;
  const auto position = sw.at("position").get<std::uint64_t>();
  if (sw.contains("vocab") && sw.at("vocab").get<std::size_t>() != row.size())
    throw std::runtime_error("the row file's length differs from the sweep's vocab");
  bool all_ok = true;
  long long checked = 0, mismatches_total = 0;
  json summary = json::array();
  for (const json& s : sw.at("settings")) {
    const json& sp = s.at("sampling");
    m7::v4::SamplerParams p{};
    p.mode = 1;
    p.temperature = sp.at("temperature").get<float>();
    p.top_p = sp.at("top_p").get<float>();
    p.top_k = sp.at("top_k").get<std::uint32_t>();
    const auto seed0 = s.at("seed0").get<std::uint64_t>();
    const auto tokens = s.at("tokens").get<std::vector<long long>>();
    const m7::Nucleus nu = m7::nucleus(row, p);
    // exactness: every draw; the literal (full-sort) definition on a sample of them as well
    long long mismatch = 0, literal_mismatch = 0, outside = 0, non_greedy = 0;
    std::map<long long, std::size_t> slot;
    for (std::size_t j = 0; j < nu.ids.size(); ++j) slot[nu.ids[j]] = j;
    std::vector<long long> counts(nu.ids.size(), 0);
    std::set<long long> distinct;
    for (std::size_t j = 0; j < tokens.size(); ++j) {
      const std::uint64_t seed = seed0 + j;
      const long long want = nu.draw(seed, position);
      if (tokens[j] != want) ++mismatch;
      if (j < 64) {
        m7::v4::SamplerParams q = p;
        q.seed = seed;
        q.position = position;
        if (m7::reference(row, q).token != tokens[j]) ++literal_mismatch;
      }
      const auto it = slot.find(tokens[j]);
      if (it == slot.end()) ++outside;
      else ++counts[it->second];
      if (tokens[j] != nu.greedy) ++non_greedy;
      distinct.insert(tokens[j]);
    }
    std::vector<double> prob(nu.ids.size());
    for (std::size_t j = 0; j < nu.ids.size(); ++j) prob[j] = nu.probability(j);
    const m7::ChiSquare cs = nu.sampled ? m7::chi_square(prob, counts, outside) : m7::ChiSquare{};
    const bool ok = nu.sampled && mismatch == 0 && literal_mismatch == 0 && outside == 0 && cs.p_value > p_min &&
                    cs.worst_sigma < sigma_max;
    all_ok = all_ok && ok;
    checked += static_cast<long long>(tokens.size());
    mismatches_total += mismatch;
    std::printf("T=%g top_p=%g top_k=%u: %zu draws at position %llu: exact mismatches %lld (literal %lld of %zu), "
                "nucleus %u of %u positive, %zu distinct drawn, %.1f%% not the greedy token; chi2 %.1f dof %d p %.4g, "
                "worst %.2f sigma, %lld outside -> %s\n",
                p.temperature, p.top_p, p.top_k, tokens.size(), static_cast<unsigned long long>(position), mismatch,
                literal_mismatch, std::min<std::size_t>(64, tokens.size()), nu.count, nu.positive, distinct.size(),
                tokens.empty() ? 0.0 : 100.0 * static_cast<double>(non_greedy) / static_cast<double>(tokens.size()),
                cs.chi2, cs.dof, cs.p_value, cs.worst_sigma, outside, ok ? "PASS" : "FAIL");
    summary.push_back({{"temperature", p.temperature}, {"top_p", p.top_p}, {"top_k", p.top_k},
                       {"draws", tokens.size()}, {"mismatches", mismatch}, {"literal_mismatches", literal_mismatch},
                       {"nucleus", nu.count}, {"distinct", distinct.size()}, {"non_greedy", non_greedy},
                       {"chi2", cs.chi2}, {"dof", cs.dof}, {"p_value", cs.p_value}, {"worst_sigma", cs.worst_sigma},
                       {"outside", outside}, {"pass", ok}});
  }
  std::printf("%s\n", json({{"m7_ref", all_ok ? "PASS" : "FAIL"}, {"draws_checked", checked},
                            {"mismatches", mismatches_total}, {"position", position}, {"settings", summary}})
                          .dump()
                          .c_str());
  return all_ok ? 0 : 1;
} catch (const std::exception& ex) {
  std::fprintf(stderr, "m7_ref: %s\n", ex.what());
  return 2;
}
