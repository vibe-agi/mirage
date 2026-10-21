#include "../resident_metrics.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <vector>

namespace rm = mirage::experiments::deepseek_v41::serve;
using Json = nlohmann::json;
namespace fs = std::filesystem;

void check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template<class F> void rejects(F fn) {
  bool rejected = false;
  try { fn(); } catch (const std::exception&) { rejected = true; }
  check(rejected, "expected rejection");
}
struct Temp {
  fs::path path;
  Temp() {
    char name[] = "/tmp/mirage-resident-metrics-XXXXXX";
    const auto* result = ::mkdtemp(name);
    if (!result) throw std::runtime_error("mkdtemp failed");
    path = result;
  }
  ~Temp() { std::error_code error; fs::remove_all(path, error); }
};
std::vector<Json> lines(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  std::string contents((std::istreambuf_iterator<char>(stream)), {});
  check(!contents.empty() && contents.back() == '\n', "incomplete JSON line");
  std::vector<Json> result;
  std::istringstream input(contents);
  std::string line;
  while (std::getline(input, line)) result.push_back(Json::parse(line));
  return result;
}
struct Fixture {
  Temp temp;
  std::uint64_t now = 0, wall = 123, expert = 0;
  int clocks = 0, providers = 0, notices = 0;
  rm::ResidentMetricsConfig config() const {
    return {temp.path, 1000, 1024 * 1024, 0};
  }
  rm::ResidentMetricsSeams seams() {
    rm::ResidentMetricsSeams result;
    result.monotonic_ns = [&] { ++clocks; return now; };
    result.wall_ns = [&] { ++clocks; return wall; };
    result.notice = [&](std::string_view) { ++notices; };
    return result;
  }
  Json snapshot() {
    ++providers;
    return {{"expert_store", {{"decode", {{"lookups", expert}}}}},
            {"engram", {{"available", false}, {"reason", "rank_not_owner"}, {"counters", nullptr}}}};
  }
  fs::path file() const { return temp.path / "rank-0.metrics.jsonl"; }
};

// Rejecting enabled invalid configurations must happen before any observations/files.
void configuration() {
  std::map<std::string, std::string> env;
  auto get = [&](const char* name) -> const char* {
    const auto it = env.find(name); return it == env.end() ? nullptr : it->second.c_str();
  };
  check(!rm::ResidentMetricsConfig::from_environment(false, 0, 2, get).enabled(), "default enabled");
  env["MIRAGE_V41_RESIDENT_METRICS_DIR"] = "/tmp";
  auto c = rm::ResidentMetricsConfig::from_environment(true, 1, 2, get);
  check(c.enabled() && c.rank == 1 && c.interval_ms == 1000 && c.max_bytes == 16777216,
        "enabled defaults differ");
  rejects([&] { static_cast<void>(rm::ResidentMetricsConfig::from_environment(false, 0, 2, get)); });
  for (const char* value : {"", "999", "60001", "-1", "1000x", "184467440737095516160"}) {
    env["MIRAGE_V41_RESIDENT_METRICS_INTERVAL_MS"] = value;
    rejects([&] { static_cast<void>(rm::ResidentMetricsConfig::from_environment(true, 0, 2, get)); });
  }
  env["MIRAGE_V41_RESIDENT_METRICS_INTERVAL_MS"] = "60000";
  for (const char* value : {"0", "257", "-1", "2x"}) {
    env["MIRAGE_V41_RESIDENT_METRICS_MAX_MB"] = value;
    rejects([&] { static_cast<void>(rm::ResidentMetricsConfig::from_environment(true, 0, 2, get)); });
  }
  env["MIRAGE_V41_RESIDENT_METRICS_MAX_MB"] = "256";
  c = rm::ResidentMetricsConfig::from_environment(true, 0, 2, get);
  check(c.interval_ms == 60000 && c.max_bytes == 268435456, "upper bounds differ");
  env["MIRAGE_V41_RESIDENT_METRICS_DIR"] = "/tmp";
  c = rm::ResidentMetricsConfig::from_environment(true, 3, 4, get);
  check(c.rank == 3 && c.world == 4, "TP4 follower configuration differs");
  rejects([&] { static_cast<void>(rm::ResidentMetricsConfig::from_environment(true, 4, 4, get)); });
  rejects([&] { static_cast<void>(rm::ResidentMetricsConfig::from_environment(true, 2, 2, get)); });
  rejects([&] { static_cast<void>(rm::ResidentMetricsConfig::from_environment(true, 0, 3, get)); });
  env["MIRAGE_V41_RESIDENT_METRICS_DIR"] = "";
  rejects([&] { static_cast<void>(rm::ResidentMetricsConfig::from_environment(true, 0, 2, get)); });
}
// A disabled sampler must never touch its clock/provider/writer or the model's return/error.
void disabled() {
  Fixture f;
  rm::ResidentMetricsConfig c;
  auto seams = f.seams();
  seams.write = [&](int, const void*, std::size_t) -> ssize_t { throw std::runtime_error("write"); };
  rm::ResidentMetrics metrics(c, [&] { return f.snapshot(); }, seams);
  int work = 0;
  check(metrics.one_row_forward([&] { ++work; return 17; }) == 17, "return changed");
  metrics.prefill(7, [&] { ++work; });
  int original = 9;
  int& result = metrics.one_row_forward([&]() -> int& { return original; });
  check(&result == &original, "reference return changed");
  try { metrics.one_row_forward([]() -> int { throw 42; }); check(false, "disabled swallowed error"); }
  catch (int error) { check(error == 42, "exception changed"); }
  metrics.close(); metrics.close();
  check(work == 2 && f.clocks == 0 && f.providers == 0 && f.notices == 0,
        "disabled observations");
  check(fs::is_empty(f.temp.path), "disabled created file");
}
// Interleaved calls accrue into rank totals; idle time alone never samples.
void cumulative_intervals() {
  Fixture f;
  rm::ResidentMetrics metrics(f.config(), [&] { return f.snapshot(); }, f.seams());
  check(lines(f.file()).size() == 1, "missing initial sample");
  f.now = 100;
  check(metrics.one_row_forward([&] { f.now += 20; ++f.expert; return 5; }) == 5, "model return");
  metrics.prefill(7, [&] { f.now += 30; f.expert += 7; });
  f.wall = 1; // wall time may regress; eligibility depends only on monotonic time.
  f.now = 999999999;
  metrics.prefill(4, [&] { ++f.now; f.expert += 4; });
  auto rows = lines(f.file());
  check(rows.size() == 2 && rows.back()["kind"] == "interval", "minimum interval boundary");
  check(rows.back()["scope"] == "rank_cumulative" && !rows.back().contains("request_id"), "wrong scope");
  check(rows.back()["host_work"] == Json({{"one_row_forward_calls", 1}, {"one_row_forward_ns", 20},
        {"prefill_runs", 2}, {"prefill_input_tokens", 11}, {"prefill_ns", 31}}), "cumulative work differs");
  check(rows.back()["expert_store"]["decode"]["lookups"] == 12, "provider totals differ");
  check(rows.back()["engram"]["available"] == false && rows.back()["engram"]["counters"].is_null(),
        "rank absent Engram fabricated");
  check(rows.back()["wall_ns"] == 1 && rows.back()["monotonic_ns"] == 1000000000, "clock scope");
  const auto provider_calls = f.providers;
  f.now = 5000000000;
  check(f.providers == provider_calls && lines(f.file()).size() == 2, "idle sampled");
  metrics.close(); metrics.close();
  rows = lines(f.file());
  check(rows.size() == 3 && rows.back()["kind"] == "close" && rows.back()["clean_close"] == true &&
        rows.back()["collection_state"] == "closed", "close missing or duplicated");
  for (std::size_t i = 0; i < rows.size(); ++i) {
    check(rows[i]["sequence"] == i && rows[i]["schema"] == "mirage-v41-resident-metrics-v1" &&
          rows[i]["pid"] == ::getpid() && rows[i]["rank"] == 0, "identity differs");
  }
  const auto clocks = f.clocks;
  metrics.one_row_forward([] {});
  check(f.clocks == clocks && f.providers == provider_calls + 1, "work after close observed");
}
// Exclusive file ownership survives path replacement, refuses links/existing objects, sets private mode.
void files() {
  Fixture f;
  auto c = f.config();
  auto invalid = c; invalid.directory /= "missing";
  rejects([&] { rm::ResidentMetrics m(invalid, [&] { return f.snapshot(); }, f.seams()); });
  invalid = c; invalid.interval_ms = 0;
  rejects([&] { rm::ResidentMetrics m(invalid, [&] { return f.snapshot(); }, f.seams()); });
  invalid = c; invalid.max_bytes = 0;
  rejects([&] { rm::ResidentMetrics m(invalid, [&] { return f.snapshot(); }, f.seams()); });
  invalid = c; invalid.rank = 2;
  rejects([&] { rm::ResidentMetrics m(invalid, [&] { return f.snapshot(); }, f.seams()); });
  invalid = c; invalid.world = 4; invalid.rank = 4;
  rejects([&] { rm::ResidentMetrics m(invalid, [&] { return f.snapshot(); }, f.seams()); });
  invalid = c; invalid.world = 3; invalid.rank = 0;
  rejects([&] { rm::ResidentMetrics m(invalid, [&] { return f.snapshot(); }, f.seams()); });
  {
    std::ofstream existing(f.file()); existing << "owned\n";
  }
  rejects([&] { rm::ResidentMetrics m(c, [&] { return f.snapshot(); }, f.seams()); });
  { std::ifstream existing(f.file()); std::string text; std::getline(existing, text);
    check(text == "owned", "existing file changed"); }
  fs::remove(f.file());
  fs::create_symlink(f.temp.path / "target", f.file());
  rejects([&] { rm::ResidentMetrics m(c, [&] { return f.snapshot(); }, f.seams()); });
  check(!fs::exists(f.temp.path / "target"), "symlink followed");
  fs::remove(f.file()); fs::create_directory(f.file());
  rejects([&] { rm::ResidentMetrics m(c, [&] { return f.snapshot(); }, f.seams()); });
  fs::remove(f.file());
  check(f.clocks == 0 && f.providers == 0, "invalid startup sampled");
  rm::ResidentMetrics m(c, [&] { return f.snapshot(); }, f.seams());
  struct stat st{};
  check(::stat(f.file().c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600,
        "file not private regular file");
  const auto renamed = f.temp.path / "renamed";
  fs::rename(f.file(), renamed);
  { std::ofstream replacement(f.file()); replacement << "replacement\n"; }
  m.close();
  check(lines(renamed).size() == 2, "descriptor lost ownership");
  std::ifstream replacement(f.file()); std::string text; std::getline(replacement, text);
  check(text == "replacement", "replacement overwritten");
}
// A cap must reserve an incomplete terminal record and keep every written line complete.
void capped() {
  Fixture f;
  rm::ResidentMetrics m(f.config(), [&] { auto j = f.snapshot(); j["expert_store"]["padding"] = std::string(300000, 'x'); return j; }, f.seams());
  for (int i = 0; i < 6; ++i) {
    f.now += 1000000000;
    m.one_row_forward([] {});
  }
  m.close();
  const auto rows = lines(f.file());
  check(m.status() == rm::ResidentMetricsStatus::capped && f.notices == 1, "cap not reported once");
  check(fs::file_size(f.file()) <= 1048576 && rows.size() == 4, "cap exceeded or whole samples lost");
  check(rows.back()["collection_state"] == "capped" && rows.back()["clean_close"] == false &&
        rows.back()["snapshot_available"] == false && rows.back()["expert_store"].is_null(), "cap missing incomplete marker");
}
// Provider failure cannot fabricate counters, conceal model exceptions, or keep observing.
void provider_failure() {
  Fixture f;
  bool broken = false;
  rm::ResidentMetrics m(f.config(), [&] { if (broken) throw std::runtime_error("provider failure"); return f.snapshot(); }, f.seams());
  f.now = 1000000000; broken = true;
  check(m.one_row_forward([] { return 81; }) == 81, "logging changed model return");
  check(m.status() == rm::ResidentMetricsStatus::failed && f.notices == 1, "provider failure not disabled");
  const auto clocks = f.clocks;
  try { m.one_row_forward([]() -> int { throw 73; }); check(false, "failed logger swallowed error"); }
  catch (int error) { check(error == 73, "failed logger concealed model error"); }
  m.close();
  auto rows = lines(f.file());
  check(rows.size() == 2 && rows.back()["collection_state"] == "failed" &&
        rows.back()["snapshot_available"] == false && rows.back()["expert_store"].is_null() &&
        rows.back()["host_work"]["one_row_forward_calls"] == 1, "provider failure record differs");
  check(f.clocks == clocks && f.notices == 1, "failed logger kept observing");
}
// Partial low-level writes followed by failure are rolled back to complete lines.
void write_failure() {
  Fixture f;
  bool broken = false, partial = false;
  auto seams = f.seams();
  seams.write = [&](int fd, const void* data, std::size_t size) -> ssize_t {
    if (!broken) return ::write(fd, data, size);
    if (!partial) { partial = true; return ::write(fd, data, 10); }
    errno = EIO; return -1;
  };
  rm::ResidentMetrics m(f.config(), [&] { return f.snapshot(); }, seams);
  broken = true; f.now = 1000000000;
  check(m.one_row_forward([] { return 3; }) == 3, "write failure model return changed");
  m.prefill(3, [] {}); m.close();
  check(m.status() == rm::ResidentMetricsStatus::failed && f.notices == 1, "write failure not disabled once");
  check(lines(f.file()).size() == 1, "partial failed line survived");
  check(lines(f.file()).back()["clean_close"] == false, "failed file claims clean close");
}
// Only successfully completed model calls count, and cleanup cannot sample expired resources.
void errors_and_lifetime() {
  Fixture f;
  {
    auto seams = f.seams();
    seams.wall_ns = [&] { f.now += 7; return f.wall; };
    rm::ResidentMetrics m(f.config(), [&] { f.now += 25; return f.snapshot(); }, seams);
    try { m.one_row_forward([]() -> int { throw std::runtime_error("original model error"); });
      check(false, "model exception swallowed");
    } catch (const std::runtime_error& e) { check(std::string(e.what()) == "original model error", "model error altered"); }
    try { m.prefill(9, [] { throw 54; }); check(false, "prefill exception swallowed"); }
    catch (int error) { check(error == 54, "prefill error altered"); }
    m.close();
  }
  auto rows = lines(f.file());
  check(rows.size() == 2 && rows.back()["host_work"]["one_row_forward_calls"] == 0 &&
        rows.back()["host_work"]["prefill_runs"] == 0 && rows.back()["snapshot_elapsed_ns"] == 25,
        "failed work counted or snapshot timing wrong");
  fs::remove(f.file());
  auto provider_alive = std::make_shared<int>(1);
  auto m = std::make_unique<rm::ResidentMetrics>(f.config(), [&, weak = std::weak_ptr<int>(provider_alive)] {
    check(!weak.expired(), "provider accessed after teardown"); return f.snapshot();
  }, f.seams());
  const auto calls = f.providers;
  provider_alive.reset(); m.reset();
  check(f.providers == calls && lines(f.file()).size() == 1, "destructor invented clean close");
}
// Regressing and near-limit monotonic timestamps must not underflow or overflow eligibility.
void clock_edges() {
  Fixture f; f.now = 2000000000;
  rm::ResidentMetrics m(f.config(), [&] { return f.snapshot(); }, f.seams());
  f.now = 1; m.one_row_forward([&] { f.now = 0; });
  check(lines(f.file()).size() == 1, "clock regression sampled");
  f.now = std::numeric_limits<std::uint64_t>::max() - 5;
  m.one_row_forward([&] { ++f.now; });
  auto rows = lines(f.file());
  check(rows.size() == 2 && rows.back()["host_work"]["one_row_forward_ns"] == 1, "elapsed clock underflow");
  f.now += 1; m.one_row_forward([] {});
  check(lines(f.file()).size() == 2, "near-limit interval overflow");
  m.close();
}
// Both rank files can coexist and a clean close retains the actual snapshot.
void two_ranks() {
  Fixture f;
  auto rank1 = f.config(); rank1.rank = 1;
  rm::ResidentMetrics a(f.config(), [&] {
    return Json{{"expert_store", {{"prefill", {{"lookups", 19}}}}},
                {"engram", {{"available", true}, {"counters", {{"read_bytes", 8192}, {"fill_wait_ns", 27}}}}}};
  }, f.seams());
  rm::ResidentMetrics b(rank1, [&] { return f.snapshot(); }, f.seams());
  a.close(); b.close();
  const auto r0 = lines(f.file());
  const auto r1 = lines(f.temp.path / "rank-1.metrics.jsonl");
  check(r0.size() == 2 && r1.size() == 2 && r1.back()["rank"] == 1 &&
        r0.back()["expert_store"]["prefill"]["lookups"] == 19 &&
        r0.back()["engram"]["counters"]["read_bytes"] == 8192 &&
        r1.back()["engram"]["available"] == false && r1.back()["engram"]["counters"].is_null(),
        "rank file or snapshot lost");
}
// A TP4 group: every rank 0..3 owns its own file; followers report no Engram rows.
void four_ranks() {
  Fixture f;
  std::vector<std::unique_ptr<rm::ResidentMetrics>> metrics;
  for (std::uint32_t rank = 0; rank < 4; ++rank) {
    auto config = f.config(); config.rank = rank; config.world = 4;
    metrics.push_back(std::make_unique<rm::ResidentMetrics>(config, [&] { return f.snapshot(); }, f.seams()));
  }
  for (auto& m : metrics) m->close();
  for (std::uint32_t rank = 0; rank < 4; ++rank) {
    const auto rows = lines(f.temp.path / ("rank-" + std::to_string(rank) + ".metrics.jsonl"));
    check(rows.size() == 2 && rows.back()["rank"] == rank && rows.back()["clean_close"] == true,
          "TP4 rank metrics file differs");
  }
}
// Clock/notice exceptions are diagnostic failures; the model still executes exactly once.
void clock_failure() {
  Fixture f;
  bool broken = false;
  auto seams = f.seams();
  seams.monotonic_ns = [&]() -> std::uint64_t {
    if (broken) throw std::runtime_error("clock failed");
    return f.now;
  };
  seams.notice = [&](std::string_view) { ++f.notices; throw 99; };
  rm::ResidentMetrics m(f.config(), [&] { return f.snapshot(); }, seams);
  broken = true;
  int calls = 0;
  const auto result = m.one_row_forward([&] { ++calls; return std::make_unique<int>(23); });
  check(result && *result == 23, "movable model return changed");
  m.close();
  const auto rows = lines(f.file());
  check(calls == 1 && f.providers == 1 && f.notices == 1 &&
        m.status() == rm::ResidentMetricsStatus::failed && rows.size() == 2 &&
        rows.back()["collection_state"] == "failed", "clock/notice failure changed execution");
}
// The descriptor closes even without explicit clean-close; a failing initial provider stays incomplete.
void initial_failure_and_descriptor() {
  Fixture f;
  int descriptor = -1;
  auto seams = f.seams();
  seams.write = [&](int fd, const void* bytes, std::size_t size) {
    descriptor = fd; return ::write(fd, bytes, size);
  };
  {
    rm::ResidentMetrics m(f.config(), []() -> Json { throw 13; }, seams);
    check(m.status() == rm::ResidentMetricsStatus::failed && f.notices == 1, "initial failure not disabled");
    check(m.one_row_forward([] { return 47; }) == 47, "initial failure changed return");
    m.close();
  }
  check(descriptor >= 0 && ::fcntl(descriptor, F_GETFD) == -1 && errno == EBADF,
        "descriptor leaked");
  const auto rows = lines(f.file());
  check(rows.size() == 1 && rows.back()["snapshot_available"] == false &&
        rows.back()["clean_close"] == false, "initial failure fabricated clean snapshot");
}
void joint_metrics() {
  Fixture f;
  rm::ResidentMetrics metrics(f.config(),[&]{auto result=f.snapshot();result["joint_decode"]={{"router_rows",120}};return result;},f.seams());
  const auto value=metrics.joint_decode(3,[&]{f.now+=100;return 19;});
  check(value==19,"joint metrics changed return");
  rejects([&]{metrics.joint_decode(4,[]{throw std::runtime_error("last row sampling failed");});});
  metrics.close();const auto records=lines(f.file());const auto& last=records.back();
  check(last["host_work"]["joint_calls"]==1&&last["host_work"]["joint_rows"]==3&&last["host_work"]["joint_ns"]==100,
        "joint metrics counted failed or scalar rows");
  check(last["host_work"]["one_row_forward_calls"]==0&&last["joint_decode"]["router_rows"]==120,"joint real boundary metrics missing");
}
int main() {
  int failures = 0;
  for (const auto& [name, test] : std::vector<std::pair<const char*, void(*)()>>{
      {"joint_metrics",joint_metrics}, {"configuration", configuration}, {"disabled", disabled}, {"cumulative_intervals", cumulative_intervals},
      {"files", files}, {"capped", capped}, {"provider_failure", provider_failure},
      {"write_failure", write_failure}, {"errors_and_lifetime", errors_and_lifetime}, {"clock_edges", clock_edges},
      {"two_ranks", two_ranks}, {"four_ranks", four_ranks}, {"clock_failure", clock_failure},
      {"initial_failure_and_descriptor", initial_failure_and_descriptor}}) {
    try { test(); std::cout << "PASS " << name << '\n'; }
    catch (const std::exception& error) { ++failures; std::cerr << "FAIL " << name << ": " << error.what() << '\n'; }
  }
  return failures ? 1 : 0;
}
