#include "oracle_trace.hpp"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace d = mirage::experiments::glm_moe_dsa::dual_node;
namespace {
using Json = nlohmann::json;
void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
template <class Function> void rejected(Function function) {
  try { function(); }
  catch (const std::exception&) { return; }
  throw std::runtime_error("Invalid Oracle input was accepted");
}
struct Fixture {
  std::filesystem::path root;
  Fixture() {
    auto pattern = (std::filesystem::temp_directory_path() / "mirage-oracle-host.XXXXXX").string();
    require(::mkdtemp(pattern.data()) != nullptr, "Cannot create Oracle test directory");
    root = std::filesystem::canonical(pattern);  // macOS /tmp is a symlink.
  }
  ~Fixture() {
    for (const auto* name : {"trace", "fifo", "link", "parent-link"})
      ::unlink((root / name).c_str());
    ::rmdir(root.c_str());
  }
  std::filesystem::path write(const std::string& text) const {
    const auto path = root / "trace";
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    file.close();
    require(static_cast<bool>(file), "Cannot write Oracle test fixture");
    return path;
  }
};
Json document() {
  return Json{{"schema_version", 1}, {"owner_index", 0}, {"owner_count", 2},
      {"steps", {{{"layer", 3}, {"routes", {{{"ordinal", 1}, {"expert_id", 2}},
                                              {{"ordinal", 5}, {"expert_id", 4}}}},
                   {"request_end", false}},
                  {{"layer", 4}, {"routes", {{{"ordinal", 0}, {"expert_id", 6}}}},
                   {"request_end", true}},
                  {{"layer", 3}, {"routes", {{{"ordinal", 2}, {"expert_id", 254}}}},
                   {"request_end", false}}}}};
}
void schema_and_cursor() {
  Fixture fixture;
  const auto valid = document();
  const auto path = fixture.write(valid.dump());
  d::OracleTrace trace(path, 0, 2);
  const std::array routes{d::Route{1, 2}, d::Route{5, 4}};
  require(trace.size() == 3 && trace.expect(0, 3, routes).count == 2, "Valid trace differs");
  require(trace.next(0) == &trace.expect(1, 4, std::array{d::Route{0, 6}}), "Next step differs");
  require(trace.next(1) == nullptr && trace.next(2) == nullptr, "Request boundary or tail crossed");
  (void)trace.expect(2, 3, std::array{d::Route{2, 254}});
  require(&trace.expect(0, 3, routes) == &trace.expect(0, 3, routes), "expect advanced cursor");
  rejected([&] { (void)trace.expect(0, 4, routes); });
  rejected([&] { (void)trace.expect(0, 3, std::array{d::Route{5, 4}, d::Route{1, 2}}); });
  rejected([&] { (void)trace.expect(0, 3, std::array{d::Route{0, 2}, d::Route{5, 4}}); });
  rejected([&] { (void)trace.expect(0, 3, std::array{d::Route{1, 6}, d::Route{5, 4}}); });
  rejected([&] { (void)trace.expect(0, 3, {}); });
  rejected([&] { (void)trace.expect(3, 3, routes); });
  rejected([&] { (void)trace.next(std::numeric_limits<std::size_t>::max()); });

  const auto bad = [&](Json value) {
    fixture.write(value.dump());
    rejected([&] { d::OracleTrace invalid(path, 0, 2); });
  };
  auto value = valid; value["extra"] = 0; bad(value);
  value = valid; value.erase("schema_version"); bad(value);
  for (const auto& number : {Json(-1), Json(1.0), Json(true), Json("1"),
                             Json(std::numeric_limits<std::uint64_t>::max())}) {
    value = valid; value["schema_version"] = number; bad(value);
    value = valid; value["steps"][0]["routes"][0]["expert_id"] = number; bad(value);
  }
  value = valid; value["schema_version"] = 2; bad(value);
  value = valid; value["owner_index"] = 1; bad(value);
  value = valid; value["owner_count"] = 1; bad(value);
  value = valid; value["owner_count"] = 0; bad(value);
  value = valid; value["steps"] = Json::array(); bad(value);
  value = valid; value["steps"] = Json::object(); bad(value);
  for (const auto layer : {2, 78}) { value = valid; value["steps"][0]["layer"] = layer; bad(value); }
  value = valid; value["steps"][0]["extra"] = 0; bad(value);
  value = valid; value["steps"][0]["request_end"] = 1; bad(value);
  value = valid; value["steps"][0]["routes"] = Json::array(); bad(value);
  value = valid; value["steps"][0]["routes"][0]["extra"] = 0; bad(value);
  value = valid; value["steps"][0]["routes"][0]["ordinal"] = 8; bad(value);
  value = valid; value["steps"][0]["routes"][0]["expert_id"] = 256; bad(value);
  value = valid; value["steps"][0]["routes"][0]["expert_id"] = 3; bad(value);
  value = valid; value["steps"][0]["routes"][1]["ordinal"] = 1; bad(value);
  value = valid; value["steps"][0]["routes"][1]["expert_id"] = 2; bad(value);
  value = valid; value["steps"][0]["routes"] = Json::array();
  for (unsigned i = 0; i < 9; ++i)
    value["steps"][0]["routes"].push_back({{"ordinal", i}, {"expert_id", 2*i}});
  bad(value);
  // Exercise both sides of the step-count cap, without exceeding the byte cap.
  value = valid; value["steps"] = Json::array();
  for (std::size_t i = 0; i < 16'384; ++i) value["steps"].push_back(valid["steps"][1]);
  fixture.write(value.dump());
  require(d::OracleTrace(path, 0, 2).size() == 16'384, "Maximum bounded trace rejected");
  value["steps"].push_back(valid["steps"][1]); bad(value);
  fixture.write(valid.dump());
  for (const auto& pair : {std::pair{0U, 0U}, {2U, 2U}, {0U, 17U}, {1U, 2U}})
    rejected([&] { d::OracleTrace invalid(path, pair.first, pair.second); });
  for (const auto* payload : {"", "{", "[]", "null",
      R"({"schema_version":1,"schema_version":1,"owner_index":0,"owner_count":2,"steps":[]})",
      R"({"schema_version":1,"owner_index":0,"owner_count":2,"steps":[{"layer":3,"layer":3,"routes":[],"request_end":false}]})",
      R"({"schema_version":1,"owner_index":0,"owner_count":2,"steps":[{"layer":3,"routes":[{"ordinal":0,"expert_id":2,"expert_id":2}],"request_end":false}]})"}) {
    fixture.write(payload);
    rejected([&] { d::OracleTrace invalid(path, 0, 2); });
  }
}
void files() {
  Fixture fixture;
  const auto path = fixture.write(document().dump());
  rejected([&] { d::OracleTrace invalid(fixture.root, 0, 2); });
  require(::symlink(path.c_str(), (fixture.root / "link").c_str()) == 0, "Cannot make file symlink");
  rejected([&] { d::OracleTrace invalid(fixture.root / "link", 0, 2); });
  require(::symlink(fixture.root.c_str(), (fixture.root / "parent-link").c_str()) == 0, "Cannot make parent symlink");
  rejected([&] { d::OracleTrace invalid(fixture.root / "parent-link/trace", 0, 2); });
  rejected([&] { d::OracleTrace invalid(fixture.root / "../trace", 0, 2); });
  const auto fd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
  require(fd >= 0, "Cannot open oversized test file");
  const auto truncated = ::ftruncate(fd, 16 * 1024 * 1024 + 1);
  ::close(fd);
  require(truncated == 0, "Cannot extend bounded test file");
  rejected([&] { d::OracleTrace invalid(path, 0, 2); });
  const auto fifo = fixture.root / "fifo";
  require(::mkfifo(fifo.c_str(), 0600) == 0, "Cannot create FIFO fixture");
  const auto child = ::fork();
  require(child >= 0, "Cannot fork FIFO check");
  if (child == 0) {
    try { rejected([&] { d::OracleTrace invalid(fifo, 0, 2); }); ::_exit(0); }
    catch (...) { ::_exit(2); }
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  for (;;) {
    int status{};
    const auto result = ::waitpid(child, &status, WNOHANG);
    if (result == child) {
      require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "FIFO rejection failed");
      break;
    }
    require(result == 0 || (result < 0 && errno == EINTR), "Cannot observe FIFO child");
    if (std::chrono::steady_clock::now() >= deadline) {
      ::kill(child, SIGKILL);
      while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
      throw std::runtime_error("FIFO open blocked");
    }
    ::usleep(1000);
  }
}
}  // namespace

int main() {
  try {
    schema_and_cursor();
    files();
    std::cout << "Oracle trace checks passed: strict schema, exact routes, boundaries, bounded regular FD\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
