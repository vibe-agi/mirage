// Host test of the M1 main_hidden trace writer (main_hidden_trace.hpp): the
// 64-byte header, the 48 + 30720-byte records in append order, the 32-byte
// token records, the schema sidecar, rotation of an earlier trace on open,
// the prefix checks (fail closed) and the rank-list parser. The byte layout
// pinned here is the one official_reference/main_hidden_trace.py reads
// (its test pins the same constants).
#include "main_hidden_trace.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace sv = mirage::experiments::deepseek_v41::serve;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}
template <typename F>
bool throws(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

std::vector<std::byte> read_all(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::vector<std::byte> out(bytes.size());
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

template <class T>
T at(const std::vector<std::byte>& bytes, std::size_t offset) {
  T value{};
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return value;
}

std::vector<std::byte> row_of(std::uint16_t seed) {
  std::vector<std::byte> row(sv::main_hidden_trace_payload_bytes);
  for (std::size_t i = 0; i < sv::main_hidden_trace_hidden; ++i) {
    const std::uint16_t value = static_cast<std::uint16_t>(seed + i);
    std::memcpy(row.data() + 2 * i, &value, 2);
  }
  return row;
}

fs::path scratch() {
  const char* base = std::getenv("TMPDIR");
  auto dir = fs::path(base && *base ? base : "/tmp") / ("main_hidden_trace_test_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  return dir;
}

}  // namespace

int main() {
  const auto dir = scratch();
  // Layout constants the converter pins.
  expect(sv::main_hidden_trace_record_bytes == 30768, "record bytes 30768");
  expect(sv::main_hidden_trace_payload_bytes == 30720, "payload bytes 30720");
  expect(sizeof(sv::MainHiddenTraceRecord) == 48 && sizeof(sv::MainHiddenTraceToken) == 32 &&
             sizeof(sv::MainHiddenTraceHeader) == 64,
         "wire sizes");

  {
    sv::MainHiddenTraceWriter writer(dir / "trace", 2);
    expect(fs::is_regular_file(writer.records_path()), "records file created");
    expect(fs::is_regular_file(writer.tokens_path()), "tokens file created");
    expect(fs::is_regular_file(dir / "trace" / "main_hidden-rank2.json"), "schema sidecar created");
    // A prefill run of 3 tokens at P = 5 exporting its last 2 rows, then a step.
    const std::int64_t fed[3] = {11, 12, 13};
    writer.append_tokens(1, 5, fed);
    writer.append({1, 6, 12, -1, 5, 1, 0}, row_of(100));
    writer.append({1, 7, 13, -1, 5, 1, 0}, row_of(200));
    writer.append({1, 8, 14, 15, 8, 0, 0}, row_of(300));
    writer.append({1, 9, 15, 16, 9, 2, 0}, row_of(400));
    expect(writer.records() == 4 && writer.tokens() == 3, "counts");
    // Fail closed on a malformed prefix or row.
    expect(throws([&] { writer.append({1, 10, 1, -1, 10, 3, 0}, row_of(1)); }), "unknown kind rejected");
    expect(throws([&] { writer.append({1, 10, 1, -1, 11, 0, 0}, row_of(1)); }), "run_begin > position rejected");
    expect(throws([&] { writer.append({-1, 10, 1, -1, 10, 0, 0}, row_of(1)); }), "negative slot rejected");
    expect(throws([&] { writer.append({1, 10, 1, -1, 10, 0, 7}, row_of(1)); }), "reserved != 0 rejected");
    expect(throws([&] {
             std::vector<std::byte> short_row(sv::main_hidden_trace_payload_bytes - 2);
             writer.append({1, 10, 1, -1, 10, 0, 0}, short_row);
           }),
           "short row rejected");
    expect(throws([&] { writer.append_tokens(1, 0, {}); }), "empty token run rejected");
    expect(writer.records() == 4, "rejected records not counted");
  }
  {
    const auto bytes = read_all(dir / "trace" / "main_hidden-rank2.bin");
    expect(bytes.size() == 64 + 4 * sv::main_hidden_trace_record_bytes, "file size = header + 4 records");
    expect(std::memcmp(bytes.data(), "MIRMHT01", 8) == 0, "magic");
    expect(at<std::uint32_t>(bytes, 8) == 1, "schema 1");
    expect(at<std::uint32_t>(bytes, 12) == 64, "header bytes");
    expect(at<std::uint32_t>(bytes, 16) == 15360, "hidden");
    expect(at<std::uint32_t>(bytes, 20) == 1, "dtype bf16");
    expect(at<std::uint32_t>(bytes, 24) == 48, "prefix bytes");
    expect(at<std::uint32_t>(bytes, 28) == 30768, "record bytes");
    expect(at<std::uint32_t>(bytes, 32) == 2, "rank");
    for (std::size_t i = 36; i < 64; ++i) expect(bytes[i] == std::byte{0}, "header padding zero");
    const auto record = [&](std::size_t index) { return 64 + index * sv::main_hidden_trace_record_bytes; };
    expect(at<std::int64_t>(bytes, record(0) + 0) == 1, "r0 slot");
    expect(at<std::int64_t>(bytes, record(0) + 8) == 6, "r0 position");
    expect(at<std::int64_t>(bytes, record(0) + 16) == 12, "r0 token");
    expect(at<std::int64_t>(bytes, record(0) + 24) == -1, "r0 produced");
    expect(at<std::int64_t>(bytes, record(0) + 32) == 5, "r0 run_begin");
    expect(at<std::uint32_t>(bytes, record(0) + 40) == 1, "r0 kind prefill_tail");
    expect(at<std::uint32_t>(bytes, record(0) + 44) == 0, "r0 reserved");
    expect(at<std::uint16_t>(bytes, record(0) + 48) == 100, "r0 payload[0]");
    expect(at<std::uint16_t>(bytes, record(0) + 48 + 2 * 15359) == static_cast<std::uint16_t>(100 + 15359),
           "r0 payload[last]");
    expect(at<std::int64_t>(bytes, record(2) + 24) == 15, "r2 produced");
    expect(at<std::uint32_t>(bytes, record(3) + 40) == 2, "r3 kind span");
    expect(at<std::uint16_t>(bytes, record(3) + 48) == 400, "r3 payload[0]");

    const auto tokens = read_all(dir / "trace" / "main_hidden-rank2.tokens.bin");
    expect(tokens.size() == 3 * 32, "three token records");
    for (std::size_t i = 0; i < 3; ++i) {
      expect(at<std::int64_t>(tokens, 32 * i + 0) == 1, "token slot");
      expect(at<std::int64_t>(tokens, 32 * i + 8) == 5, "token run_begin");
      expect(at<std::int64_t>(tokens, 32 * i + 16) == static_cast<std::int64_t>(5 + i), "token position");
      expect(at<std::int64_t>(tokens, 32 * i + 24) == static_cast<std::int64_t>(11 + i), "token value");
    }
    std::ifstream json(dir / "trace" / "main_hidden-rank2.json");
    const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
    expect(text.find("\"record_bytes\":30768") != std::string::npos, "sidecar record bytes");
    expect(text.find("\"rank\":2") != std::string::npos, "sidecar rank");
    expect(text.find("\"kinds\":{\"step\":0,\"prefill_tail\":1,\"span\":2}") != std::string::npos, "sidecar kinds");
  }
  {
    // Re-opening rotates the earlier files instead of truncating or appending.
    sv::MainHiddenTraceWriter writer(dir / "trace", 2);
    std::size_t rotated = 0, fresh = 0;
    for (const auto& entry : fs::directory_iterator(dir / "trace")) {
      const auto name = entry.path().filename().string();
      if (name.rfind("main_hidden-rank2.bin.", 0) == 0 || name.rfind("main_hidden-rank2.tokens.bin.", 0) == 0) ++rotated;
      if (name == "main_hidden-rank2.bin" || name == "main_hidden-rank2.tokens.bin") ++fresh;
    }
    expect(rotated == 2 && fresh == 2, "earlier trace rotated, fresh files opened");
    expect(fs::file_size(writer.records_path()) == 64, "fresh file holds only the header");
  }
  // An unwritable directory fails construction (fail closed).
  expect(throws([&] { sv::MainHiddenTraceWriter writer("/proc/no-such-dir/trace", 0); }), "unwritable dir rejected");
  // Rank selection: default rank 0 only; explicit lists; malformed lists.
  expect(sv::main_hidden_trace_rank_selected(0, nullptr) && !sv::main_hidden_trace_rank_selected(1, nullptr),
         "default selects rank 0");
  expect(sv::main_hidden_trace_rank_selected(3, "0,3") && !sv::main_hidden_trace_rank_selected(2, "0,3"),
         "explicit list");
  expect(sv::main_hidden_trace_rank_selected(1, "1"), "single rank");
  expect(throws([] { sv::main_hidden_trace_rank_selected(0, ""); }), "empty list rejected");
  expect(throws([] { sv::main_hidden_trace_rank_selected(0, "0,,1"); }), "empty item rejected");
  expect(throws([] { sv::main_hidden_trace_rank_selected(0, "a"); }), "non-digit rejected");

  fs::remove_all(dir);
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::puts("main_hidden_trace_test PASS");
  return 0;
}
