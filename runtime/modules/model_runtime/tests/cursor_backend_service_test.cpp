#include "cursor_backend_service.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <new>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <vector>

// Track the frame allocation while a synthetic stream supplies an oversized
// frame without itself retaining that frame in memory.
static bool track_allocations = false;
static std::size_t largest_allocation = 0;
void* operator new(std::size_t bytes) {
  if (track_allocations) largest_allocation = std::max(largest_allocation, bytes);
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
namespace s = mirage::model_service;
using J = nlohmann::json;
void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
struct Slot final : s::SlotModel {
  std::vector<std::int64_t> state;
  s::SamplingParams sampling;
  std::size_t runs{};
  bool refuse{}, mutate_fail{};
  std::uint64_t max_positions() const override { return 1048576; }
  std::size_t max_run_tokens() const override { return 256; }
  bool supports_sampling() const override { return true; }
  bool supports_fork() const override { return true; }
  void reset() override { state.clear(); }
  std::uint64_t truncate(std::uint64_t n) override {
    state.resize(n);
    return n;
  }
  std::uint64_t fork_from(s::SlotModel& source, std::uint64_t n) override {
    const auto& other = static_cast<Slot&>(source).state;
    state.assign(other.begin(), other.begin() + n);
    return n;
  }
  void set_sampling(const s::SamplingParams& p) override {
    if (refuse) throw s::RequestRejected("safe setter refusal");
    sampling = p;
  }
  std::int64_t run(std::span<const std::int64_t> ts, bool) override {
    ++runs;
    state.insert(state.end(), ts.begin(), ts.end());
    if (mutate_fail) throw s::RequestRejected("model mutation failure");
    auto digest = s::history_digest_seed;
    for (auto t : state) digest = s::history_digest_push(digest, t);
    return 2 + ((digest ^ sampling.seed ^ state.size()) % 1022);
  }
};
J caps() {
  return {{"model", "cursor-cpu-fixture"},
          {"vocab_size", 1024},
          {"slots", J::array({J{{"max_positions", 1048576}}, J{{"max_positions", 1048576}}})},
          {"rollback", "exact"},
          {"prefill_chunk", 256},
          {"sampling", true},
          {"rollback_points", true},
          {"fork", true},
          {"cursor_protocol", 1},
          {"max_active", 2},
          {"max_advance_tokens", 32768},
          {"command_bytes", 16U << 20},
          {"event_bytes", 64U << 10},
          {"event_count", 8}};
}
J hello() {
  return {{"schema_version", 3}, {"op", "hello"}, {"sequence", 1}, {"capabilities", caps()}};
}
J begin(const char* id, std::size_t slot, std::size_t count = 5) {
  return {{"schema_version", 3},
          {"op", "begin"},
          {"request_id", id},
          {"slot", slot},
          {"keep", 0},
          {"keep_digest", "cbf29ce484222325"},
          {"append", {10, 11, 12, 13, 14}},
          {"eos_ids", {1}},
          {"max_new_tokens", count}};
}
J op(const char* id, const char* name = "advance") {
  J j{{"schema_version", 3}, {"op", name}, {"request_id", id}};
  if (std::string(name) == "advance") j["max_input_tokens"] = 2;
  return j;
}
std::string script(std::vector<J> commands) {
  std::string text = hello().dump() + "\n";
  std::uint64_t seq = 1;
  for (auto& c : commands) {
    c["sequence"] = ++seq;
    text += c.dump() + "\n";
  }
  return text;
}
struct Fixture {
  Slot a, b;
  s::SessionEngine engine{{&a, &b}, 1024};
  s::SessionBackendInfo info{"cursor-cpu-fixture", 1024, {1048576, 1048576}, true, 256};
  std::atomic_bool* watched{};
  std::size_t watches{};
  Fixture() {
    info.watch_request = [&](std::atomic_bool* flag) {
      watched = flag;
      if (flag) ++watches;
    };
  }
  std::vector<J> events;
  bool run(const std::string& text) {
    std::istringstream input(text);
    std::ostringstream output;
    bool failed = false;
    try {
      s::serve_cursor_stdio(engine, info, input, output);
    } catch (const std::exception&) {
      failed = true;
    }
    std::istringstream lines(output.str());
    std::string line;
    while (std::getline(lines, line)) events.push_back(J::parse(line));
    check(watched == nullptr, "watch outlived operation");
    return failed;
  }
};
std::vector<std::int64_t> tokens(const std::vector<J>& events, const char* id) {
  std::vector<std::int64_t> result;
  for (const auto& e : events)
    if (e.value("request_id", "") == id && e["event"] == "token") result.push_back(e["token"]);
  return result;
}
void all_resident_counts_negotiate_and_fail_closed() {
  for(std::size_t count=1;count<=9;++count) for(bool mismatch:{false,true}) {
    std::vector<Slot> storage(count);
    std::vector<s::SlotModel*> models;
    for(auto& slot:storage) models.push_back(&slot);
    s::SessionEngine engine(models,1024);
    s::SessionBackendInfo info{"cursor-cpu-fixture",1024,std::vector<std::uint64_t>(count,1048576),true,256};
    auto capabilities=caps();
    capabilities["slots"]=J::array();
    for(std::size_t slot=0;slot<count;++slot) capabilities["slots"].push_back({{"max_positions",1048576}});
    capabilities["max_active"]=mismatch?count+1:count;
    J command{{"schema_version",3},{"op","hello"},{"sequence",1},{"capabilities",capabilities}};
    std::istringstream input(command.dump()+"\n"); std::ostringstream output;
    bool refused=false;
    try { s::serve_cursor_stdio(engine,info,input,output); }
    catch(const std::exception&) { refused=true; }
    check(refused==(count==9||mismatch),"resident count/capability admission differs");
    if(!refused) {
      std::istringstream lines(output.str()); std::string line;
      std::getline(lines,line);
      check(J::parse(line)["capabilities"]==capabilities,"allocated native capacity differs");
      std::getline(lines,line);
      check(J::parse(line)["event"]=="hello_ack","resident hello missing");
    }
  }
  // A heterogeneous allocated bank is rejected before readiness publication.
  std::vector<Slot> storage(8); std::vector<s::SlotModel*> models;
  for(auto& slot:storage) models.push_back(&slot);
  s::SessionEngine engine(models,1024);
  s::SessionBackendInfo info{"cursor-cpu-fixture",1024,std::vector<std::uint64_t>(8,1048576),true,256};
  info.slot_positions.back()--;
  std::istringstream input; std::ostringstream output; bool refused=false;
  try { s::serve_cursor_stdio(engine,info,input,output); }
  catch(const std::exception&) { refused=true; }
  check(refused&&output.str().empty(),"heterogeneous bank published readiness");
}
void negotiated_interleave_matches_isolated() {
  Fixture f;
  auto a = begin("a", 0), b = begin("b", 1);
  a["sampling"] = {{"temperature", 0.7}, {"top_p", 0.9}, {"top_k", 31}, {"seed", 123456789}};
  b["sampling"] = {{"temperature", 0.8}, {"top_p", 0.95}, {"top_k", 17}, {"seed", 987654321}};
  std::vector<J> cmds{a, b};
  for (int i = 0; i < 7; ++i) {
    cmds.push_back(op("a"));
    cmds.push_back(op("b"));
  }
  check(!f.run(script(cmds)), "interleave failed");
  check(f.events[0]["capabilities"] == caps() && f.events[1]["event"] == "hello_ack",
        "handshake differs");
  std::vector<std::string> progressed;
  for (const auto& e : f.events) {
    if (e["event"] == "yield") progressed.push_back(e["request_id"]);
    if (e["event"] == "done") break;
  }
  check(std::find(progressed.begin(), progressed.end(), "a") != progressed.end() &&
            std::find(progressed.begin(), progressed.end(), "b") != progressed.end(),
        "both cursors must progress");
  for (int slot = 0; slot < 2; ++slot) {
    Slot model;
    s::SessionEngine isolated({&model}, 1024);
    s::GenerateCommand c;
    c.slot = 0;
    c.keep_digest = s::history_digest_seed;
    c.append = {10, 11, 12, 13, 14};
    c.eos_ids = {1};
    c.max_new_tokens = 5;
    c.sampling.temperature = slot ? 0.8F : 0.7F;
    c.sampling.top_p = slot ? 0.95F : 0.9F;
    c.sampling.top_k = slot ? 17 : 31;
    c.sampling.seed = slot ? 987654321 : 123456789;
    std::vector<std::int64_t> expected;
    s::GenerateObserver observer;
    observer.token = [&](auto t) {
      expected.push_back(t);
      return true;
    };
    std::atomic_bool cancel{false};
    const auto result = isolated.generate(c, observer, cancel);
    check(tokens(f.events, slot ? "b" : "a") == expected, "tokens differ from isolated");
    check(std::ranges::equal(f.engine.history(slot), isolated.history(0)),
          "history differs from isolated");
    check(f.engine.digest(slot) == result.digest, "digest differs from isolated");
  }
  check(f.a.state.size() == 9 && tokens(f.events, "a").size() == 5,
        "pending last token committed/emitted twice");
  std::uint64_t seq = 0;
  std::size_t count = 0, boundaries = 0;
  for (const auto& e : f.events)
    if (e.contains("request_id")) {
      if (e["sequence"] != seq) {
        if (seq) check(count <= 8 && boundaries == 1, "batch bound differs");
        seq = e["sequence"];
        count = boundaries = 0;
      }
      ++count;
      const auto name = e["event"].get<std::string>();
      if (name == "accepted" || name == "yield" || name == "done" || name == "rejected")
        ++boundaries;
    }
  check(count <= 8 && boundaries == 1, "last batch bound differs");
}
void cancel_and_fork_leases() {
  Fixture busy;
  auto waiting_fork = begin("fork", 1);
  waiting_fork["fork_from"] = 0;
  check(!busy.run(script({begin("source", 0), waiting_fork, op("source", "cancel"), waiting_fork,
                          op("fork", "cancel")})),
        "active fork source script");
  check(busy.events[3]["event"] == "rejected" && busy.events[5]["event"] == "accepted" &&
            busy.a.runs + busy.b.runs == 0,
        "active source refused/released without model work");
  Fixture pending;
  check(!pending.run(script({begin("pending", 0), op("pending"), op("pending"), op("pending"),
                             op("pending", "cancel")})),
        "pending-feed cancel");
  check(pending.a.runs == 3 && pending.engine.history(0).size() == 5 &&
            tokens(pending.events, "pending").size() == 1 &&
            pending.events.back()["completion_tokens"] == 1,
        "cancel committed/re-emitted pending token");
  Fixture f;
  check(!f.run(script({begin("source", 0, 1), op("source"), op("source"), op("source")})),
        "source setup");
  J fork = begin("fork", 1, 5);
  fork["keep"] = 5;
  std::ostringstream hex;
  hex << std::hex << f.engine.digest(0);
  fork["keep_digest"] = hex.str();
  fork["fork_from"] = 0;
  f.events.clear();
  const auto runs = f.a.runs + f.b.runs;
  check(!f.run(script({fork, op("fork"), begin("destination", 1), begin("source-busy", 0),
                       op("fork", "cancel"), begin("retry", 0), op("retry", "cancel")})),
        "lease script failed");
  check(f.a.runs + f.b.runs == runs + 1, "cancel ran model");
  check(f.events[4]["event"] == "rejected" && f.events[5]["event"] == "rejected",
        "leases released before terminal");
  check(f.events[6]["stop"] == "cancelled" && f.events[7]["event"] == "accepted",
        "retry after release");
}
struct Oversize final : std::streambuf {
  std::size_t left = (16U << 20) + 1;
  char byte = ' ';
  int_type underflow() override {
    if (!left) return traits_type::eof();
    setg(&byte, &byte, &byte + 1);
    --left;
    return byte;
  }
};
void framing_and_identity_fail_closed() {
  Fixture f;
  Oversize buffer;
  std::istream input(&buffer);
  std::ostringstream output;
  largest_allocation = 0;
  track_allocations = true;
  bool failed = false;
  try {
    s::serve_cursor_stdio(f.engine, f.info, input, output);
  } catch (const std::exception&) {
    failed = true;
  }
  track_allocations = false;
  check(failed && largest_allocation <= (16U << 20) + 1,
        "oversized fragmented frame allocation exceeded limit");
  for (const auto& text : std::vector<std::string>{
           "{", hello().dump(), "{\"schema_version\":3,\"schema_version\":3}\n",
           script({begin("a", 0), begin("a", 1)}),
           script({begin("a", 0), begin("b", 1), begin("overflow", 0)}), script({op("missing")}),
           script({op("missing", "cancel")})}) {
    Fixture bad;
    check(bad.run(text), "framing/identity accepted invalid input");
  }
  for (const auto& field :
       std::vector<std::string>{"extra", "sequence", "capabilities", "schema_version"}) {
    auto h = hello();
    if (field == "extra")
      h[field] = 1;
    else if (field == "sequence")
      h[field] = 2;
    else if (field == "capabilities")
      h[field]["event_count"] = 9;
    else
      h[field] = 3.0;
    Fixture bad;
    check(bad.run(h.dump() + "\n"), "invalid hello accepted");
  }
  auto utf = hello().dump();
  utf.insert(utf.find("cursor-cpu-fixture"), 1, static_cast<char>(0xff));
  Fixture invalid_utf;
  check(invalid_utf.run(utf + "\n"), "invalid UTF-8 accepted");
  auto boolean = hello();
  boolean["capabilities"]["fork"] = 1;
  Fixture bool_type;
  check(bool_type.run(boolean.dump() + "\n"), "boolean capability coercion accepted");
  for (const auto& budget : std::vector<J>{0, 32769, -1, 1.5}) {
    auto advance = op("a");
    advance["max_input_tokens"] = budget;
    Fixture bound;
    check(bound.run(script({begin("a", 0), advance})), "invalid budget accepted");
  }
  auto a = begin("a", 0);
  a["extra"] = true;
  Fixture bad;
  check(bad.run(script({a})), "unknown begin field accepted");
  a = begin("a", 0);
  a["sequence"] = 4;
  Fixture stale;
  check(stale.run(hello().dump() + "\n" + a.dump() + "\n"), "bad sequence accepted");
  a = begin("a", 0);
  a["eos_ids"] = std::vector<int>(257, 1);
  Fixture eos;
  check(eos.run(script({a})), "structural EOS extent accepted");
  a = begin("a", 0);
  a["rollback_points"] = std::vector<int>(17, 1);
  Fixture points;
  check(points.run(script({a})), "structural rollback extent accepted");
}
void admission_and_mutation_failures_differ() {
  Fixture safe;
  check(!safe.run(script({begin("setup", 0, 1), op("setup"), op("setup"), op("setup")})),
        "snapshot setup");
  const auto snapshot =
      std::vector<std::int64_t>(safe.engine.history(0).begin(), safe.engine.history(0).end());
  const auto digest = safe.engine.digest(0);
  safe.events.clear();
  safe.a.refuse = true;
  check(!safe.run(script({begin("a", 0), op("a")})), "safe refusal failed lane");
  check(std::ranges::equal(safe.engine.history(0), snapshot) && safe.engine.digest(0) == digest &&
            safe.a.state == snapshot && !safe.engine.needs_recovery(0),
        "safe refusal changed snapshot");
  check(safe.events.back()["event"] == "rejected" && safe.events.back()["terminal"] == true,
        "safe refusal boundary");
  safe.a.refuse = false;
  check(!safe.run(script({begin("a", 0), op("a", "cancel")})), "retry refused");
  Fixture mutation;
  mutation.a.mutate_fail = true;
  check(mutation.run(script({begin("a", 0), op("a")})), "model RequestRejected must fail lane");
  check(mutation.engine.needs_recovery(0) && mutation.events.back()["event"] == "accepted",
        "mutation masked as rejection");
}
void watch_target_cleared() {
  Fixture normal;
  check(!normal.run(script({begin("a", 0), op("a", "cancel")})), "normal cancel");
  check(normal.watches == 1 && normal.watched == nullptr, "normal watch");
  Fixture eof;
  check(!eof.run(script({begin("a", 0)})), "EOF cleanup");
  check(eof.watched == nullptr && eof.a.runs == 0, "EOF model work/watch");
  Fixture fail;
  fail.a.mutate_fail = true;
  check(fail.run(script({begin("a", 0), op("a")})), "exception expected");
  check(fail.watched == nullptr, "exception left watch");
  Fixture guard_fault;
  guard_fault.info.watch_request = [&](std::atomic_bool* flag) {
    guard_fault.watched = flag;
    if (flag) throw std::runtime_error("guard watch fault");
  };
  check(guard_fault.run(script({begin("a", 0), op("a")})), "guard fault masked");
  check(guard_fault.watched == nullptr && guard_fault.a.runs == 0, "guard fault watch lifetime");
  Fixture reused;
  check(!reused.run(script(
            {begin("a", 0, 1), op("a"), op("a"), op("a"), begin("a", 0), op("a", "cancel")})),
        "retired ID could not be reused");
  s::GenerateCommand c;
  c.keep_digest = s::history_digest_seed;
  c.append = {10};
  c.eos_ids = {1};
  c.max_new_tokens = 1;
  check(eof.engine.begin(c) != 0, "EOF left live lease");
}
void real_pipe_harness() {
  int commands[2], events[2];
  check(pipe(commands) == 0 && pipe(events) == 0, "pipe failed");
  const auto child = fork();
  check(child >= 0, "fork failed");
  if (child == 0) {
    dup2(commands[0], STDIN_FILENO);
    dup2(events[1], STDOUT_FILENO);
    close(commands[0]);
    close(commands[1]);
    close(events[0]);
    close(events[1]);
    execl(MIRAGE_CURSOR_HARNESS_PATH, MIRAGE_CURSOR_HARNESS_PATH, static_cast<char*>(nullptr));
    _exit(127);
  }
  close(commands[0]);
  close(events[1]);
  struct Child {
    pid_t pid;
    FILE* input;
    FILE* output;
    ~Child() {
      if (input) fclose(input);
      if (output) fclose(output);
      if (pid > 0) {
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
      }
    }
  } process{child, fdopen(commands[1], "w"), fdopen(events[0], "r")};
  check(process.input && process.output, "fdopen failed");
  const auto read = [&] {
    std::array<char, (64U << 10) + 2> line{};
    check(fgets(line.data(), line.size(), process.output) != nullptr, "child event EOF");
    const std::string text(line.data());
    check(!text.empty() && text.back() == '\n', "child event framing");
    return J::parse(text);
  };
  const auto send = [&](const J& command) {
    const auto line = command.dump() + "\n";
    check(fwrite(line.data(), 1, line.size(), process.input) == line.size() &&
              fflush(process.input) == 0,
          "child write failed");
  };
  const auto ready = read();
  check(ready["capabilities"] == caps(), "child advertised different capabilities");
  auto greeting = hello();
  greeting["capabilities"] = ready["capabilities"];
  send(greeting);
  check(read()["event"] == "hello_ack", "child negotiation failed");
  std::vector<J> commands_list{begin("a", 0), begin("b", 1)};
  for (int i = 0; i < 7; ++i) {
    commands_list.push_back(op("a"));
    commands_list.push_back(op("b"));
  }
  std::vector<J> transcript;
  std::uint64_t sequence = 1;
  for (auto command : commands_list) {
    command["sequence"] = ++sequence;
    send(command);
    for (std::size_t count = 0;; ++count) {
      check(count < 8, "child batch overflow");
      auto e = read();
      check(e["sequence"] == sequence && e["request_id"] == command["request_id"],
            "child cross-request response");
      const std::string name = e["event"];
      transcript.push_back(e);
      if (name == "accepted" || name == "yield" || name == "done" || name == "rejected") break;
    }
  }
  Fixture expected;
  check(!expected.run(script(commands_list)), "comparison transcript");
  check(tokens(transcript, "a") == tokens(expected.events, "a") &&
            tokens(transcript, "b") == tokens(expected.events, "b"),
        "pipe tokens differ");
  fclose(process.input);
  process.input = nullptr;
  check(fgetc(process.output) == EOF, "child emitted after EOF");
  int status{};
  check(waitpid(process.pid, &status, 0) == process.pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "child failed");
  process.pid = -1;
}
void joint_schema4_readiness() {
  struct Executor final : s::JointExecutor {
    std::size_t max_rows() const noexcept override { return 2; }
    void validate(std::span<const s::JointDecodeRow>) override {}
    s::JointDecodeResult run(std::span<const s::JointDecodeRow>) override { return {}; }
    void poison() noexcept override {}
  } executor;
  Slot a, b;
  s::SessionEngine engine({&a, &b}, 1024);
  s::SessionBackendInfo info{"cursor-cpu-fixture", 1024, {1048576, 1048576}, true, 256};
  std::istringstream input;
  std::ostringstream output;
  s::serve_joint_cursor_stdio(engine, executor, info, input, output);
  const auto ready = J::parse(output.str());
  check(ready["schema_version"] == 4 && ready["capabilities"]["cursor_protocol"] == 2 &&
        ready["capabilities"]["joint_max_rows"] == 2 &&
        ready["capabilities"]["joint_event_count"] == 65, "joint readiness differs");
}
void nvfp4_provenance_emission() {
  Slot slot;
  s::SessionEngine engine({&slot}, 1024);
  s::SessionBackendInfo info{"cpu", 1024, {16}, true, 1};
  s::SessionBackendInfo::Provenance p{};
  p.kind = "mirage.v41.target";
  p.model_id = "nvidia/DeepSeek-V4.1-Flash-NVFP4";
  p.source_revision = "3431dde3247c13b5957f682b1e3c6fcae2566079";
  p.kernel_id = "deepseek_v41.nvfp4_routed_expert.v1";
  p.target_sm = "sm_121"; p.code_arch = "sm_121a";
  p.overlay_sha256 = "5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5";
  p.quantization_id = "nvfp4-e2m1-e4m3-group16-w4a4-v1";
  p.package_sha256 = {std::string(64, 'a'), std::string(64, 'b')}; p.build_id = std::string(64, 'c');
  p.activation_sha256 = {std::string(64, 'd'), std::string(64, 'e')};
  p.block_bytes = 19'910'656; p.workspace_bytes_per_token = 11'149'568;
  p.layout_sha256 = "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510";
  p.served_model = "deepseek-v4.1-flash";
  for (std::uint32_t schema : {1, 2}) {
    p.schema_version = schema;
    p.release_build_id = schema == 2 ? std::optional<std::string>(std::string(64, 'f')) : std::nullopt;
    info.provenance = p;
    std::istringstream input;
    std::ostringstream output;
    s::serve_cursor_stdio(engine, info, input, output);
    const auto ready = J::parse(output.str());
    const auto& wire = ready["capabilities"]["provenance"];
    check(wire["schema_version"] == schema && wire.size() == (schema == 1 ? 16 : 17) &&
        wire.contains("release_build_id") == (schema == 2), "provenance shape differs");
    if (schema == 2) check(wire["release_build_id"] == std::string(64, 'f'), "release ID differs");
    std::cout << "nvfp4_schema" << schema << "_wire " << wire.dump() << '\n';
  }
  for (std::uint32_t schema : {1, 2, 3}) {
    p.schema_version = schema;
    p.release_build_id = schema == 1 ? std::optional<std::string>(std::string(64, 'f')) : std::nullopt;
    info.provenance = p;
    std::istringstream input;
    std::ostringstream output;
    bool refused = false;
    try { s::serve_cursor_stdio(engine, info, input, output); } catch (const std::exception&) { refused = true; }
    check(refused && output.str().empty(), "inconsistent provenance published");
  }
  for (const auto& id : {std::string(), std::string(63, 'a'), std::string(65, 'a'), std::string(64, 'A'), std::string(64, 'z')}) {
    p.schema_version = 2; p.release_build_id = id; info.provenance = p;
    std::istringstream input; std::ostringstream output;
    bool refused = false;
    try { s::serve_cursor_stdio(engine, info, input, output); } catch (const std::exception&) { refused = true; }
    check(refused && output.str().empty(), "malformed release ID published");
  }

}
int main() {
  try {
    nvfp4_provenance_emission();
    joint_schema4_readiness();
    std::cout << "joint_schema4_readiness PASS\n";
    all_resident_counts_negotiate_and_fail_closed();
    std::cout << "all_resident_counts_negotiate_and_fail_closed PASS\n";
    negotiated_interleave_matches_isolated();
    std::cout << "negotiated_interleave_matches_isolated PASS\n";
    cancel_and_fork_leases();
    std::cout << "cancel_and_fork_leases PASS\n";
    framing_and_identity_fail_closed();
    std::cout << "framing_and_identity_fail_closed PASS\n";
    admission_and_mutation_failures_differ();
    std::cout << "admission_and_mutation_failures_differ PASS\n";
    watch_target_cleared();
    std::cout << "watch_target_cleared PASS\n";
    real_pipe_harness();
    std::cout << "real_pipe_harness PASS\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
