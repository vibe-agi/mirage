#include "cursor_backend_service.hpp"
#include "provenance_emission_cases.hpp"

#include <deque>
#include <functional>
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
  std::function<bool(std::int64_t)> accept;  // media identity tokens (SlotModel::accepts_input_token)
  std::vector<std::int64_t> asked;
  bool accepts_input_token(std::int64_t t) override {
    asked.push_back(t);
    return accept && accept(t);
  }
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
// V4b: SessionBackendInfo::after_write runs once per command, right after
// that command's events are on the wire (the output holds all of them) and
// before the run-ahead step, so deferred backend work overlaps the peer's
// turnaround.
void after_write_follows_every_write() {
  for (const bool ahead : {false, true}) {
    Slot a, b;
    s::SessionEngine engine{{&a, &b}, 1024};
    s::SessionBackendInfo info{"cursor-cpu-fixture", 1024, {1048576, 1048576}, true, 256};
    info.run_ahead_decode = ahead;
    std::ostringstream output;
    std::vector<std::size_t> written;
    info.after_write = [&] { written.push_back(output.str().size()); };
    std::vector<J> cmds{begin("a", 0, 4)};
    for (int i = 0; i < 6; ++i) cmds.push_back(op("a"));
    std::istringstream input(script(cmds));
    s::serve_cursor_stdio(engine, info, input, output);
    check(written.size() == cmds.size(), "after_write once per command");
    std::istringstream lines(output.str());
    std::string line;
    std::vector<std::size_t> ends;  // output bytes after each command's last event
    std::size_t size = 0;
    std::uint64_t last = 0;
    while (std::getline(lines, line)) {
      const auto e = J::parse(line);
      size += line.size() + 1;
      if (!e.contains("sequence") || e["sequence"].get<std::uint64_t>() < 2) continue;
      const auto sequence = e["sequence"].get<std::uint64_t>();
      if (sequence != last) ends.push_back(size);
      else ends.back() = size;
      last = sequence;
    }
    check(ends == written, "after_write sees exactly the command's events written");
  }
}

// ---- D3 multi-token advances ----------------------------------------------------
// A speculative mock: its tokens are the plain Slot's function of the history, but
// every forward also computes the next `ahead` (feed, token) pairs, which later runs
// with exactly those feeds serve without a forward (output_ready), as a verify's
// accepted rows. The token stream is therefore the plain model's by construction;
// only the number of forwards differs.
struct SpecSlot final : s::SlotModel {
  std::vector<std::int64_t> state;
  std::deque<std::pair<std::int64_t, std::int64_t>> ahead;
  std::size_t forwards{}, served{};
  std::uint64_t max_positions() const override { return 1048576; }
  std::size_t max_run_tokens() const override { return 256; }
  bool supports_sampling() const override { return true; }
  void reset() override {
    state.clear();
    ahead.clear();
  }
  std::uint64_t truncate(std::uint64_t n) override {
    state.resize(n);
    ahead.clear();
    return n;
  }
  static std::int64_t next(const std::vector<std::int64_t>& history) {
    auto digest = s::history_digest_seed;
    for (auto t : history) digest = s::history_digest_push(digest, t);
    return 2 + static_cast<std::int64_t>((digest ^ history.size()) % 1022);
  }
  bool output_ready(std::int64_t feed) const override { return !ahead.empty() && ahead.front().first == feed; }
  std::int64_t run(std::span<const std::int64_t> ts, bool want) override {
    if (want && ts.size() == 1 && output_ready(ts[0])) {
      state.push_back(ts[0]);
      const auto result = ahead.front().second;
      ahead.pop_front();
      ++served;
      return result;
    }
    ahead.clear();
    ++forwards;
    state.insert(state.end(), ts.begin(), ts.end());
    const auto result = next(state);
    if (want) {
      // 0..5 accepted rows, a function of the position (deterministic).
      auto history = state;
      auto feed = result;
      for (std::size_t j = 0; j < state.size() % 6; ++j) {
        history.push_back(feed);
        const auto token = next(history);
        ahead.emplace_back(feed, token);
        feed = token;
      }
    }
    return result;
  }
};
std::vector<std::int64_t> plain_tokens(std::size_t max_new, std::vector<std::int64_t> eos) {
  Slot model;
  s::SessionEngine isolated({&model}, 1024);
  s::GenerateCommand c;
  c.slot = 0;
  c.keep_digest = s::history_digest_seed;
  c.append = {10, 11, 12, 13, 14};
  c.eos_ids = std::move(eos);
  c.max_new_tokens = max_new;
  std::vector<std::int64_t> out;
  s::GenerateObserver observer;
  observer.token = [&](auto t) {
    out.push_back(t);
    return true;
  };
  std::atomic_bool cancel{false};
  static_cast<void>(isolated.generate(c, observer, cancel));
  return out;
}
J done_of(const std::vector<J>& events) {
  for (const auto& e : events)
    if (e.value("event", "") == "done") return e;
  return J{};
}
struct MultiRun {
  std::vector<J> events;
  SpecSlot model;
  bool failed{};
};
MultiRun run_multi(std::size_t multi, std::size_t max_new, std::vector<std::int64_t> eos, int advances,
                   std::size_t cancel_after = 0, std::size_t outputs = 0) {
  MultiRun r;
  s::SessionEngine engine({&r.model}, 1024);
  s::SessionBackendInfo info{"cursor-cpu-fixture", 1024, {1048576}, true, 256};
  info.max_output_tokens = multi;
  auto c = caps();
  c["slots"] = J::array({J{{"max_positions", 1048576}}});
  c["max_active"] = 1;
  c["fork"] = false;  // one slot
  if (multi) {
    c["event_count"] = 8 + multi - 1;
    c["max_output_tokens"] = multi;
  }
  auto b = begin("m", 0, max_new);
  b["eos_ids"] = eos;
  std::vector<J> cmds{b};
  for (int i = 0; i < advances; ++i) {
    if (cancel_after && static_cast<std::size_t>(i) == cancel_after) {
      cmds.push_back(op("m", "cancel"));
      break;
    }
    J a = op("m");
    a["max_input_tokens"] = 8;
    if (multi) a["max_output_tokens"] = outputs ? outputs : multi;
    cmds.push_back(a);
  }
  std::string text = J{{"schema_version", 3}, {"op", "hello"}, {"sequence", 1}, {"capabilities", c}}.dump() + "\n";
  std::uint64_t seq = 1;
  for (auto& x : cmds) {
    x["sequence"] = ++seq;
    text += x.dump() + "\n";
  }
  std::istringstream input(text);
  std::ostringstream output;
  std::string error;
  try {
    s::serve_cursor_stdio(engine, info, input, output);
  } catch (const std::exception& e) {
    error = e.what();
    r.failed = true;
  }
  std::istringstream lines(output.str());
  std::string line;
  while (std::getline(lines, line)) r.events.push_back(J::parse(line));
  // The scripted input over-provisions advances (how many a request needs is
  // what multi-token advances change): the first advance after `done` names
  // an ID that is no longer live, which ends the script, not the test.
  if (r.failed && !done_of(r.events).empty() &&
      error.find("unknown live cursor ID") != std::string::npos)
    r.failed = false;
  return r;
}
std::size_t max_tokens_per_batch(const std::vector<J>& events) {
  std::size_t best = 0, count = 0;
  std::uint64_t seq = 0;
  for (const auto& e : events) {
    if (!e.contains("sequence")) continue;
    if (e["sequence"] != seq) {
      seq = e["sequence"];
      count = 0;
    }
    if (e.value("event", "") == "token") best = std::max(best, ++count);
  }
  return best;
}
void multi_token_advances() {
  // Off: the capability object is the classic one, one token per advance.
  {
    auto r = run_multi(0, 20, {1}, 30);
    check(!r.failed && r.events[0]["capabilities"].count("max_output_tokens") == 0 &&
              r.events[0]["capabilities"]["event_count"] == 8,
          "multi off: capabilities differ");
    check(tokens(r.events, "m") == plain_tokens(20, {1}) && max_tokens_per_batch(r.events) == 1,
          "multi off: one token per advance, the plain stream");
  }
  // On: the identical token stream, several tokens per advance, fewer advances.
  for (const std::size_t multi : {2U, 4U, 16U}) {
    auto r = run_multi(multi, 40, {1}, 60);
    const auto plain = plain_tokens(40, {1});
    check(!r.failed && tokens(r.events, "m") == plain, "multi: token stream differs from plain");
    check(max_tokens_per_batch(r.events) >= 2 && max_tokens_per_batch(r.events) <= multi,
          "multi: batches carry 2..N tokens");
    const auto done = done_of(r.events);
    check(done.value("stop", "") == "max_new_tokens" && done["completion_tokens"] == 40 &&
              done["position"] == 5 + 40 - 1,
          "multi: max_new_tokens completion differs");
    check(r.model.served != 0, "multi: no token was served without a forward");
  }
  // A per-advance request below the negotiated maximum is honoured.
  {
    auto r = run_multi(8, 30, {1}, 60, 0, 2);
    check(!r.failed && tokens(r.events, "m") == plain_tokens(30, {1}) && max_tokens_per_batch(r.events) <= 2,
          "multi: per-advance max_output_tokens differs");
  }
  // max_new_tokens and EOS cut mid-batch at exactly the plain token.
  for (const std::size_t max_new : {1U, 3U, 7U, 11U}) {
    auto r = run_multi(16, max_new, {1}, 40);
    check(!r.failed && tokens(r.events, "m") == plain_tokens(max_new, {1}) &&
              done_of(r.events)["completion_tokens"] == max_new,
          "multi: max_new_tokens cut differs");
  }
  {
    const auto plain = plain_tokens(40, {1});
    for (const std::size_t at : {1U, 4U, 9U}) {
      const std::vector<std::int64_t> eos{plain.at(at)};
      auto r = run_multi(16, 40, eos, 60);
      const auto expect = plain_tokens(40, eos);
      check(!r.failed && tokens(r.events, "m") == expect && done_of(r.events).value("stop", "") == "eos" &&
                done_of(r.events)["position"] == 5 + expect.size(),
            "multi: EOS cut differs");
    }
  }
  // Cancel after any number of multi-token advances: the committed snapshot is the
  // last yield's, as with one token per advance.
  for (const std::size_t after : {1U, 2U, 3U, 5U}) {
    auto r = run_multi(16, 40, {1}, 40, after);
    std::size_t yielded = 0;
    std::string digest;
    for (const auto& e : r.events)
      if (e.value("event", "") == "yield") {
        yielded = e["position"];
        digest = e["digest"];
      }
    const auto done = done_of(r.events);
    check(!r.failed && done.value("stop", "") == "cancelled" && done["position"] == yielded &&
              done["digest"] == digest,
          "multi: cancel snapshot differs from the last yield");
  }
  // On: max_output_tokens is required on every advance and bounded.
  {
    auto r = run_multi(4, 10, {1}, 3, 0, 5);
    check(r.failed, "multi: an advance above the negotiated maximum must fail closed");
  }
}

// Media input (SessionBackendInfo::media). Off: the capability object is unchanged, media_put fails the lane exactly
// as any operation without a request ID did, and tokens past the vocabulary are refused. On: capabilities.media,
// media_ack / media_rejected (the stream continues), malformed commands fail closed, identity tokens admitted only
// through the model (accepts_input_token), never as EOS ids.
void media_capability_and_put() {
  const auto put_doc = [](const char* sha, std::uint64_t tokens) {
    return J{{"schema_version", 3},
             {"op", "media_put"},
             {"media",
              {{"sha256", sha}, {"format", "embed_bf16"}, {"tokens", tokens}, {"height", 112}, {"width", 112},
               {"grid_thw", {1, 8, 8}}, {"bytes", tokens * 8192}}}};
  };
  const std::string sha(64, 'a');
  {  // off
    Fixture off;
    check(off.run(script({put_doc(sha.c_str(), 16)})), "media_put without the capability must fail the lane");
    check(off.events.size() == 2 && off.events[0]["capabilities"] == caps() &&
              !off.events[0]["capabilities"].contains("media") && off.events[1]["event"] == "hello_ack",
          "media-off capability or events differ");
    Fixture off2;
    auto b = begin("x", 0);
    b["append"] = {10, 11, std::int64_t{1} << 31};
    check(!off2.run(script({b})), "begin rejection must not fail the lane");
    check(off2.events.back()["event"] == "rejected" &&
              off2.events.back()["message"] == "token is outside the vocabulary" && off2.a.asked.size() == 1,
          "a token past the vocabulary is refused as before (the default model accepts none)");
  }
  // on
  Fixture on;
  std::vector<s::MediaPut> puts;
  s::MediaCapability media;
  media.formats = {"embed_bf16"};
  media.max_tokens_per_item = 8000;
  media.identity_base = std::uint64_t{1} << 31;
  media.epoch = 0x0123456789abcdefULL;
  media.dir = "/dev/shm/mirage-test-media";
  media.put = [&](const s::MediaPut& p) {
    puts.push_back(p);
    if (p.sha256 == std::string(64, 'b')) throw s::RequestRejected("media sha256 differs");
    return s::MediaAck{puts.size() == 1 ? 0U : 16U, p.tokens, puts.size() > 2};
  };
  on.info.media = media;
  on.a.accept = [](std::int64_t t) { return t >= (std::int64_t{1} << 31) && t < (std::int64_t{1} << 31) + 16; };
  auto caps_on = caps();
  caps_on["media"] = {{"formats", {"embed_bf16"}}, {"max_tokens_per_item", 8000},
                      {"identity_base", std::uint64_t{1} << 31}, {"epoch", "0123456789abcdef"},
                      {"dir", "/dev/shm/mirage-test-media"}};
  const auto script_on = [&](std::vector<J> commands) {
    J h = hello();
    h["capabilities"] = caps_on;
    std::string text = h.dump() + "\n";
    std::uint64_t seq = 1;
    for (auto& c : commands) {
      c["sequence"] = ++seq;
      text += c.dump() + "\n";
    }
    return text;
  };
  const std::int64_t id0 = std::int64_t{1} << 31;
  auto image = begin("img", 0, 3);
  image["append"] = {10, 154830 % 1024, id0, id0 + 1, id0 + 15, 11};
  auto unknown = begin("unknown", 1, 3);
  unknown["append"] = {10, id0 + 16, 11};
  auto eos = begin("eos", 1, 3);
  eos["eos_ids"] = {id0};
  check(!on.run(script_on({put_doc(sha.c_str(), 16), put_doc(std::string(64, 'b').c_str(), 16),
                           put_doc(std::string(64, 'c').c_str(), 24), put_doc(sha.c_str(), 16), image, op("img"),
                           op("img"), op("img"), op("img"), unknown, eos})),
        "media lane failed");
  check(on.events[0]["capabilities"] == caps_on, "media capability differs");
  const auto& ack = on.events[2];
  check(ack["event"] == "media_ack" && ack["sequence"] == 2 && ack["sha256"] == sha && ack["base"] == 0 &&
            ack["tokens"] == 16 && ack["epoch"] == "0123456789abcdef" && ack["cached"] == false && ack.size() == 8,
        "media_ack differs");
  check(on.events[3]["event"] == "media_rejected" && on.events[3]["message"] == "media sha256 differs" &&
            on.events[3]["sequence"] == 3,
        "media_rejected differs");
  check(on.events[4]["event"] == "media_ack" && on.events[4]["base"] == 16 && on.events[5]["cached"] == true,
        "second ack / cached ack differ");
  check(puts.size() == 4 && puts[0].format == "embed_bf16" && puts[0].tokens == 16 && puts[0].height == 112 &&
            puts[0].grid_thw == std::array<std::uint32_t, 3>{1, 8, 8} && puts[0].bytes == 16 * 8192,
        "media_put fields differ");
  check(on.events[6]["event"] == "accepted" && !tokens(on.events, "img").empty(), "identity tokens not admitted");
  check(std::ranges::equal(std::vector<std::int64_t>(on.engine.history(0).begin(), on.engine.history(0).begin() + 6),
                           std::vector<std::int64_t>{10, 154830 % 1024, id0, id0 + 1, id0 + 15, 11}),
        "identity tokens are history like any token");
  J unknown_ev, eos_ev;
  for (const auto& e : on.events) {
    if (e.value("request_id", "") == "unknown") unknown_ev = e;
    if (e.value("request_id", "") == "eos") eos_ev = e;
  }
  check(unknown_ev["event"] == "rejected" && unknown_ev["message"] == "token is outside the vocabulary",
        "an identity token the model does not accept must be rejected");
  check(eos_ev["event"] == "rejected", "EOS ids stay vocabulary-only");
  // malformed media commands fail closed
  for (const auto& mutate : std::vector<std::function<void(J&)>>{
           [](J& d) { d["media"].erase("bytes"); }, [](J& d) { d["media"]["extra"] = 1; },
           [](J& d) { d["media"]["grid_thw"] = {1, 8}; }, [](J& d) { d["media"]["tokens"] = -1; },
           [](J& d) { d["media"]["height"] = std::uint64_t{1} << 33; }, [](J& d) { d["request_id"] = "x"; }}) {
    Fixture bad;
    bad.info.media = media;
    auto d = put_doc(sha.c_str(), 16);
    mutate(d);
    check(bad.run(script_on({d})), "malformed media_put accepted");
  }
  // an invalid capability refuses to serve
  Fixture invalid;
  invalid.info.media = media;
  invalid.info.media->identity_base = 1000;  // below the vocabulary
  check(invalid.run(script_on({})) && invalid.events.empty(), "invalid media capability published readiness");
}

void nvfp4_provenance_emission() {
  Slot slot;
  s::SessionEngine engine({&slot}, 1024);
  mirage::model_service::test::provenance_emission_cases(
      [&](const s::SessionBackendInfo& info, std::istream& input, std::ostream& output) {
        s::serve_cursor_stdio(engine, info, input, output);
      },
      [](const std::string& text) { return J::parse(text).at("capabilities").at("provenance"); });
}

int main() {
  try {
    nvfp4_provenance_emission();
    multi_token_advances();
    std::cout << "multi_token_advances PASS\n";
    after_write_follows_every_write();
    std::cout << "after_write_follows_every_write PASS\n";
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
    media_capability_and_put();
    std::cout << "media_capability_and_put PASS\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
