// P1a host test: the stream / event protocol of the deferred attention tails
// (MIRAGE_V41_PREFILL_SUBCHUNKS >= 2) as a happens-before model. The ops below
// are those mirage_v41_prefill_attention issues for a deferring span
// (backends/deepseek_v41_ffn/cuda/prefill_attention_v41.cu: steps (1)-(8) and
// WO on the prefill stream, then the copy of the attention mixes, the ring
// commit and `ready`; on the tail stream the gather, the fold, the FFN-side
// tail and `done`), the bindings' join before any other port call (the
// layer's FFN) and HookCollective's CollectiveOrder window, each with the
// buffers it reads and writes. Two layers of K spans each are issued in host
// order; vector clocks give the happens-before relation the streams and
// events imply (it does not depend on the interleaving). Checks:
//  - no two accesses to one buffer region from different streams without
//    happens-before where one of them writes (no data race);
//  - every collective happens after the collective issued before it (one
//    GPU-side order on every rank, as NCCL needs);
//  - executing the ops in any order the waits allow leaves every buffer with
//    the value of the plain sequential program (the N = 1 path).
// Negative controls: the ring commit on the tail stream, no wait for the
// previous tail before WO-B, no CollectiveOrder, no join before the FFN: each
// must be caught. This checks the protocol's design; the CUDA code is checked
// by the GPU gates (S3 prefill gate, replays).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

constexpr int streams = 2;  // 0: the prefill stream, 1: the tail stream
using Clock = std::array<std::uint64_t, streams>;

struct Op {
  enum Kind { work, record, wait } kind{work};
  int stream{};
  std::string name;
  std::vector<std::string> reads, writes;  // buffer regions
  int event{-1};        // record / wait: event id
  bool collective{};
  bool copy{};  // writes exactly the value it read (the tail's private copy of the mixes)
  // filled by the analysis
  Clock clock{};
  std::uint64_t record_version{};  // wait: the record (version) it waits for
};

struct Protocol {
  bool ring_on_tail{false};         // negative: the ring commit moved to the tail
  bool skip_done_wait{false};       // negative: WO-B writes the buffer without waiting for the previous tail
  bool no_order{false};             // negative: no CollectiveOrder
  bool no_join{false};              // negative: the FFN does not wait for the last tail
  bool deferred{true};              // false: the N = 1 path (one stream)
};

enum Event { ready = 0, done = 1, order = 2, events };

std::vector<Op> program(const Protocol& p, int layers, int spans) {
  std::vector<Op> ops;
  const auto W = [&](int stream, std::string name, std::vector<std::string> reads, std::vector<std::string> writes,
                     bool collective = false) {
    Op op;
    op.kind = Op::work;
    op.stream = stream;
    op.name = std::move(name);
    op.reads = std::move(reads);
    op.writes = std::move(writes);
    op.collective = collective;
    ops.push_back(std::move(op));
  };
  const auto R = [&](int stream, int event) {
    Op op;
    op.kind = Op::record;
    op.stream = stream;
    op.event = event;
    op.name = "record " + std::to_string(event);
    ops.push_back(op);
  };
  const auto Wt = [&](int stream, int event) {
    Op op;
    op.kind = Op::wait;
    op.stream = stream;
    op.event = event;
    op.name = "wait " + std::to_string(event);
    ops.push_back(op);
  };
  // HookCollective + CollectiveOrder: before (wait if the last collective was
  // on the other stream while enabled), the call, after (record).
  bool enabled = false, recorded = false;
  int last = 0;
  const auto collective = [&](int stream, std::string name, std::vector<std::string> reads,
                              std::vector<std::string> writes) {
    if (!p.no_order && enabled && recorded && stream != last) Wt(stream, order);
    W(stream, std::move(name), std::move(reads), std::move(writes), true);
    if (!p.no_order && enabled) {
      R(stream, order);
      last = stream;
      recorded = true;
    }
  };
  bool pending = false;
  const auto join = [&] {
    if (!pending) return;
    if (!p.no_join) Wt(0, done);
    pending = false;
    enabled = false;
  };
  for (int layer = 0; layer < layers; ++layer) {
    for (int k = 0; k < spans; ++k) {
      const std::string rows = "[" + std::to_string(k) + "]";
      const int tail = p.deferred ? 1 : 0;
      if (p.deferred && !enabled) {
        enabled = true;  // enable(): right before the deferring call
        recorded = false;
      }
      // (1)-(2): attention mixes and x from the layer input rows.
      W(0, "mix+x" + rows, {"hc" + rows, "pre" + rows}, {"ws.x", "ws.mhc", "ws.mix"});
      // (3)-(4): act_quant, the ring copy into the span window, window KV.
      W(0, "window" + rows, {"ws.x", "ring"}, {"ws.window", "ws.x_fp8"});
      // (5): compressor and index keys (session state).
      W(0, "compressor" + rows, {"ws.x", "tails"}, {"kv", "tails"});
      // (6): queries.
      W(0, "q" + rows, {"ws.x_fp8"}, {"ws.q"});
      // (7): Indexer with its S5 lists gather (prefill stream).
      collective(0, "lists gather" + rows, {"ws.q", "kv"}, {"ws.lists_staging"});
      W(0, "topk" + rows, {"ws.lists_staging"}, {"lists" + rows});
      // (8): sparse attention, o RoPE.
      W(0, "sparse" + rows, {"ws.window", "ws.q", "kv", "lists" + rows}, {"ws.o"});
      if (p.deferred) {
        if (!p.skip_done_wait) Wt(0, done);
        // WO-A, act_quant, WO-B straight into the buffer's rank slot.
        W(0, "wo" + rows, {"ws.o"}, {"ws.o_lora", "D.staging"});
        W(0, "copy mixes" + rows, {"ws.mix"}, {"D.mix"});
        ops.back().copy = true;
        if (!p.ring_on_tail) W(0, "ring commit" + rows, {"ws.window"}, {"ring"});
        R(0, ready);
        Wt(tail, ready);
        collective(tail, "wo-b gather" + rows, {"D.staging"}, {"D.staging"});
        W(tail, "fold" + rows, {"D.staging"}, {"D.out"});
        if (p.ring_on_tail) W(tail, "ring commit" + rows, {"ws.window"}, {"ring"});
        W(tail, "tail" + rows, {"D.out", "D.mix", "hc" + rows},
          {"hc" + rows, "D.mhc", "pre" + rows, "ffn_input" + rows, "ffn_post" + rows});
        R(tail, done);
        pending = true;
      } else {
        W(0, "wo" + rows, {"ws.o"}, {"ws.o_lora", "ws.q"});  // staging = the q region
        collective(0, "wo-b gather" + rows, {"ws.q"}, {"ws.q"});
        W(0, "fold" + rows, {"ws.q"}, {"ws.x"});
        W(0, "tail" + rows, {"ws.x", "ws.mix", "hc" + rows},
          {"hc" + rows, "ws.mhc", "pre" + rows, "ffn_input" + rows, "ffn_post" + rows});
        W(0, "ring commit" + rows, {"ws.window"}, {"ring"});
      }
    }
    // The layer's FFN: route joins first; it reads every row's FFN input and
    // writes every hc row, using the whole phase region (the tail buffer too).
    join();
    std::vector<std::string> reads, writes{"ws.x", "ws.q", "ws.o", "ws.mhc", "D.staging", "D.out", "D.mix", "D.mhc"};
    for (int k = 0; k < spans; ++k) {
      const std::string rows = "[" + std::to_string(k) + "]";
      reads.push_back("ffn_input" + rows);
      reads.push_back("ffn_post" + rows);
      reads.push_back("hc" + rows);
      writes.push_back("hc" + rows);
      writes.push_back("pre" + rows);
    }
    collective(0, "ffn gathers", {"ws.x"}, {"ws.x"});
    W(0, "ffn", reads, writes);
  }
  return ops;
}

struct Analysis {
  bool race{}, order_violation{};
  std::string first;
};

// Vector clocks from issue order: an op's clock is its stream's clock joined
// with the clock of the record a wait refers to (the latest record of that
// event issued before the wait), plus one in its own component.
Analysis analyse(std::vector<Op>& ops) {
  Analysis result;
  std::array<Clock, streams> stream_clock{};
  std::vector<std::optional<Clock>> event_clock(events);
  struct Access {
    int stream;
    std::uint64_t tick;  // the op's own component
    bool write;
    std::string name;
  };
  std::map<std::string, std::vector<Access>> accesses;
  const auto happens_before = [](const Access& a, const Clock& later) { return later[a.stream] >= a.tick; };
  std::optional<Clock> last_collective_clock;
  int last_collective_stream = 0;
  std::uint64_t last_collective_tick = 0;
  std::string last_collective;
  for (auto& op : ops) {
    Clock clock = stream_clock[op.stream];
    if (op.kind == Op::wait && event_clock[op.event])
      for (int s = 0; s < streams; ++s) clock[s] = std::max(clock[s], (*event_clock[op.event])[s]);
    ++clock[op.stream];
    op.clock = clock;
    stream_clock[op.stream] = clock;
    if (op.kind == Op::record) event_clock[op.event] = clock;
    if (op.kind != Op::work) continue;
    for (const bool write : {false, true})
      for (const auto& region : write ? op.writes : op.reads) {
        auto& list = accesses[region];
        for (const auto& prior : list)
          if (prior.stream != op.stream && (prior.write || write) && !happens_before(prior, clock) && !result.race) {
            result.race = true;
            result.first = "race on " + region + ": " + prior.name + " / " + op.name;
          }
        list.push_back({op.stream, clock[op.stream], write, op.name});
      }
    if (op.collective) {
      if (last_collective_clock && clock[last_collective_stream] < last_collective_tick && !result.order_violation) {
        result.order_violation = true;
        if (result.first.empty()) result.first = "collective order: " + last_collective + " / " + op.name;
      }
      last_collective_clock = clock;
      last_collective_stream = op.stream;
      last_collective_tick = clock[op.stream];
      last_collective = op.name;
    }
  }
  return result;
}

// Executes the ops in a random order the waits allow (each stream in order; a
// wait proceeds once the record it refers to ran) and returns every region's
// final value: a hash of the writing op and the values it read.
std::map<std::string, std::uint64_t> execute(const std::vector<Op>& ops, std::uint32_t seed) {
  std::map<std::string, std::uint64_t> value;
  std::array<std::vector<std::size_t>, streams> queue;
  std::vector<std::size_t> refers(ops.size(), static_cast<std::size_t>(-1));
  std::vector<std::size_t> latest(events, static_cast<std::size_t>(-1));
  for (std::size_t i = 0; i < ops.size(); ++i) {
    queue[static_cast<std::size_t>(ops[i].stream)].push_back(i);
    if (ops[i].kind == Op::wait) refers[i] = latest[static_cast<std::size_t>(ops[i].event)];
    if (ops[i].kind == Op::record) latest[static_cast<std::size_t>(ops[i].event)] = i;
  }
  std::vector<bool> ran(ops.size(), false);
  std::array<std::size_t, streams> head{};
  std::mt19937 pick(seed);
  for (;;) {
    std::vector<int> ready_streams;
    for (int s = 0; s < streams; ++s) {
      if (head[s] == queue[s].size()) continue;
      const auto i = queue[s][head[s]];
      if (ops[i].kind == Op::wait && refers[i] != static_cast<std::size_t>(-1) && !ran[refers[i]]) continue;
      ready_streams.push_back(s);
    }
    if (ready_streams.empty()) break;
    const int s = ready_streams[std::uniform_int_distribution<std::size_t>(0, ready_streams.size() - 1)(pick)];
    const auto i = queue[s][head[s]++];
    ran[i] = true;
    const auto& op = ops[i];
    if (op.kind != Op::work) continue;
    // A region's value: the writing op and the values it read, not where it
    // writes (the deferred path computes the same values into the tail's own
    // buffers); a copy passes its one value on.
    std::uint64_t h = std::hash<std::string>{}(op.name);
    for (const auto& region : op.reads) h = (h ^ value[region]) * 1099511628211ULL;
    if (op.copy) h = value[op.reads.front()];
    for (const auto& region : op.writes) value[region] = h;
  }
  return value;
}

void protocol_holds() {
  for (const int spans : {1, 2, 4}) {
    Protocol good;
    auto ops = program(good, 2, spans);
    const auto analysis = analyse(ops);
    check(!analysis.race && !analysis.order_violation,
          "deferred protocol, " + std::to_string(spans) + " spans: " + analysis.first);
    // Any execution the waits allow leaves the sequential program's values.
    Protocol plain;
    plain.deferred = false;
    const auto reference = execute(program(plain, 2, spans), 1);
    for (std::uint32_t seed = 1; seed <= 200; ++seed) {
      auto values = execute(ops, seed);
      // D.* are the tail's private copies (ws.* in the plain path): compare the model state.
      bool same = true;
      for (const auto& [region, v] : reference)
        if (region.rfind("ws.", 0) != 0 && region.rfind("D.", 0) != 0) same = same && values[region] == v;
      check(same, "deferred protocol, " + std::to_string(spans) + " spans, seed " + std::to_string(seed) +
                      ": the session state and row arrays equal the sequential program's");
      if (!same) break;
    }
  }
}

void negative_controls() {
  const auto caught = [](Protocol p, const char* what) {
    auto ops = program(p, 2, 3);
    const auto analysis = analyse(ops);
    check(analysis.race || analysis.order_violation, std::string("negative control not caught: ") + what);
  };
  Protocol ring;
  ring.ring_on_tail = true;
  caught(ring, "the ring commit on the tail stream");
  Protocol no_wait;
  no_wait.skip_done_wait = true;
  caught(no_wait, "WO-B without waiting for the previous tail");
  Protocol no_order;
  no_order.no_order = true;
  caught(no_order, "no CollectiveOrder");
  Protocol no_join;
  no_join.no_join = true;
  caught(no_join, "no join before the FFN");
}

}  // namespace

int main() {
  protocol_holds();
  negative_controls();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("deferred_tail_model_test: OK");
  return 0;
}
