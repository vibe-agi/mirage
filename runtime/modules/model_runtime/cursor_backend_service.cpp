#include "cursor_backend_service.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdio>

#include <algorithm>
#include <array>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <streambuf>
#include <unordered_map>

#include "session_wire_fields.hpp"
#include "strict_json.hpp"

namespace mirage::model_service {
namespace {
using namespace wire;
constexpr std::size_t command_bytes = 16U << 20, event_bytes = 64U << 10;
constexpr std::size_t event_count = 8, max_advance_tokens = 32768;
void protocol(bool valid, const char* reason) {
  if (!valid) throw std::invalid_argument(reason);
}
void fields(const Json& j, std::initializer_list<const char*> required,
            std::initializer_list<const char*> optional = {}) {
  protocol(j.is_object(), "cursor object required");
  for (const auto* field : required) protocol(j.contains(field), "cursor field missing");
  for (const auto& item : j.items()) {
    const auto matches = [&](const char* name) { return item.key() == name; };
    protocol(std::any_of(required.begin(), required.end(), matches) ||
                 std::any_of(optional.begin(), optional.end(), matches),
             "unknown cursor field");
  }
}
std::size_t size_field(const Json& j, const char* name) {
  const auto value = unsigned_field(j, name);
  protocol(value <= std::numeric_limits<std::size_t>::max(), "cursor integer overflow");
  return static_cast<std::size_t>(value);
}
// Fixed backing allocation includes one terminator; fragmented input cannot
// cause growth or an over-limit append. There is no reader thread or queue.
class Frame final {
 public:
  Frame() : bytes_(std::make_unique<char[]>(command_bytes + 1)) {}
  std::optional<std::string> read(std::istream& input) {
    std::size_t used = 0;
    for (;;) {
      const auto next = input.get();
      if (next == std::char_traits<char>::eof()) {
        protocol(!input.bad() && input.eof(), "cursor input failed");
        protocol(used == 0, "partial cursor frame at EOF");
        return std::nullopt;
      }
      if (next == '\n') {
        bytes_[used] = '\0';
        return std::string(bytes_.get(), used);
      }
      protocol(used < command_bytes, "cursor command exceeds wire bound");
      bytes_[used++] = static_cast<char>(next);
    }
  }

 private:
  std::unique_ptr<char[]> bytes_;
};
// Serialize into bounded storage rather than dumping into a growing string.
class EventBuffer final : public std::streambuf {
 public:
  EventBuffer() { setp(bytes_.data(), bytes_.data() + event_bytes); }
  std::string_view view() const { return {pbase(), static_cast<std::size_t>(pptr() - pbase())}; }

 protected:
  int_type overflow(int_type) override {
    throw std::runtime_error("cursor event exceeds wire bound");
  }

 private:
  std::array<char, event_bytes + 1> bytes_{};
};
std::string encode(const Json& event) {
  EventBuffer buffer;
  std::ostream bounded(&buffer);
  bounded.exceptions(std::ios::badbit | std::ios::failbit);
  bounded << event;
  const auto bytes = buffer.view();
  return std::string(bytes);
}
void write_encoded(std::ostream& output, std::string_view bytes) {
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  output.put('\n');
  output.flush();
  if (!output.good()) throw std::runtime_error("cursor output failed");
}
void write(std::ostream& output, const Json& event) { write_encoded(output, encode(event)); }

// Opt-in wall split of one advance (profiling; /dev/shm/mirage-step-trace,
// checked every 256 commands): line read -> engine.advance -> events written
// -> the next line read (the frontend's turnaround). Reported every 256.
struct CursorTrace final {
  using Clock = std::chrono::steady_clock;
  bool on{};
  std::uint64_t checks{}, commands{};
  double parse_ms{}, advance_ms{}, write_ms{}, turnaround_ms{};
  Clock::time_point last_written{};
  bool enabled() {
    if (checks++ % 256 == 0) {
      const bool now = ::access("/dev/shm/mirage-step-trace", F_OK) == 0;
      if (now != on) *this = CursorTrace{};
      on = now;
    }
    return on;
  }
  static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
  void record(Clock::time_point read, Clock::time_point advance_begin, Clock::time_point advance_end,
              Clock::time_point written) {
    if (commands != 0 && ms(last_written, read) < 10.0) turnaround_ms += ms(last_written, read);
    parse_ms += ms(read, advance_begin);
    advance_ms += ms(advance_begin, advance_end);
    write_ms += ms(advance_end, written);
    last_written = written;
    if (++commands % 256 == 0) {
      const auto n = static_cast<double>(commands);
      std::fprintf(stderr,
                   "[cursor-trace] commands=%llu parse_ms=%.3f advance_ms=%.3f write_ms=%.3f turnaround_ms=%.3f "
                   "(per command, cumulative mean; turnaround over gaps < 10 ms)\n",
                   static_cast<unsigned long long>(commands), parse_ms / n, advance_ms / n, write_ms / n,
                   turnaround_ms / n);
    }
  }
};
CursorTrace& cursor_trace() {
  static CursorTrace trace;
  return trace;
}
Json authority_json(const std::optional<JointCursorAuthority>& a) {
  if (!a) return nullptr;
  return {{"revision", a->revision}, {"generation", a->generation},
          {"position", a->position}, {"digest", digest_hex(a->digest)}};
}
struct Live final {
  RequestCursorId cursor;
  std::size_t slot;
  std::optional<std::size_t> source;
  SamplingParams sampling;
  bool prefilled{};
};
// A guard never retains a flag across operations. Destruction clears it on
// output/model faults, including a throwing watch setter.
class Watch final {
 public:
  explicit Watch(const SessionBackendInfo& info) : info_(info) {}
  void begin() {
    watching_ = true;
    if (info_.watch_request) info_.watch_request(&cancel);
  }
  void clear() {
    if (watching_ && info_.watch_request) info_.watch_request(nullptr);
    watching_ = false;
  }
  ~Watch() {
    // Normal clear faults propagate from clear() below. During unwinding the
    // lane already failed; retry the unwatch without replacing that failure.
    try {
      clear();
    } catch (...) {
    }
  }
  std::atomic_bool cancel{false};

 private:
  const SessionBackendInfo& info_;
  bool watching_{};
};
std::string message(const RequestRejected& failure) {
  const auto* text = failure.what();
  std::size_t length = 0;
  while (length <= 4096 && text[length] != '\0') ++length;
  protocol(length <= 4096, "cursor rejection message exceeds wire bound");
  return std::string(text, length);
}
// Capability echo comparison rejects float/integer and boolean/integer
// coercions without serializing an untrusted object into a growing string.
bool exact_echo(const Json& actual, const Json& expected) {
  if (expected.is_number_integer()) return actual.is_number_integer() && actual == expected;
  if (actual.type() != expected.type()) return false;
  if (expected.is_object()) {
    if (actual.size() != expected.size()) return false;
    for (const auto& item : expected.items()) {
      const auto found = actual.find(item.key());
      if (found == actual.end() || !exact_echo(*found, item.value())) return false;
    }
    return true;
  }
  if (expected.is_array()) {
    if (actual.size() != expected.size()) return false;
    for (std::size_t i = 0; i < expected.size(); ++i)
      if (!exact_echo(actual[i], expected[i])) return false;
    return true;
  }
  return actual == expected;
}
}  // namespace

static void serve(SessionEngine& engine, JointExecutor* executor, const SessionBackendInfo& info,
                  std::istream& input, std::ostream& output) {
  const unsigned schema = executor ? 4 : 3;
  // D3 multi-token advances (schema 3): N tokens per advance, the event bound grows
  // by N - 1 (one token event each); off keeps every capability as before.
  const std::size_t multi = executor ? 0 : info.max_output_tokens;
  protocol(multi == 0 || (multi >= 2 && multi <= 32), "cursor max_output_tokens differs");
  const std::size_t batch_events = event_count + (multi ? multi - 1 : 0);
  if (executor) protocol(executor->max_rows() >= 2 && executor->max_rows() <= engine.slot_count(),
                         "joint capacity differs");
  protocol(!info.model_id.empty() && info.model_id.size() <= 256 && info.vocab_size > 0 &&
               info.vocab_size <= std::numeric_limits<std::uint32_t>::max() &&
               info.slot_positions.size() == engine.slot_count() && info.prefill_chunk > 0,
           "cursor capability differs");
  protocol(engine.slot_count() >= 1 && engine.slot_count() <= 8,
           "cursor slot count differs");
  protocol(std::all_of(info.slot_positions.begin(), info.slot_positions.end(),
                       [&](auto n) { return n >= 2 && n == info.slot_positions.front(); }),
           "cursor capacities differ");
  Json slots = Json::array();
  for (auto positions : info.slot_positions) slots.push_back(Json{{"max_positions", positions}});
  Json capabilities{{"model", info.model_id},
                          {"vocab_size", info.vocab_size},
                          {"slots", slots},
                          {"rollback", info.exact_rollback ? "exact" : "recompute"},
                          {"prefill_chunk", info.prefill_chunk},
                          {"sampling", engine.supports_sampling()},
                          {"rollback_points", true},
                          {"fork", engine.supports_fork()},
                          {"cursor_protocol", executor ? 2 : 1},
                          {"max_active", engine.slot_count()},
                          {"max_advance_tokens", max_advance_tokens},
                          {"command_bytes", command_bytes},
                          {"event_bytes", event_bytes},
                          {"event_count", batch_events}};
  if (multi) capabilities["max_output_tokens"] = multi;
  if (info.provenance) capabilities["provenance"] = provenance_json(*info.provenance);
  if (info.media) {  // media input (MediaCapability): absent, the capability object is exactly as before
    const auto& m = *info.media;
    protocol(!m.formats.empty() && m.max_tokens_per_item > 0 && m.identity_base >= info.vocab_size &&
                 m.identity_base + m.max_tokens_per_item <= (std::uint64_t{1} << 32) && !m.dir.empty() &&
                 static_cast<bool>(m.put) &&
                 std::all_of(m.formats.begin(), m.formats.end(), [](const std::string& f) { return !f.empty(); }),
             "cursor media capability differs");
    capabilities["media"] = Json{{"formats", m.formats},
                                 {"max_tokens_per_item", m.max_tokens_per_item},
                                 {"identity_base", m.identity_base},
                                 {"epoch", digest_hex(m.epoch)},
                                 {"dir", m.dir}};
  }
  if (executor) {
    capabilities["joint_max_rows"] = executor->max_rows();
    capabilities["joint_inputs_per_row"] = 1;
    capabilities["joint_event_count"] = 65;
  }
  write(output,
        Json{{"schema_version", schema}, {"event", "backend_ready"}, {"capabilities", capabilities}});
  Frame frame;
  std::unordered_map<std::string, Live> live;
  std::uint64_t sequence = 0;
  bool negotiated = false;
  // Retire leases at a safe boundary on EOF or failure. On a failed lane no
  // model recovery is attempted; cancellation here is bookkeeping only.
  const auto cleanup = [&] {
    for (const auto& [id, state] : live) {
      static_cast<void>(id);
      engine.cancel(state.cursor);
      std::atomic_bool cancelled{true};
      try {
        static_cast<void>(engine.advance(state.cursor, {1}, {}, cancelled));
      } catch (...) {
      }
    }
    live.clear();
  };
  try {
    while (auto line = frame.read(input)) {
      const auto trace_line_read = cursor_trace().on ? CursorTrace::Clock::now() : CursorTrace::Clock::time_point{};
      const auto document = detail::parse_strict_json(*line);
      protocol(document.is_object() && unsigned_field(document, "schema_version") == schema &&
                   document.contains("op") && document.at("op").is_string(),
               "cursor envelope differs");
      const auto next_sequence = unsigned_field(document, "sequence");
      protocol(sequence != std::numeric_limits<std::uint64_t>::max() && next_sequence != 0 &&
                   next_sequence == sequence + 1,
               "cursor sequence differs");
      sequence = next_sequence;
      const auto operation = document.at("op").get<std::string>();
      if (!negotiated) {
        fields(document, {"schema_version", "op", "sequence", "capabilities"});
        protocol(operation == "hello", "cursor hello required");
        protocol(exact_echo(document.at("capabilities"), capabilities),
                 "cursor capability echo differs");
        write(output, Json{{"schema_version", schema}, {"event", "hello_ack"}, {"sequence", sequence}});
        negotiated = true;
        continue;
      }
      if (operation == "advance_joint") {
        protocol(executor != nullptr, "joint operation requires schema4");
        fields(document, {"schema_version", "op", "sequence", "rows"});
        const auto& rows = document.at("rows");
        protocol(rows.is_array() && rows.size() >= 2 && rows.size() <= executor->max_rows(),
                 "joint row count differs");
        std::vector<std::string> ids;
        std::vector<JointCursorRef> refs;
        for (const auto& row : rows) {
          fields(row, {"request_id", "authority"});
          protocol(row.at("request_id").is_string(), "joint ID required");
          const auto id = row.at("request_id").get<std::string>();
          protocol(!id.empty() && id.size() <= 128 &&
                   std::find(ids.begin(), ids.end(), id) == ids.end(), "joint ID differs");
          const auto found = live.find(id);
          protocol(found != live.end(), "unknown joint cursor");
          const auto& a = row.at("authority");
          fields(a, {"revision", "generation", "position", "digest"});
          refs.push_back({found->second.cursor, {unsigned_field(a, "revision"),
                          unsigned_field(a, "generation"), size_field(a, "position"),
                          parse_digest(a.at("digest"))}});
          ids.push_back(id);
        }
        // All observations and encoded payloads remain private until every row,
        // final boundary, and aggregate bound has passed validation.
        std::vector<std::vector<Json>> batches(ids.size());
        std::vector<GenerateObserver> observers(ids.size());
        for (std::size_t i = 0; i < ids.size(); ++i) {
          const auto event = [&, i](const char* name) {
            return Json{{"schema_version", schema}, {"event", name}, {"sequence", sequence},
                        {"request_id", ids[i]}, {"slot", live.at(ids[i]).slot}};
          };
          observers[i].prefilled = [&, i, event](std::size_t reused, std::size_t position) {
            protocol(!live.at(ids[i]).prefilled && batches[i].empty(), "joint prefilled order differs");
            live.at(ids[i]).prefilled = true;
            auto e = event("prefilled"); e["reused"] = reused; e["position"] = position;
            batches[i].push_back(std::move(e));
          };
          observers[i].token = [&, i, event](std::int64_t token) {
            protocol(live.at(ids[i]).prefilled && token >= 0 &&
                     static_cast<std::uint64_t>(token) < info.vocab_size &&
                     (batches[i].empty() || batches[i].back()["event"] == "prefilled"),
                     "joint token order/value differs");
            auto e = event("token"); e["token"] = token; batches[i].push_back(std::move(e));
            return true;
          };
        }
        Watch watch(info); watch.begin();
        const auto result = engine.advance_joint(refs, *executor, observers, watch.cancel);
        watch.clear();
        protocol(result.count == ids.size(), "joint result count differs");
        std::vector<std::string> encoded;
        std::size_t payload_bytes = 0;
        const auto stage = [&](const Json& event) {
          auto payload = encode(event);
          protocol(encoded.size() < 65 && payload.size() <= 65 * event_bytes - payload_bytes,
                   "joint aggregate exceeds bound");
          payload_bytes += payload.size(); encoded.push_back(std::move(payload));
        };
        for (std::size_t i = 0; i < ids.size(); ++i) {
          const auto& state = live.at(ids[i]);
          const auto& row = result.rows[i];
          protocol(row.cursor == refs[i].cursor, "joint result cursor differs");
          Json boundary{{"schema_version", schema}, {"sequence", sequence},
                        {"request_id", ids[i]}, {"slot", state.slot}};
          if (row.terminal) {
            const auto& done = *row.terminal;
            protocol(!row.next && done.position == engine.history(state.slot).size() &&
                     done.digest == engine.digest(state.slot), "joint completion snapshot differs");
            boundary["event"] = "done"; boundary["stop"] = stop_name(done.stop);
            boundary["position"] = done.position; boundary["digest"] = digest_hex(done.digest);
            boundary["reused"] = done.reused; boundary["sampling"] = sampling_json(state.sampling);
            boundary["forward_steps"] = done.forward_steps;
            boundary["completion_tokens"] = done.completion_tokens;
          } else {
            boundary["event"] = "yield"; boundary["position"] = engine.history(state.slot).size();
            boundary["digest"] = digest_hex(engine.digest(state.slot));
            boundary["joint_authority"] = authority_json(row.next);
          }
          batches[i].push_back(std::move(boundary));
          protocol(batches[i].size() <= event_count, "joint row event bound exceeded");
          for (const auto& e : batches[i]) stage(e);
        }
        stage(Json{{"schema_version", schema}, {"event", "joint_complete"},
                   {"sequence", sequence}, {"request_ids", ids}});
        for (const auto& payload : encoded) write_encoded(output, payload);
        if (info.after_write) info.after_write();
        for (std::size_t i = 0; i < ids.size(); ++i)
          if (result.rows[i].terminal) live.erase(ids[i]);
        continue;
      }
      if (operation == "media_put" && info.media) {
        // Register one media item (no request ID, like hello): its payload file is in MediaCapability::dir. A
        // refused item answers media_rejected and the stream continues; a malformed command is a protocol failure.
        fields(document, {"schema_version", "op", "sequence", "media"});
        const auto& m = document.at("media");
        fields(m, {"sha256", "format", "tokens", "height", "width", "grid_thw", "bytes"});
        protocol(m.at("sha256").is_string() && m.at("format").is_string() && m.at("grid_thw").is_array() &&
                     m.at("grid_thw").size() == 3,
                 "media fields differ");
        const auto u32 = [](const Json& j, const char* name) {
          const auto value = unsigned_field(j, name);
          protocol(value <= std::numeric_limits<std::uint32_t>::max(), "media integer overflow");
          return static_cast<std::uint32_t>(value);
        };
        MediaPut put;
        put.sha256 = m.at("sha256").get<std::string>();
        put.format = m.at("format").get<std::string>();
        protocol(put.sha256.size() <= 64 && put.format.size() <= 32, "media field extent differs");
        put.tokens = u32(m, "tokens");
        put.height = u32(m, "height");
        put.width = u32(m, "width");
        for (std::size_t i = 0; i < 3; ++i) put.grid_thw[i] = u32(Json{{"g", m.at("grid_thw")[i]}}, "g");
        put.bytes = unsigned_field(m, "bytes");
        Json event{{"schema_version", schema}, {"sequence", sequence}, {"sha256", put.sha256}};
        try {
          const auto ack = info.media->put(put);
          event["event"] = "media_ack";
          event["base"] = ack.base;
          event["tokens"] = ack.tokens;
          event["epoch"] = digest_hex(info.media->epoch);
          event["cached"] = ack.cached;
        } catch (const RequestRejected& failure) {
          event["event"] = "media_rejected";
          event["message"] = message(failure);
        }
        write(output, event);
        if (info.after_write) info.after_write();
        continue;
      }
      protocol(document.contains("request_id") && document.at("request_id").is_string(),
               "cursor ID required");
      const auto id = document.at("request_id").get<std::string>();
      protocol(!id.empty() && id.size() <= 128, "cursor ID extent differs");
      if (operation == "begin") {
        fields(document,
               {"schema_version", "op", "sequence", "request_id", "slot", "keep", "keep_digest",
                "append", "eos_ids", "max_new_tokens"},
               {"sampling", "rollback_points", "fork_from"});
        protocol(!live.contains(id), "duplicate live cursor ID");
        protocol(live.size() < engine.slot_count(), "cursor active count exceeded");
        GenerateCommand command;
        command.request_id = id;
        command.slot = size_field(document, "slot");
        command.keep = size_field(document, "keep");
        command.keep_digest = parse_digest(document.at("keep_digest"));
        command.append = token_array(document, "append");
        command.eos_ids = token_array(document, "eos_ids", 256);
        command.max_new_tokens = size_field(document, "max_new_tokens");
        if (document.contains("sampling")) {
          command.sampling = sampling_field(document.at("sampling"));
          protocol(command.sampling.top_p > 0.0F, "normalized sampling top_p differs");
        }
        if (document.contains("fork_from")) command.fork_from = size_field(document, "fork_from");
        if (document.contains("rollback_points")) {
          const auto& points = document.at("rollback_points");
          protocol(points.is_array() && points.size() <= 16,
                   "cursor rollback_points extent differs");
          for (const auto& point : points)
            command.rollback_points.push_back(unsigned_field(Json{{"point", point}}, "point"));
        }
        Json boundary{{"schema_version", schema},
                      {"event", "accepted"},
                      {"sequence", sequence},
                      {"request_id", id},
                      {"slot", command.slot}};
        try {
          // The engine releases captured sources early; the wire retains the
          // additional lease through destination retirement for scheduler mirrors.
          for (const auto& [other_id, state] : live) {
            static_cast<void>(other_id);
            reject_unless(!state.source || *state.source != command.slot, "fork source is busy");
          }
          const auto cursor = engine.begin(command);
          live.emplace(id, Live{cursor, command.slot, command.fork_from, command.sampling});
        } catch (const RequestRejected& failure) {
          boundary["event"] = "rejected";
          boundary["terminal"] = false;
          boundary["message"] = message(failure);
        }
        write(output, boundary);
        if (info.after_write) info.after_write();
        continue;
      }
      protocol(operation == "advance" || operation == "cancel", "unknown cursor operation");
      if (operation == "advance" && executor)
        fields(document, {"schema_version", "op", "sequence", "request_id", "max_input_tokens", "yield_before_draw"});
      else if (operation == "advance" && multi)
        fields(document, {"schema_version", "op", "sequence", "request_id", "max_input_tokens", "max_output_tokens"});
      else if (operation == "advance")
        fields(document, {"schema_version", "op", "sequence", "request_id", "max_input_tokens"});
      else
        fields(document, {"schema_version", "op", "sequence", "request_id"});
      const auto found = live.find(id);
      protocol(found != live.end(), "unknown live cursor ID");
      auto& state = found->second;
      const auto budget = operation == "advance" ? size_field(document, "max_input_tokens") : 1;
      protocol(budget > 0 && budget <= max_advance_tokens, "cursor advance budget differs");
      std::size_t outputs = 1;
      if (multi && operation == "advance") {
        outputs = size_field(document, "max_output_tokens");
        protocol(outputs >= 1 && outputs <= multi, "cursor max_output_tokens differs");
      }
      bool prepare = false;
      if (executor && operation == "advance") {
        protocol(document.at("yield_before_draw").is_boolean(), "yield_before_draw must be boolean");
        prepare = document.at("yield_before_draw").get<bool>();
      }
      if (operation == "cancel") engine.cancel(state.cursor);
      const auto event = [&](const char* name) {
        return Json{{"schema_version", schema},
                    {"event", name},
                    {"sequence", sequence},
                    {"request_id", id},
                    {"slot", state.slot}};
      };
      // One complete bounded batch is buffered before exposing observations.
      // A safe rejection therefore never follows an observation on the wire.
      std::vector<Json> batch(batch_events);
      std::size_t used = 0;
      const auto append = [&](Json observation) {
        protocol(used < batch_events, "cursor batch exceeds event bound");
        batch[used++] = std::move(observation);
      };
      bool progress_seen = false, prefilled_seen = false, token_seen = false;
      std::size_t tokens_seen = 0;
      GenerateObserver observer;
      observer.progress = [&](std::size_t position) {
        protocol(!progress_seen && !prefilled_seen && !token_seen, "cursor progress order differs");
        progress_seen = true;
        auto e = event("progress");
        e["position"] = position;
        append(std::move(e));
      };
      observer.prefilled = [&](std::size_t reused, std::size_t position) {
        protocol(!state.prefilled && !token_seen, "cursor prefilled order differs");
        state.prefilled = true;
        prefilled_seen = true;
        auto e = event("prefilled");
        e["reused"] = reused;
        e["position"] = position;
        append(std::move(e));
      };
      observer.token = [&](std::int64_t token) {
        protocol(state.prefilled && tokens_seen < outputs && token >= 0 &&
                     static_cast<std::uint64_t>(token) < info.vocab_size,
                 "cursor token order/value differs");
        token_seen = true;
        ++tokens_seen;
        auto e = event("token");
        e["token"] = token;
        append(std::move(e));
        return true;
      };
      observer.admitted = [&] {
        if (info.request_begin) info.request_begin(id);
      };
      bool terminal = false;
      const bool traced = cursor_trace().enabled();
      const auto trace_advance_begin = traced ? CursorTrace::Clock::now() : CursorTrace::Clock::time_point{};
      {
        Watch watch(info);
        watch.begin();
        try {
          const auto result = engine.advance(state.cursor, {budget, prepare, outputs}, observer, watch.cancel);
          if (result) {
            auto e = event("done");
            e["stop"] = stop_name(result->stop);
            e["position"] = result->position;
            e["reused"] = result->reused;
            e["digest"] = digest_hex(result->digest);
            e["sampling"] = sampling_json(state.sampling);
            e["forward_steps"] = result->forward_steps;
            e["completion_tokens"] = result->completion_tokens;
            protocol(result->position == engine.history(state.slot).size() &&
                         result->digest == engine.digest(state.slot),
                     "cursor completion snapshot differs");
            append(std::move(e));
            terminal = true;
          } else {
            auto e = event("yield");
            e["position"] = engine.history(state.slot).size();
            e["digest"] = digest_hex(engine.digest(state.slot));
            if (executor) e["joint_authority"] = authority_json(engine.joint_authority(state.cursor));
            append(std::move(e));
          }
        } catch (const RequestRejected& failure) {
          if (engine.needs_recovery(state.slot)) throw;
          protocol(used == 0, "cursor rejection followed mutation observations");
          auto e = event("rejected");
          e["terminal"] = true;
          e["message"] = message(failure);
          e["position"] = engine.history(state.slot).size();
          e["digest"] = digest_hex(engine.digest(state.slot));
          append(std::move(e));
          terminal = true;
        }
        watch.clear();
      }
      const auto trace_advance_end = traced ? CursorTrace::Clock::now() : CursorTrace::Clock::time_point{};
      std::vector<std::string> encoded;
      for (std::size_t i = 0; i < used; ++i) encoded.push_back(encode(batch[i]));
      for (const auto& payload : encoded) write_encoded(output, payload);
      if (traced) cursor_trace().record(trace_line_read, trace_advance_begin, trace_advance_end, CursorTrace::Clock::now());
      // The events are on the wire: deferred backend work runs now, overlapping
      // the peer's turnaround (SessionBackendInfo::after_write).
      if (info.after_write) info.after_write();
      if (terminal) live.erase(found);
      // The yield is on the wire: run the emitted token's step now so the
      // peer's turnaround overlaps the model (the next advance then only
      // emits). Scalar decode only; the joint executor keeps its own order.
      else if (info.run_ahead_decode && operation == "advance" && executor == nullptr)
        static_cast<void>(engine.run_ahead(state.cursor));
    }
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}
void serve_cursor_stdio(SessionEngine& engine, const SessionBackendInfo& info,
                        std::istream& input, std::ostream& output) {
  serve(engine, nullptr, info, input, output);
}
void serve_joint_cursor_stdio(SessionEngine& engine, JointExecutor& executor, const SessionBackendInfo& info,
                              std::istream& input, std::ostream& output) {
  serve(engine, &executor, info, input, output);
}
}  // namespace mirage::model_service
