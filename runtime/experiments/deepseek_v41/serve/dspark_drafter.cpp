#include "dspark_drafter.hpp"

#include "dspark_window.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace mirage::experiments::deepseek_v41::serve::dspark {
namespace {

void require(const bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error("V4.1 DSpark drafter: " + message);
}

bool memcpy_to_device(void*, void* device, const void* host, const std::size_t bytes) noexcept {
  if (device == nullptr || host == nullptr) return false;
  std::memcpy(device, host, bytes);
  return true;
}
bool memcpy_to_host(void*, void* host, const void* device, const std::size_t bytes) noexcept {
  if (device == nullptr || host == nullptr) return false;
  std::memcpy(host, device, bytes);
  return true;
}
bool memcpy_device(void*, void* destination, const void* source, const std::size_t bytes) noexcept {
  if (destination == nullptr || source == nullptr) return false;
  std::memmove(destination, source, bytes);
  return true;
}

std::size_t parse_layer(const std::string_view id) {
  std::size_t layer = 0;
  const auto digits = id.substr(ring_state_prefix.size());
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), layer);
  require(parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size(),
          "ring state id is not state.dspark.kv.<layer>: " + std::string(id));
  return layer;
}

}  // namespace

DeviceCopy host_memcpy_copy() noexcept {
  return DeviceCopy{nullptr, memcpy_to_device, memcpy_to_host, memcpy_device};
}

DsparkDrafter::DsparkDrafter(std::unique_ptr<model::ModelRuntime> runtime, const DeviceCopy copy)
    : runtime_(std::move(runtime)), copy_(copy) {
  require(runtime_ != nullptr, "runtime is absent");
  require(copy_.to_device != nullptr && copy_.to_host != nullptr && copy_.device_to_device != nullptr,
          "device copy seam is incomplete");
  require(runtime_->snapshot().max_sessions == 1, "the drafter Plan admits one session");
  session_ = runtime_->open_session();
  banked_ = session_.conversation_state_count() != 0;
  states_ = banked_ ? session_.conversation_state_count() : 1;
  geometry_.max_positions = session_.snapshot().max_positions;

  // Inputs by id: the anchor token and the main_hidden rows (E = run(tokens)).
  bool anchor = false, hidden = false;
  for (std::size_t ordinal = 0; ordinal < session_.input_count(); ++ordinal) {
    const auto& id = session_.input_id(ordinal);
    const auto view = session_.input(ordinal);
    if (id == anchor_token_input) {
      require(view.dtype == mirage::ScalarType::int64 && view.rank == 1 && view.shape[0] == 1,
              "input.anchor_token is not int64 [1]");
      anchor_ = {ordinal, view};
      anchor = true;
    } else if (id == main_hidden_input) {
      require(view.dtype == mirage::ScalarType::bf16 && view.rank == 2 && view.shape[0] > 0 &&
                  view.shape[1] > 0 && view.element_strides[1] == 1 &&
                  view.element_strides[0] == view.shape[1],
              "input.main_hidden is not a dense BF16 [window, width]");
      geometry_.window = static_cast<std::size_t>(view.shape[0]);
      geometry_.main_hidden_width = static_cast<std::size_t>(view.shape[1]);
      main_hidden_ = {ordinal, view};
      hidden = true;
    } else {
      require(false, "unexpected drafter Plan input: " + id);
    }
  }
  require(anchor && hidden, "the drafter Plan lacks an input port");

  // Outputs by id: drafts int64 [B], confidence fp32 [B].
  bool drafts = false, confidence = false;
  for (std::size_t ordinal = 0; ordinal < session_.output_count(); ++ordinal) {
    const auto& id = session_.output_id(ordinal);
    const auto view = session_.output(ordinal);
    require(view.rank == 1 && view.shape[0] > 0 && view.shape[0] <= static_cast<std::int64_t>(max_block_rows),
            "drafter output is not a short vector: " + id);
    if (id == drafts_output) {
      require(view.dtype == mirage::ScalarType::int64, "output.dspark.drafts is not int64");
      drafts_ = {ordinal, view};
      drafts = true;
    } else if (id == confidence_output) {
      require(view.dtype == mirage::ScalarType::fp32, "output.dspark.confidence is not fp32");
      confidence_ = {ordinal, view};
      confidence = true;
    } else {
      require(false, "unexpected drafter Plan output: " + id);
    }
  }
  require(drafts && confidence && drafts_.view.shape[0] == confidence_.view.shape[0],
          "the drafter Plan lacks drafts/confidence of one block size");
  geometry_.block_size = static_cast<std::size_t>(drafts_.view.shape[0]);

  // States: the rings and the slot map; nothing else.
  bool slots = false;
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) {
    const auto& id = session_.state_id(ordinal);
    const auto view = session_.state(ordinal);
    if (id == slot_position_state) {
      require(view.dtype == mirage::ScalarType::int64 && view.rank == 1 &&
                  static_cast<std::size_t>(view.shape[0]) == geometry_.window,
              "state.dspark.slot_position is not int64 [window]");
      slot_position_ordinal_ = ordinal;
      slots = true;
    } else if (id.starts_with(ring_state_prefix)) {
      static_cast<void>(parse_layer(id));
      require(view.dtype == mirage::ScalarType::bf16 && view.rank == 2 &&
                  static_cast<std::size_t>(view.shape[0]) == geometry_.window,
              "ring state is not BF16 [window, head_dim]: " + id);
      ring_ordinals_.push_back(ordinal);
      geometry_.ring_ids.push_back(id);
    } else {
      require(false, "unexpected drafter session state: " + id);
    }
    geometry_.state_bytes += view.bytes;
  }
  require(slots && !ring_ordinals_.empty(), "the drafter Plan lacks its rings or slot map");
  geometry_.layers = ring_ordinals_.size();
  if (banked_) bind(0);
}

DsparkDrafter::~DsparkDrafter() {
  // The session (its stream work) goes before the Runtime; the Runtime before
  // the target image its shared operands borrow (the owner's job).
  session_ = model::ModelSession();
  runtime_.reset();
}

void DsparkDrafter::refresh_views() {
  anchor_.view = session_.input(anchor_.ordinal);
  main_hidden_.view = session_.input(main_hidden_.ordinal);
  drafts_.view = session_.output(drafts_.ordinal);
  confidence_.view = session_.output(confidence_.ordinal);
}

model::BufferView DsparkDrafter::state_view(const std::string_view id) const {
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) {
    if (session_.state_id(ordinal) == id) return session_.state(ordinal);
  }
  throw std::runtime_error("V4.1 DSpark drafter: no state " + std::string(id));
}

void DsparkDrafter::copy_to_device(void* device, const void* host, const std::size_t bytes) const {
  require(copy_.to_device(copy_.context, device, host, bytes), "copy to the device failed");
}

void DsparkDrafter::copy_to_host(void* host, const void* device, const std::size_t bytes) const {
  require(copy_.to_host(copy_.context, host, device, bytes), "copy to the host failed");
}

void DsparkDrafter::bind(const std::size_t slot) {
  require(slot < states_, "drafter state " + std::to_string(slot) + " is outside the bank of " +
                              std::to_string(states_));
  if (banked_) session_.bind_state(session_.conversation_state(slot).handle);
  bound_ = slot;
  refresh_views();
}

DraftStepResult DsparkDrafter::draft_step(const DraftStepRequest& request, DraftStepTiming* timing) {
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  const auto t0 = timing != nullptr ? Clock::now() : Clock::time_point{};
  const auto& g = geometry_;
  require(request.rows >= 1 && request.rows <= g.window,
          "window rows must be in [1, " + std::to_string(g.window) + "], got " + std::to_string(request.rows));
  require(request.anchor + 1 >= request.rows, "the window rows start before position 0");
  require(request.anchor <= g.max_positions - request.rows,
          "anchor + window rows exceed the Plan's positions");
  require(request.main_hidden != nullptr && request.row_stride >= g.main_hidden_width,
          "main_hidden rows are absent or narrower than the Plan's width");
  require(request.anchor_token >= 0 && request.anchor_token < anchor_vocab,
          "the anchor token is not a vocab id: " + std::to_string(request.anchor_token));
  // The session's position is the anchor (the Plan reads launch.position = P)
  // and tokens is E (the window nodes' row count; the routed domains fix their
  // rows to B); run() then commits P + E, which the next set_position overrides.
  session_.set_position(request.anchor);
  copy_to_device(anchor_.view.device, &request.anchor_token, sizeof(request.anchor_token));
  const std::size_t row_bytes = g.main_hidden_width * 2;
  auto* destination = static_cast<std::byte*>(main_hidden_.view.device);
  const auto* source = static_cast<const std::byte*>(request.main_hidden);
  if (request.row_stride == g.main_hidden_width) {
    if (request.on_host) copy_to_device(destination, source, row_bytes * request.rows);
    else require(copy_.device_to_device(copy_.context, destination, source, row_bytes * request.rows),
                 "main_hidden device copy failed");
  } else {
    for (std::size_t row = 0; row < request.rows; ++row) {
      const auto* from = source + row * request.row_stride * 2;
      auto* to = destination + row * row_bytes;
      if (request.on_host) copy_to_device(to, from, row_bytes);
      else require(copy_.device_to_device(copy_.context, to, from, row_bytes), "main_hidden device copy failed");
    }
  }
  const auto t1 = timing != nullptr ? Clock::now() : t0;
  session_.run(request.rows);
  const auto t2 = timing != nullptr ? Clock::now() : t0;
  DraftStepResult result;
  result.count = g.block_size;
  copy_to_host(result.drafts.data(), drafts_.view.device, g.block_size * sizeof(std::int64_t));
  copy_to_host(result.confidence.data(), confidence_.view.device, g.block_size * sizeof(float));
  if (timing != nullptr) {
    const auto t3 = Clock::now();
    timing->upload_ms = ms(t0, t1);
    timing->run_ms = ms(t1, t2);
    timing->readback_ms = ms(t2, t3);
  }
  return result;
}

void DsparkDrafter::recover() {
  session_.reset();
  if (banked_) bind(bound_);
  else refresh_views();
}

std::size_t DsparkDrafter::truncate(const std::size_t slot, const std::uint64_t length) {
  bind(slot);
  const auto view = state_view(slot_position_state);
  std::vector<std::int64_t> slots(geometry_.window);
  copy_to_host(slots.data(), view.device, view.bytes);
  const auto removed = truncate_slot_map(slots, length);
  if (removed != 0) copy_to_device(view.device, slots.data(), view.bytes);
  return removed;
}

void DsparkDrafter::clear(const std::size_t slot) {
  bind(slot);
  const auto view = state_view(slot_position_state);
  const std::vector<std::int64_t> zeros(geometry_.window, 0);
  copy_to_device(view.device, zeros.data(), view.bytes);
}

void DsparkDrafter::fork(const std::size_t from, const std::size_t to) {
  require(from != to, "fork source and destination are the same drafter state");
  require(banked_, "fork needs a drafter state bank");
  std::vector<model::BufferView> sources;
  bind(from);
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) sources.push_back(session_.state(ordinal));
  bind(to);
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) {
    const auto destination = session_.state(ordinal);
    require(destination.bytes == sources[ordinal].bytes, "drafter state layouts differ between banks");
    require(copy_.device_to_device(copy_.context, destination.device, sources[ordinal].device, destination.bytes),
            "drafter state copy failed");
  }
}

std::vector<std::byte> DsparkDrafter::checkpoint(const std::size_t slot) {
  bind(slot);
  std::vector<std::byte> bytes(geometry_.state_bytes);
  std::size_t offset = 0;
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) {
    const auto view = session_.state(ordinal);
    copy_to_host(bytes.data() + offset, view.device, view.bytes);
    offset += view.bytes;
  }
  require(offset == bytes.size(), "drafter state bytes differ");
  return bytes;
}

void DsparkDrafter::restore(const std::size_t slot, const std::span<const std::byte> bytes) {
  require(bytes.size() == geometry_.state_bytes,
          "checkpoint bytes differ from the drafter state (" + std::to_string(geometry_.state_bytes) + ")");
  bind(slot);
  std::size_t offset = 0;
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) {
    const auto view = session_.state(ordinal);
    copy_to_device(view.device, bytes.data() + offset, view.bytes);
    offset += view.bytes;
  }
}

std::size_t DsparkDrafter::saved_row_bytes(const std::size_t rows) const {
  require(rows >= 1 && rows <= geometry_.window, "saved rows must be in [1, window]");
  std::size_t bytes = 0;
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) {
    const auto view = session_.state(ordinal);
    bytes += ordinal == slot_position_ordinal_ ? view.bytes : view.bytes / geometry_.window * rows;
  }
  return bytes;
}
void DsparkDrafter::copy_rows(const std::size_t slot, const std::uint64_t first, const std::size_t rows,
                              std::byte* host, const bool save) {
  require(rows >= 1 && rows <= geometry_.window, "saved rows must be in [1, window]");
  bind(slot);
  const auto window = geometry_.window;
  const auto begin = ring_slot(first, window);
  const auto head = std::min(rows, window - begin);  // ring slots begin .. begin + head - 1, then 0 ..
  for (std::size_t ordinal = 0; ordinal < session_.state_count(); ++ordinal) {
    const auto view = session_.state(ordinal);
    auto* device = static_cast<std::byte*>(view.device);
    const auto move = [&](std::byte* at, std::size_t bytes) {
      if (save) copy_to_host(host, at, bytes);
      else copy_to_device(at, host, bytes);
      host += bytes;
    };
    if (ordinal == slot_position_ordinal_) {
      move(device, view.bytes);
      continue;
    }
    require(view.bytes % window == 0, "ring state bytes are not whole rows");
    const auto row_bytes = view.bytes / window;
    move(device + begin * row_bytes, head * row_bytes);
    if (head < rows) move(device, (rows - head) * row_bytes);
  }
}
std::vector<std::byte> DsparkDrafter::save_rows(const std::size_t slot, const std::uint64_t first,
                                                const std::size_t rows) {
  std::vector<std::byte> bytes(saved_row_bytes(rows));
  copy_rows(slot, first, rows, bytes.data(), true);
  return bytes;
}
void DsparkDrafter::restore_rows(const std::size_t slot, const std::uint64_t first, const std::size_t rows,
                                 const std::span<const std::byte> bytes) {
  require(bytes.size() == saved_row_bytes(rows), "saved drafter rows differ in size");
  copy_rows(slot, first, rows, const_cast<std::byte*>(bytes.data()), false);
}
std::vector<std::int64_t> DsparkDrafter::slot_map(const std::size_t slot) {
  bind(slot);
  const auto view = state_view(slot_position_state);
  std::vector<std::int64_t> slots(geometry_.window);
  copy_to_host(slots.data(), view.device, view.bytes);
  return slots;
}

// ---- activation beside the target ------------------------------------------

std::vector<model::SharedOperandBinding> shared_operands_from_target(const model::ModelRuntime& target,
                                                                    const std::uint32_t rank) {
  const std::string suffix = ".rank" + std::to_string(rank);
  std::vector<model::SharedOperandBinding> result;
  for (const auto& [name, dtype] : {std::pair{"resident.embed.weight", mirage::ScalarType::bf16}}) {
    auto binding = target.export_operand(name + suffix);
    require(binding.dtype == dtype && binding.rank == 2 && binding.shape[0] > 0 && binding.shape[1] > 0 &&
                binding.element_strides[1] == 1 && binding.element_strides[0] == binding.shape[1] &&
                binding.device != nullptr && binding.owner != nullptr,
            "target view is not the drafter's shared quarter: " + binding.view_id);
    result.push_back(std::move(binding));
  }
  return result;
}

std::unique_ptr<model::ModelRuntime> activate_drafter(const DrafterActivation& activation,
                                                      mirage::KernelRegistry& kernels,
                                                      std::shared_ptr<model::ExecutionPlatform> platform,
                                                      const model::ExpertStoreFactory* experts,
                                                      const model::ResidentImageFactory* resident) {
  require(!activation.activation_manifest.empty(), "the drafter activation manifest path is empty");
  require(activation.shared.size() == 1, "the drafter borrows exactly one target view (the embedding quarter)");
  const std::string suffix = ".rank" + std::to_string(activation.rank);
  for (const auto& binding : activation.shared)
    require(binding.view_id.ends_with(suffix), "shared view belongs to another rank: " + binding.view_id);
  model::ConversationStateConfig states;
  if (activation.bank_states != 0) {
    require(activation.bank_budget_bytes != 0, "a drafter state bank needs its payload ceiling");
    states.count = activation.bank_states;
    states.max_reserved_bytes = activation.bank_budget_bytes;
  } else {
    require(activation.bank_budget_bytes == 0, "a bank budget without bank states");
  }
  return model::activate_model_package(activation.activation_manifest, kernels, std::move(platform), experts,
                                       resident, nullptr, std::move(states), activation.shared);
}

std::string expand_rank_placeholder(const std::string_view text, const std::optional<std::uint32_t> rank) {
  static constexpr std::string_view placeholder = "{rank}";
  std::string result;
  std::size_t from = 0;
  for (;;) {
    const auto at = text.find(placeholder, from);
    if (at == std::string_view::npos) break;
    require(rank.has_value(), "the path holds {rank} but no rank is known to expand it: " + std::string(text));
    result.append(text.substr(from, at - from));
    result.append(std::to_string(*rank));
    from = at + placeholder.size();
  }
  result.append(text.substr(from));
  return result;
}

DrafterSwitch drafter_switch_from_environment(const std::optional<std::uint32_t> rank) {
  DrafterSwitch result;
  const char* on = std::getenv("MIRAGE_V41_DSPARK");
  if (on == nullptr || *on == '\0' || std::string_view(on) == "0") return result;
  require(std::string_view(on) == "1", "MIRAGE_V41_DSPARK must be 0 or 1");
  const char* activation = std::getenv("MIRAGE_V41_DSPARK_ACTIVATION");
  require(activation != nullptr && *activation != '\0',
          "MIRAGE_V41_DSPARK=1 needs MIRAGE_V41_DSPARK_ACTIVATION=<drafter stage>/activation.json");
  result.activation = expand_rank_placeholder(activation, rank);
  if (const char* budget = std::getenv("MIRAGE_V41_DSPARK_BANK_BYTES"); budget != nullptr && *budget != '\0') {
    const std::string_view text(budget);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result.bank_budget_bytes);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && result.bank_budget_bytes != 0,
            "MIRAGE_V41_DSPARK_BANK_BYTES must be a positive byte count");
  }
  result.on = true;
  return result;
}

}  // namespace mirage::experiments::deepseek_v41::serve::dspark
