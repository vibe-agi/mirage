#include "pipeline_protocol.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

#include "../../../src/sha256.hpp"

namespace mirage::experiments::deepseek_v41::serve {
namespace {
void need(bool v) {
  if (!v) throw std::invalid_argument("invalid pipeline message");
}
void put(std::span<std::byte> b, std::size_t p, std::uint64_t v,
         std::size_t n) {
  for (std::size_t i = 0; i < n; ++i)
    b[p + n - 1 - i] = std::byte((v >> (i * 8)) & 255);
}
std::uint64_t get(std::span<const std::byte> b, std::size_t p, std::size_t n) {
  std::uint64_t v = 0;
  for (std::size_t i = 0; i < n; ++i)
    v = (v << 8) | std::to_integer<unsigned>(b[p + i]);
  return v;
}
bool mutation_op(Operation op) {
  return op >= Operation::select && op <= Operation::checkpoint;
}
void valid(const Descriptor& d) {
  need(d.operation >= Operation::select && d.operation <= Operation::close);
  need(d.key.slot < 4 && d.key.tp_rank < pipeline_wire_max_tp_world &&
       d.key.position <= pipeline_history_positions);
  need(d.checkpoint_count <= pipeline_chunk_rows &&
       d.total_rows <= pipeline_chunk_rows && d.rows <= pipeline_frame_rows);
  need(d.row_offset <= d.total_rows && d.rows <= d.total_rows - d.row_offset);
  const bool tensor =
      d.operation == Operation::boundary || d.operation == Operation::decode;
  if (!tensor) need(d.rows == 0 && d.row_offset == 0);
  if (d.operation != Operation::prefill_begin) need(d.checkpoint_count == 0);
  if (!tensor && d.operation != Operation::prefill_begin &&
      d.operation != Operation::prefill_end)
    need(d.total_rows == 0);
  if (tensor) need(d.rows > 0);
  if (d.operation == Operation::decode)
    need(d.total_rows == 1 && d.row_offset == 0 && d.rows == 1);
  if (d.operation == Operation::prefill_begin ||
      d.operation == Operation::prefill_end || tensor)
    need(d.total_rows > 0 &&
         d.total_rows <= pipeline_history_positions - d.key.position);
}
void valid_mutation(const PipelineMutation& m) {
  need(mutation_op(m.operation));
  need(m.source_slot < 4 && m.checkpoint_kind <= 2 &&
       m.checkpoint_position <= pipeline_history_positions);
  if (m.operation != Operation::fork) need(m.source_slot == 0);
  if (m.operation != Operation::restore &&
      m.operation != Operation::checkpoint && m.operation != Operation::fork)
    need(m.checkpoint_position == 0 && m.checkpoint_kind == 0);
  if (m.operation == Operation::fork)
    need(m.checkpoint_kind == 0 && m.source_slot != m.key.slot);
  if (m.operation != Operation::reset) need(!m.full_reset);
}
// Both authenticated bodies and TP agreement use this frozen representation.
void write_descriptor(std::span<std::byte, pipeline_descriptor_size> b,
                      const Descriptor& d) {
  std::fill(b.begin(), b.end(), std::byte{});
  put(b, 0, 1, 4);
  put(b, 4, static_cast<unsigned>(d.operation), 4);
  put(b, 8, d.key.tp_rank, 4);
  put(b, 12, d.key.slot, 4);
  put(b, 16, d.key.transaction, 8);
  put(b, 24, d.key.generation, 8);
  put(b, 32, d.key.position, 8);
  put(b, 40, d.total_rows, 4);
  put(b, 44, d.row_offset, 4);
  put(b, 48, d.rows, 4);
  put(b, 52, d.checkpoint_count, 4);
  std::copy(d.contract.begin(), d.contract.end(), b.begin() + 56);
}
std::size_t extent(const Descriptor& d, bool reply) {
  if (reply) {
    if (d.operation == Operation::health) return 112;
    if (d.operation == Operation::prefill_begin ||
        d.operation == Operation::boundary || d.operation == Operation::close)
      return 96;
    return 144;
  }
  if (d.operation == Operation::decode) return 112 + 40976;
  if (d.operation == Operation::boundary)
    return 96 + static_cast<std::size_t>(d.rows) * 40976;
  if (d.operation == Operation::prefill_begin)
    return 96 + static_cast<std::size_t>(d.checkpoint_count) * 16;
  if (d.operation == Operation::draw) return 120;
  if (mutation_op(d.operation)) return 128;
  return 96;
}
}  // namespace
CheckpointTarget Message::checkpoint(std::size_t index) const {
  need(index < descriptor.checkpoint_count);
  if (!checkpoints.empty()) {
    need(checkpoints.size() == descriptor.checkpoint_count);
    return checkpoints[index];
  }
  need(encoded_checkpoints.size() ==
       static_cast<std::size_t>(descriptor.checkpoint_count) * 16);
  return {
      get(encoded_checkpoints, index * 16, 8),
      static_cast<std::uint8_t>(get(encoded_checkpoints, index * 16 + 8, 4))};
}
std::size_t encode_message(std::span<std::byte> out, const Message& m) {
  const auto& d = m.descriptor;
  valid(d);
  const auto n = extent(d, m.reply);
  need(out.size() >= n && n <= pipeline_body_capacity);
  auto b = out.first(n);
  write_descriptor(b.first<pipeline_descriptor_size>(), d);
  if (m.reply) {
    if (d.operation == Operation::health) {
      put(b, 96, m.available, 8);
      put(b, 104, m.refuse, 4);
      put(b, 108, m.cancel, 4);
    } else if (n == 144) {
      need(m.completion.key == d.key);
      put(b, 96, m.completion.final_position, 8);
      put(b, 104, std::bit_cast<std::uint64_t>(m.completion.token), 8);
      std::copy(m.completion.bank_digest.begin(),
                m.completion.bank_digest.end(), b.begin() + 112);
    }
  } else if (d.operation == Operation::boundary ||
             d.operation == Operation::decode) {
    std::size_t off = 96;
    if (d.operation == Operation::decode) {
      need(m.token >= 0);
      put(b, 96, std::bit_cast<std::uint64_t>(m.token), 8);
      put(b, 104, m.want, 4);
      put(b, 108, 0, 4);
      off = 112;
    }
    need(m.hidden.size() == d.rows * pipeline_hidden_row_bytes &&
         m.pre_mix.size() == d.rows * pipeline_pre_mix_row_bytes);
    // memmove also permits the caller to stage directly into the body buffer.
    std::memmove(b.data() + off, m.hidden.data(), m.hidden.size());
    std::memmove(b.data() + off + m.hidden.size(), m.pre_mix.data(),
                 m.pre_mix.size());
  } else if (d.operation == Operation::prefill_begin) {
    need(m.checkpoints.size() == d.checkpoint_count);
    std::uint64_t previous = d.key.position;
    for (std::size_t i = 0; i < m.checkpoints.size(); ++i) {
      auto c = m.checkpoints[i];
      need(c.position > previous &&
           c.position <= d.key.position + d.total_rows && c.kind <= 2);
      previous = c.position;
      put(b, 96 + i * 16, c.position, 8);
      put(b, 104 + i * 16, c.kind, 4);
      put(b, 108 + i * 16, 0, 4);
    }
  } else if (d.operation == Operation::draw) {
    for (std::size_t i = 0; i < 3; ++i)
      put(b, 96 + i * 8, std::bit_cast<std::uint64_t>(m.sampling[i]), 8);
  } else if (mutation_op(d.operation)) {
    need(m.mutation.operation == d.operation && m.mutation.key == d.key);
    valid_mutation(m.mutation);
    put(b, 96, m.mutation.source_slot, 4);
    put(b, 100, m.mutation.checkpoint_kind, 4);
    put(b, 104, m.mutation.checkpoint_position, 8);
    put(b, 112, m.mutation.full_reset, 4);
    put(b, 116, 0, 4);
    put(b, 120, 0, 8);
  }
  return n;
}
Message decode_message(std::span<const std::byte> b, bool reply) {
  need(b.size() >= 96 && get(b, 0, 4) == 1 && get(b, 88, 8) == 0);
  Message m;
  m.reply = reply;
  auto& d = m.descriptor;
  d.operation = static_cast<Operation>(get(b, 4, 4));
  d.key = {get(b, 16, 8), get(b, 24, 8), get(b, 32, 8),
           static_cast<std::uint32_t>(get(b, 12, 4)),
           static_cast<std::uint32_t>(get(b, 8, 4))};
  d.total_rows = get(b, 40, 4);
  d.row_offset = get(b, 44, 4);
  d.rows = get(b, 48, 4);
  d.checkpoint_count = get(b, 52, 4);
  std::copy_n(b.begin() + 56, 32, d.contract.begin());
  valid(d);
  need(b.size() == extent(d, reply));
  if (reply) {
    if (d.operation == Operation::health) {
      need(get(b, 104, 4) <= 1 && get(b, 108, 4) <= 1);
      m.available = get(b, 96, 8);
      m.refuse = get(b, 104, 4);
      m.cancel = get(b, 108, 4);
    } else if (b.size() == 144) {
      m.completion.key = d.key;
      m.completion.final_position = get(b, 96, 8);
      need(m.completion.final_position <= pipeline_history_positions);
      m.completion.token = std::bit_cast<std::int64_t>(get(b, 104, 8));
      need(m.completion.token >= -1);
      std::copy_n(b.begin() + 112, 32, m.completion.bank_digest.begin());
    }
  } else if (d.operation == Operation::boundary ||
             d.operation == Operation::decode) {
    std::size_t off = 96;
    if (d.operation == Operation::decode) {
      m.token = std::bit_cast<std::int64_t>(get(b, 96, 8));
      need(m.token >= 0 && get(b, 104, 4) <= 1 && get(b, 108, 4) == 0);
      m.want = get(b, 104, 4);
      off = 112;
    }
    m.hidden = b.subspan(off, d.rows * pipeline_hidden_row_bytes);
    m.pre_mix =
        b.subspan(off + m.hidden.size(), d.rows * pipeline_pre_mix_row_bytes);
  } else if (d.operation == Operation::prefill_begin) {
    m.encoded_checkpoints = b.subspan(96);
    std::uint64_t previous = d.key.position;
    for (std::size_t i = 0; i < d.checkpoint_count; ++i) {
      const auto c = m.checkpoint(i);
      need(get(b, 104 + i * 16, 4) <= 2 && get(b, 108 + i * 16, 4) == 0 &&
           c.position > previous &&
           c.position <= d.key.position + d.total_rows);
      previous = c.position;
    }
  } else if (d.operation == Operation::draw) {
    for (std::size_t i = 0; i < 3; ++i)
      m.sampling[i] = std::bit_cast<std::int64_t>(get(b, 96 + i * 8, 8));
  } else if (mutation_op(d.operation)) {
    need(get(b, 112, 4) <= 1 && get(b, 116, 4) == 0 && get(b, 120, 8) == 0);
    m.mutation = {d.operation,
                  d.key,
                  static_cast<std::uint32_t>(get(b, 96, 4)),
                  get(b, 104, 8),
                  static_cast<std::uint32_t>(get(b, 100, 4)),
                  get(b, 112, 4) != 0};
    valid_mutation(m.mutation);
  }
  return m;
}
WorkerCommandDescriptor worker_command_descriptor(const Message& m) {
  need(!m.reply);
  const auto& d = m.descriptor;
  valid(d);
  WorkerCommandDescriptor result{};
  write_descriptor(std::span(result).first<pipeline_descriptor_size>(), d);
  mirage::detail::Sha256 hash;
  constexpr char domain[] = "mirage.v41.pipeline-worker-control.v1";
  hash.update(reinterpret_cast<const std::byte*>(domain), sizeof(domain) - 1);
  std::array<std::byte, 32> control{};
  if (d.operation == Operation::prefill_begin) {
    for (std::size_t i = 0; i < d.checkpoint_count; ++i) {
      const auto c = m.checkpoint(i);
      put(control, 0, c.position, 8);
      put(control, 8, c.kind, 4);
      hash.update(control.data(), 16);
    }
  } else if (d.operation == Operation::decode) {
    put(control, 0, std::bit_cast<std::uint64_t>(m.token), 8);
    put(control, 8, m.want, 4);
    hash.update(control.data(), 16);
  } else if (d.operation == Operation::draw) {
    for (std::size_t i = 0; i < 3; ++i)
      put(control, i * 8, std::bit_cast<std::uint64_t>(m.sampling[i]), 8);
    hash.update(control.data(), 24);
  } else if (mutation_op(d.operation)) {
    valid_mutation(m.mutation);
    put(control, 0, m.mutation.source_slot, 4);
    put(control, 4, m.mutation.checkpoint_kind, 4);
    put(control, 8, m.mutation.checkpoint_position, 8);
    put(control, 16, m.mutation.full_reset, 4);
    hash.update(control.data(), 24);
  }
  const auto digest = hash.finish();
  std::copy(digest.begin(), digest.end(), result.begin() + 96);
  return result;
}
bool worker_commands_agree(const WorkerCommandDescriptor& a,
                           const WorkerCommandDescriptor& b) {
  // Two lanes of one TP group: distinct ranks (TP2: complementary), all
  // control identical. The star agreement compares rank 0 with each follower.
  const auto rank = get(a, 8, 4), other = get(b, 8, 4);
  return rank < pipeline_wire_max_tp_world && other < pipeline_wire_max_tp_world && rank != other &&
         std::equal(a.begin(), a.begin() + 8, b.begin()) &&
         std::equal(a.begin() + 12, a.end(), b.begin() + 12);
}
bool worker_commands_agree(const Message& a, const Message& b) {
  return worker_commands_agree(worker_command_descriptor(a),
                               worker_command_descriptor(b));
}
void WorkerTransaction::require(bool v) {
  if (!v) {
    fail();
    throw std::logic_error("pipeline transaction rejected");
  }
}
void WorkerTransaction::seed_bank(std::uint32_t slot, std::uint64_t gen,
                                  std::uint64_t pos, std::uint64_t cap) {
  require(state_ == WorkerState::idle && slot < 4 && pos <= cap &&
          cap <= pipeline_history_positions);
  banks_[slot] = {gen, pos, cap, true};
  drawable_ = false;
}
void WorkerTransaction::validate_key(PipelineKey k) {
  require(k.slot < 4 && k.tp_rank < pipeline_wire_max_tp_world &&
          k.position <= pipeline_history_positions);
  const auto& b = banks_[k.slot];
  if (b.seeded)
    require(k.generation == b.generation && k.position == b.position);
}
void WorkerTransaction::begin_prefill(PipelineKey k, std::uint32_t rows,
                                      std::span<const CheckpointTarget> cp) {
  require(state_ == WorkerState::idle && k.transaction > last_transaction_);
  validate_key(k);
  require(rows > 0 && rows <= pipeline_chunk_rows &&
          rows <= pipeline_history_positions - k.position &&
          cp.size() <= pipeline_chunk_rows);
  if (banks_[k.slot].seeded)
    require(rows <= banks_[k.slot].capacity - k.position);
  auto prev = k.position;
  for (auto c : cp) {
    require(c.position > prev && c.position <= k.position + rows &&
            c.kind <= 2);
    prev = c.position;
  }
  key_ = k;
  total_ = rows;
  received_ = 0;
  advances_ = true;
  drawable_ = false;
  operation_ = Operation::prefill_begin;
  state_ = WorkerState::receiving_prefill;
}
void WorkerTransaction::accept_boundary(PipelineKey k, std::uint32_t off,
                                        std::uint32_t rows) {
  require(state_ == WorkerState::receiving_prefill && k == key_ &&
          off == received_ && rows > 0 && rows <= pipeline_frame_rows &&
          rows <= total_ - received_);
  received_ += rows;
}
void WorkerTransaction::accept_boundary(const BoundaryPart& part) {
  require(part.total_rows == total_);
  accept_boundary(part.key, part.row_offset, part.rows);
}
void WorkerTransaction::end_prefill(PipelineKey k, std::uint32_t total_rows) {
  require(total_rows == total_);
  end_prefill(k);
}
void WorkerTransaction::end_prefill(PipelineKey k) {
  require(state_ == WorkerState::receiving_prefill && k == key_ &&
          received_ == total_);
  state_ = WorkerState::executing;
}
void WorkerTransaction::decode(PipelineKey k) {
  begin_prefill(k, 1, {});
  received_ = 1;
  end_prefill(k);
  operation_ = Operation::decode;
}
void WorkerTransaction::control(Operation op, PipelineKey k) {
  require(state_ == WorkerState::idle && op >= Operation::select &&
          op <= Operation::close && op != Operation::prefill_begin &&
          op != Operation::boundary && op != Operation::prefill_end &&
          op != Operation::decode);
  if (op == Operation::draw) {
    require(drawable_ && k == last_decode_);
  } else if (op == Operation::health || op == Operation::close) {
    require(k.slot < 4 && k.tp_rank < pipeline_wire_max_tp_world &&
            k.position <= pipeline_history_positions);
  } else {
    validate_key(k);
    require(k.transaction > last_transaction_);
    drawable_ = false;
  }
  key_ = k;
  advances_ = false;
  operation_ = op;
  state_ = WorkerState::executing;
}
void WorkerTransaction::completed() {
  require(state_ == WorkerState::executing);
  if (advances_ && banks_[key_.slot].seeded)
    banks_[key_.slot].position += total_;
  if (operation_ == Operation::decode) {
    drawable_ = true;
    last_decode_ = key_;
    last_decode_.position += total_;
  } else if (operation_ == Operation::draw)
    drawable_ = false;
  if (operation_ != Operation::draw && operation_ != Operation::health &&
      operation_ != Operation::close)
    last_transaction_ = key_.transaction;
  state_ =
      operation_ == Operation::close ? WorkerState::closed : WorkerState::idle;
}
}  // namespace mirage::experiments::deepseek_v41::serve
