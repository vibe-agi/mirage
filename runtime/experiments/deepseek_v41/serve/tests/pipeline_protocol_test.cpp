#include "pipeline_protocol.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>
using namespace mirage::experiments::deepseek_v41::serve;
void check(bool v) {
  if (!v) throw std::runtime_error("assertion");
}
template <class F>
void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught);
}
int main() {
  const PipelineKey k{1, 7, 128, 2, 0};
  WorkerTransaction bad;
  bad.begin_prefill(k, 257, {});
  bad.accept_boundary(k, 0, 256);
  rejects([&] { bad.accept_boundary(k, 0, 1); });
  check(bad.state() == WorkerState::failed);
  rejects([&] { bad.end_prefill(k); });
  WorkerTransaction tx;
  tx.begin_prefill(k, 257, {});
  tx.accept_boundary(k, 0, 256);
  tx.accept_boundary(k, 256, 1);
  tx.end_prefill(k);
  check(tx.state() == WorkerState::executing);
  tx.completed();
  check(tx.state() == WorkerState::idle);
  WorkerTransaction totals;
  totals.begin_prefill(k, 257, {});
  rejects(
      [&] { totals.accept_boundary(BoundaryPart{k, 256, 0, 256, {}, {}}); });
  WorkerTransaction ending_total;
  ending_total.begin_prefill(k, 1, {});
  ending_total.accept_boundary(k, 0, 1);
  rejects([&] { ending_total.end_prefill(k, 2); });
  WorkerTransaction early;
  early.begin_prefill(k, 257, {});
  early.accept_boundary(k, 0, 256);
  rejects([&] { early.end_prefill(k); });
  WorkerTransaction health;
  health.begin_prefill(k, 1, {});
  rejects([&] { health.control(Operation::health, k); });
  WorkerTransaction draw;
  draw.begin_prefill(k, 1, {});
  rejects([&] { draw.control(Operation::draw, k); });
  WorkerTransaction bank;
  bank.seed_bank(2, 8, 128, 1048576);
  rejects([&] { bank.begin_prefill(k, 1, {}); });
  WorkerTransaction pos;
  pos.seed_bank(2, 7, 129, 1048576);
  rejects([&] { pos.begin_prefill(k, 1, {}); });
  std::vector<std::byte> buffer(pipeline_body_capacity), hidden(256 * 40960),
      pre(256 * 16);
  for (std::size_t i = 0; i < hidden.size(); ++i)
    hidden[i] = std::byte((i * 131 + 128) % 256);
  for (std::size_t i = 0; i < pre.size(); ++i) pre[i] = std::byte(i % 256);
  // Include raw signed-zero and arbitrary NaN/Inf payloads, without floats.
  hidden[0] = std::byte{0};
  hidden[1] = std::byte{128};
  pre[0] = std::byte{0};
  pre[1] = std::byte{0};
  pre[2] = std::byte{0};
  pre[3] = std::byte{128};
  Message m;
  m.descriptor = {Operation::boundary, k, 257, 0, 256, 0, {}};
  m.hidden = hidden;
  m.pre_mix = pre;
  for (std::size_t i = 0; i < 32; ++i)
    m.descriptor.contract[i] = std::byte(i + 1);
  const auto n = encode_message(buffer, m);
  check(n == 96 + 256 * 40976);
  constexpr std::string_view golden =
      "0000000100000009000000000000000200000000000000010000000000000007"
      "0000000000000080000001010000000000000100000000000102030405060708"
      "090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f200000000000000000";
  constexpr std::string_view digits = "0123456789abcdef";
  check(golden.size() == 192);
  for (std::size_t i = 0; i < 96; ++i) {
    const auto value =
        digits.find(golden[i * 2]) * 16 + digits.find(golden[i * 2 + 1]);
    check(buffer[i] == std::byte(value));
  }
  const auto boundary_command = worker_command_descriptor(m);
  check(std::equal(boundary_command.begin(), boundary_command.begin() + 96,
                   buffer.begin()));
  auto v = decode_message(std::span<const std::byte>(buffer).first(n));
  check(v.descriptor.key == k &&
        std::equal(v.hidden.begin(), v.hidden.end(), hidden.begin()) &&
        std::equal(v.pre_mix.begin(), v.pre_mix.end(), pre.begin()));
  rejects(
      [&] { decode_message(std::span<const std::byte>(buffer).first(n - 1)); });
  buffer[95] = std::byte{1};
  rejects([&] { decode_message(std::span<const std::byte>(buffer).first(n)); });
  buffer[95] = std::byte{0};
  buffer[7] = std::byte{99};
  rejects([&] { decode_message(std::span<const std::byte>(buffer).first(n)); });
  m.descriptor.rows = 257;
  rejects([&] { encode_message(buffer, m); });
  m.descriptor.rows = 1;
  m.descriptor.row_offset = 0xffffffff;
  rejects([&] { encode_message(buffer, m); });
  m.descriptor = {Operation::decode, k, 1, 0, 1, 0, {}};
  m.hidden = std::span(hidden).first(40960);
  m.pre_mix = std::span(pre).first(16);
  m.token = 42;
  m.want = true;
  const auto dn = encode_message(buffer, m);
  check(dn == 96 + 16 + 40976);
  auto d = decode_message(std::span<const std::byte>(buffer).first(dn));
  check(d.token == 42 && d.want);
  buffer[111] = std::byte{1};
  rejects(
      [&] { decode_message(std::span<const std::byte>(buffer).first(dn)); });
  WorkerTransaction overflow;
  auto last = k;
  last.position = 1048576;
  rejects([&] { overflow.begin_prefill(last, 1, {}); });
  // Freeze the bounded TP agreement descriptor independently of tensor bytes.
  Message a;
  a.descriptor = {Operation::prefill_begin, k, 257, 0, 0, 2, {}};
  std::array<CheckpointTarget, 2> cp{{{129, 0}, {385, 2}}};
  a.checkpoints = cp;
  auto peer = a;
  peer.descriptor.key.tp_rank = 1;
  check(worker_commands_agree(a, peer));
  check(worker_command_descriptor(a).size() == 128);
  peer.descriptor.key.tp_rank = 0;
  check(!worker_commands_agree(a, peer));
  peer.descriptor.key.tp_rank = 1;
  auto other = cp;
  other[1].kind = 1;
  peer.checkpoints = other;
  check(!worker_commands_agree(a, peer));
  peer.checkpoints = cp;
  peer.descriptor.key.generation++;
  check(!worker_commands_agree(a, peer));
  auto count = a;
  count.descriptor.checkpoint_count = 32769;
  rejects([&] { encode_message(buffer, count); });
  auto count_n = encode_message(buffer, a);
  check(count_n == 128);
  const auto prefill_command = worker_command_descriptor(a);
  check(std::equal(prefill_command.begin(), prefill_command.begin() + 96,
                   buffer.begin()));
  auto count_view =
      decode_message(std::span<const std::byte>(buffer).first(count_n));
  check(count_view.checkpoint(1).position == 385 &&
        count_view.checkpoint(1).kind == 2);
  buffer[124] = std::byte{1};
  rejects([&] {
    decode_message(std::span<const std::byte>(buffer).first(count_n));
  });
  WorkerTransaction draw_ok;
  draw_ok.decode(k);
  draw_ok.completed();
  auto done = k;
  done.position++;
  draw_ok.control(Operation::draw, done);
  draw_ok.completed();
  rejects([&] { draw_ok.control(Operation::draw, done); });
  WorkerTransaction draw_none;
  rejects([&] { draw_none.control(Operation::draw, k); });
  WorkerTransaction draw_wrong;
  draw_wrong.decode(k);
  draw_wrong.completed();
  rejects([&] { draw_wrong.control(Operation::draw, k); });
  WorkerTransaction generation;
  generation.seed_bank(2, 7, 128, 1048576);
  generation.decode(k);
  generation.completed();
  auto next = k;
  next.transaction++;
  rejects([&] { generation.decode(next); });
  WorkerTransaction monotonic;
  monotonic.decode(k);
  monotonic.completed();
  auto replay = k;
  replay.position++;
  rejects([&] { monotonic.decode(replay); });
  WorkerTransaction stop;
  stop.close();
  rejects([&] { stop.decode(k); });
  Message fork_message;
  fork_message.descriptor.operation = Operation::fork;
  fork_message.descriptor.key = k;
  fork_message.mutation = {Operation::fork, k, 1, 64, 0, false};
  const auto fn = encode_message(buffer, fork_message);
  const auto fv = decode_message(std::span<const std::byte>(buffer).first(fn));
  check(fn == 128 && fv.mutation.source_slot == 1 &&
        fv.mutation.checkpoint_position == 64);
  std::cout << "pipeline protocol: PASS\n";
}
