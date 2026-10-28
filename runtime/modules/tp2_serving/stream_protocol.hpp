// The device side of the stream-ordered co-located collective (module S4 of
// docs/plans/2026-10-27-optimization-round.md; MIRAGE_V41_COLLECTIVE=stream;
// socket_collective.hpp owns the collective, shm_collective.hpp the segments).
// Pure C++20 with __host__ __device__ element code: the CUDA kernels
// (stream_collective.cu) and the host emulation of the CPU tests
// (stream_emulation.hpp) run the SAME admission check and the SAME
// consume loop, so the tests exercise the code that ships.
//
// A round on every rank's stream, enqueued without any host wait:
//   1. reuse:   wait until every co-located rank consumed this slot's previous
//               round (consumed_q[s] >= round - slots), so the slot is free;
//   2. publish: kernel: this rank's part -> its own segment's slot table at
//               rank x part, and the round's record (shape + round) next to it;
//   3. signal:  arrived_own[s] = round (a stream write with a system barrier);
//   4. wait:    every co-located peer's arrived_q[s] >= round, and (several
//               hosts) the host leader's remote[s] >= round (its proxy thread
//               wrote the other hosts' parts into the leader's slot);
//   5. consume: kernel: refuses (__trap) unless no co-located abort word is
//               set and every part's record names exactly this round's shape;
//               then the R4 fold (r4_fold.hpp's element functions, the same
//               ones r4_fold.cu runs, in rank order) or the exact copies of a
//               gather / broadcast, straight from the parts' slots;
//   6. release: consumed_own[s] = round.
// The waits are GPU front-end semaphore acquires (cuStreamWaitValue32): they
// occupy no SM, so the co-located process's context runs while this one
// waits. They cannot time out or be cancelled on the device, so failure
// RELEASES them: the failing side sets its abort word first, then writes a
// release value ahead of every pending round into every awaited word; the
// released consume kernel sees the abort word and traps (a sticky context
// error), so a released stream never produces output.
#pragma once

#include "r4_fold.hpp"

#include <cstddef>
#include <cstdint>

namespace mirage::tp2_serving {

// Ring depth and per-rank bytes of one slot: a call of more bytes per rank
// runs as several rounds (the fold is elementwise, so the chunking never
// changes a bit). 16 x 4 x 1 MiB = 64 MiB per segment, S2's segment size.
// The header page plus the extra region are 64 KiB, so the segment (and every
// slot table) stays page-aligned on a 64 KiB-page kernel too: the device
// registration of the whole segment must not be refused for its size.
inline constexpr std::uint32_t stream_slots = 16;
inline constexpr std::size_t stream_chunk_bytes = std::size_t{1} << 20;
inline constexpr std::uint32_t stream_extra_bytes = 61440;
inline constexpr std::uint32_t stream_max_world = 8;
// A release value is this far ahead of the newest round anyone issued (the
// waits compare cyclically: (int32)(word - round) >= 0).
inline constexpr std::uint32_t stream_release_lead = 1U << 30;

// The call kinds (BasicSocketCollective::Kind's values).
enum class StreamOp : std::uint32_t { sum_fp32 = 1, sum_bf16 = 2, gather_fp32 = 3, broadcast = 4 };

// One round's identity as a part's owner published it (its publish kernel)
// or, for the parts of other hosts, as the host leader's proxy received it.
struct alignas(64) StreamRecord {
  std::uint32_t round{};
  std::uint32_t kind{};
  std::uint32_t root{};
  std::uint32_t element{};
  std::uint64_t sequence{};  // the call
  std::uint64_t count{};     // the call's elements (bytes for a broadcast)
  std::uint64_t offset{};    // this round's first element
  std::uint64_t n{};         // this round's elements
  std::uint64_t publish_ns{};  // device clock at publish (stats; not compared)
  std::uint64_t reserved{};
};
static_assert(sizeof(StreamRecord) == 64);

// The extra region of every segment (ShmLayout::extra). Words are 32-bit
// round numbers; the owner's stream writes arrived/consumed, the leader's
// proxy writes remote; any rank may write release values on failure.
struct StreamHeader {
  alignas(64) std::uint32_t arrived[stream_slots];
  alignas(64) std::uint32_t consumed[stream_slots];
  alignas(64) std::uint32_t remote[stream_slots];
  // Device-written statistics of this rank's consume kernels (thread 0 of
  // block 0 of each): rounds and the summed device wait (consume start minus
  // this rank's publish) in ns.
  alignas(64) unsigned long long stats_rounds;
  unsigned long long stats_wait_ns;
  // The owner's newest enqueued round (its host thread; relaxed): a failing
  // rank's release value is computed ahead of every co-located rank's.
  alignas(64) std::uint32_t issued;
  alignas(64) StreamRecord record[stream_slots];         // the owner's part of slot s
  alignas(64) StreamRecord remote_record[stream_slots];  // leader: the other hosts' parts of slot s
};
static_assert(sizeof(StreamHeader) <= stream_extra_bytes);

// Up to 16 GEQ waits of one stream position (reuse or arrival), plus the
// abort words a spinning wait kernel checks (MIRAGE_V41_STREAM_WAIT=kernel;
// the front-end waits cannot read them and are released instead).
struct StreamWaits {
  static constexpr std::uint32_t max = 16;
  std::uint32_t* word[max]{};  // device addresses
  std::uint32_t value[max]{};
  std::uint32_t count{};
  const std::uint32_t* abort[stream_max_world]{};
  std::uint32_t aborts{};
};

struct StreamPublish {
  std::byte* slot{};          // own segment, slot table + rank x part (device address)
  const std::byte* input{};   // this rank's part (nullptr: nothing to copy, e.g. a broadcast's non-root)
  std::uint64_t bytes{};
  StreamRecord* record{};     // own segment's record[s] (device address)
  StreamRecord value{};       // written with publish_ns = the device clock
};

struct StreamConsume {
  const std::byte* part[stream_max_world]{};            // part q of this round (device addresses)
  const StreamRecord* record[stream_max_world]{};       // the record that vouches for part q
  const std::uint32_t* abort[stream_max_world]{};       // every co-located segment's abort word
  std::uint32_t world{};
  std::uint32_t aborts{};
  StreamRecord expect{};
  // sum: output + offset x element; gather: output + offset floats (part q
  // goes to + q x gather_count); broadcast: output + offset bytes.
  std::byte* output{};
  std::uint64_t gather_count{};
  unsigned long long* stats{};       // own StreamHeader::stats_rounds (stats_wait_ns follows), or null
  const StreamRecord* own{};         // own record[s] (its publish_ns), or null
};

// ---- Element code (host and device) -----------------------------------------
// Loads of words other processes (or other contexts' streams) write: never
// served from a stale cache (relaxed, system scope on the device).
template <class T>
[[nodiscard]] MIRAGE_TP2_HD inline T stream_load(const T* address) noexcept {
  return *static_cast<const volatile T*>(address);
}

[[nodiscard]] MIRAGE_TP2_HD inline bool stream_reached(std::uint32_t word, std::uint32_t round) noexcept {
  return static_cast<std::int32_t>(word - round) >= 0;
}

// The record vouches for the round the consumer expects (every field but the
// device clock).
[[nodiscard]] MIRAGE_TP2_HD inline bool stream_record_matches(const StreamRecord* record,
                                                              const StreamRecord& expect) noexcept {
  return stream_load(&record->round) == expect.round && stream_load(&record->kind) == expect.kind &&
         stream_load(&record->root) == expect.root && stream_load(&record->element) == expect.element &&
         stream_load(&record->sequence) == expect.sequence && stream_load(&record->count) == expect.count &&
         stream_load(&record->offset) == expect.offset && stream_load(&record->n) == expect.n;
}

// The consume kernel's admission: no co-located rank failed, and every part
// is this round's with this shape. False: the kernel traps (never output).
[[nodiscard]] MIRAGE_TP2_HD inline bool stream_round_admitted(const StreamConsume& c) noexcept {
  if (c.world < 2 || c.world > stream_max_world) return false;
  for (std::uint32_t a = 0; a < c.aborts; ++a)
    if (stream_load(c.abort[a]) != 0) return false;
  for (std::uint32_t q = 0; q < c.world; ++q)
    if (c.record[q] == nullptr || !stream_record_matches(c.record[q], c.expect)) return false;
  return true;
}

// Element i of the round (i < expect.n): the R4 fold in rank order with
// r4_fold.hpp's element functions (the values gathered into a dense array, so
// r4_element_* runs with stride 1 exactly as on the [world][n] staging), or
// the exact copies (32-bit words for a gather, bytes for a broadcast).
MIRAGE_TP2_HD inline void stream_consume_element(const StreamConsume& c, std::uint64_t i) noexcept {
  switch (static_cast<StreamOp>(c.expect.kind)) {
    case StreamOp::sum_fp32: {
      float values[stream_max_world]{};
      for (std::uint32_t q = 0; q < c.world; ++q) values[q] = stream_load(reinterpret_cast<const float*>(c.part[q]) + i);
      reinterpret_cast<float*>(c.output)[i] = r4_element_fp32(values, 1, c.world);
      break;
    }
    case StreamOp::sum_bf16: {
      std::uint16_t values[stream_max_world]{};
      for (std::uint32_t q = 0; q < c.world; ++q)
        values[q] = stream_load(reinterpret_cast<const std::uint16_t*>(c.part[q]) + i);
      reinterpret_cast<std::uint16_t*>(c.output)[i] = r4_element_bf16(values, 1, c.world);
      break;
    }
    case StreamOp::gather_fp32:
      for (std::uint32_t q = 0; q < c.world; ++q)
        reinterpret_cast<std::uint32_t*>(c.output)[q * c.gather_count + i] =
            stream_load(reinterpret_cast<const std::uint32_t*>(c.part[q]) + i);
      break;
    case StreamOp::broadcast:
      reinterpret_cast<unsigned char*>(c.output)[i] =
          stream_load(reinterpret_cast<const unsigned char*>(c.part[c.expect.root]) + i);
      break;
  }
}

// The function-pointer seam (like ReductionDevice): the CUDA implementation
// (stream_collective.cu, cuda_stream_device()) and the host emulation of the
// CPU tests. `stream` is the caller's stream (CUstream / the emulated one).
struct StreamDevice final {
  // Makes [host, host + bytes) reachable from the device; *device = its
  // device address (false: refused, the stream mode cannot run).
  bool (*map)(void* host, std::size_t bytes, void** device) noexcept{};
  void (*unmap)(void* host) noexcept{};
  bool (*wait)(void* stream, const StreamWaits& waits) noexcept{};
  bool (*write)(void* stream, std::uint32_t* word, std::uint32_t value) noexcept{};
  bool (*publish)(void* stream, const StreamPublish& publish) noexcept{};
  bool (*consume)(void* stream, const StreamConsume& consume) noexcept{};
  bool (*capturing)(void* stream) noexcept{};
  const char* name{};  // "memop", "kernel" or "host"
  [[nodiscard]] bool complete() const noexcept {
    return map && unmap && wait && write && publish && consume && capturing && name;
  }
};

// The CUDA implementation (stream_collective.cu, library
// mirage_tp2_stream_cuda): waits as cuStreamBatchMemOp GEQ waits (default)
// or, with MIRAGE_V41_STREAM_WAIT=kernel, a one-thread spinning kernel that
// also reads the abort words and times out on the device clock
// (MIRAGE_V41_STREAM_SPIN_TIMEOUT_S, default 300) by trapping. Throws on a
// malformed switch.
[[nodiscard]] const StreamDevice& cuda_stream_device();

}  // namespace mirage::tp2_serving
