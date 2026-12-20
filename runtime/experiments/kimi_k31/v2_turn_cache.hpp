#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace mirage::k31::v2 {

// Worker-local transient images, separate from graph and NVMe storage.
// Own at most 896 MiB of page-rounded mappings, including swap staging.
// A step can reuse one fully consumed source chunk. All other pages return to the OS.
// Rejected admissions are misses and never shorten a prompt.
class TurnCache {
  // A general-purpose heap may keep freed chunks after take() or drop().
  struct Unmap {
    size_t bytes;
    void operator()(uint8_t* p) const noexcept { ::munmap(p, bytes); }
  };
  struct Chunk {
    std::unique_ptr<uint8_t[], Unmap> data{nullptr, Unmap{0}};
    size_t size = 0;
  };
  struct Entry {
    std::vector<Chunk> chunks;
    std::string key;
    size_t bytes = 0;
  };
  std::array<Entry, 2> entries;
  size_t live_bytes_ = 0;
  size_t peak_bytes_ = 0;

  Chunk alloc_chunk(size_t sz) {
    static const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    if (!sz || sz > budget || page == 0 || page > kChunkBytes) return {};
    const size_t mapped = (sz + page - 1) / page * page;
    if (mapped > budget - live_bytes_) return {};
    void* p = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED) return {};
    live_bytes_ += mapped;
    peak_bytes_ = std::max(peak_bytes_, live_bytes_);
    return {{static_cast<uint8_t*>(p), Unmap{mapped}}, sz};
  }

  void free_chunk(Chunk& c) {
    if (c.data) {
      live_bytes_ -= c.data.get_deleter().bytes;
      c.data.reset();
      c.size = 0;
    }
  }

  void clear_entry(Entry& e) {
    for (auto& c : e.chunks) free_chunk(c);
    e.chunks.clear();
    e.key.clear();
    e.bytes = 0;
  }

 public:
  static constexpr size_t budget = 896ull << 20;
  static constexpr size_t reserve = 8ull << 30;
  static constexpr size_t kChunkBytes = 4ull << 20;

  ~TurnCache() {
    clear_entry(entries[0]);
    clear_entry(entries[1]);
  }

  bool has(size_t slot, const std::string& key, size_t bytes) const {
    const auto& e = entries.at(slot);
    return !e.chunks.empty() && e.bytes == bytes && e.key == key;
  }

  void drop(size_t slot) { clear_entry(entries.at(slot)); }

  size_t total_bytes() const { return entries[0].bytes + entries[1].bytes; }
  size_t live_bytes() const { return live_bytes_; }
  size_t peak_bytes() const { return peak_bytes_; }

  template <typename CopyChunk>
  bool put_chunked(size_t slot, const std::string& key, size_t bytes, size_t available, CopyChunk copy) {
    auto& e = entries.at(slot);
    const size_t old = e.bytes;
    clear_entry(e);
    const size_t other = entries[1 - slot].bytes;
    if (!bytes || bytes > budget - other ||
        available < reserve || bytes > available - reserve + old) return false;
    Entry next;
    next.key = key;
    next.bytes = bytes;
    size_t off = 0;
    while (off < bytes) {
      const size_t len = std::min(kChunkBytes, bytes - off);
      Chunk ch = alloc_chunk(len);
      if (!ch.data || !copy(ch.data.get(), off, len)) {
        free_chunk(ch);
        clear_entry(next);
        return false;
      }
      next.chunks.push_back(std::move(ch));
      off += len;
    }
    e = std::move(next);
    return true;
  }

  template <typename CopyChunk>
  bool take_chunked(size_t slot, const std::string& key, size_t bytes, CopyChunk copy) {
    if (!has(slot, key, bytes)) return false;
    auto& e = entries.at(slot);
    size_t off = 0;
    bool ok = true;
    for (auto& ch : e.chunks) {
      if (ok && !copy(ch.data.get(), off, ch.size)) ok = false;
      off += ch.size;
      free_chunk(ch);
    }
    e.chunks.clear();
    e.key.clear();
    e.bytes = 0;
    return ok;
  }

  // Legacy single-buffer wrappers (for tests or <= kChunkBytes payloads).
  template <typename Copy>
  bool put(size_t slot, const std::string& key, size_t bytes, size_t available, Copy copy) {
    auto& e = entries.at(slot);
    const size_t old = e.bytes;
    clear_entry(e);
    const size_t other = entries[1 - slot].bytes;
    if (!bytes || bytes > budget - other ||
        available < reserve || bytes > available - reserve + old) return false;
    Chunk ch = alloc_chunk(bytes);
    if (!ch.data || !copy(ch.data.get())) {
      free_chunk(ch);
      return false;
    }
    e.chunks.push_back(std::move(ch));
    e.key = key;
    e.bytes = bytes;
    return true;
  }

  template <typename Copy>
  bool take(size_t slot, const std::string& key, size_t bytes, Copy copy) {
    if (!has(slot, key, bytes) || entries.at(slot).chunks.size() != 1) return false;
    auto& e = entries.at(slot);
    const bool ok = copy(e.chunks[0].data.get());
    clear_entry(e);
    return ok;
  }

  // Probe all ranks before any of them consumes its only copy of load_slot.
  // Repeat this check at execution time since MemAvailable can change.
  bool can_swap(size_t save_slot, size_t save_bytes, size_t load_slot,
                const std::string& load_key, size_t load_bytes, size_t available,
                const std::vector<std::pair<size_t, size_t>>& tensor_shapes) const {
    if (save_slot == load_slot || save_slot >= 2 || load_slot >= 2) return false;
    if (!save_bytes || !has(load_slot, load_key, load_bytes)) return false;
    size_t sum_save = 0, sum_load = 0;
    for (const auto& [s, l] : tensor_shapes) {
      sum_save += s;
      sum_load += l;
    }
    if (sum_save != save_bytes || sum_load != load_bytes) return false;

    const size_t stage_cap = std::min(kChunkBytes, std::max(save_bytes, load_bytes));
    size_t cur_w = 0, cur_r = 0, max_net = load_bytes;
    for (const auto& [s_total, l_total] : tensor_shapes) {
      const size_t span = std::max(s_total, l_total);
      for (size_t off = 0; off < span; off += stage_cap) {
        const size_t s_len = (off < s_total) ? std::min(stage_cap, s_total - off) : 0;
        const size_t l_len = (off < l_total) ? std::min(stage_cap, l_total - off) : 0;
        cur_r += l_len;
        cur_w += s_len;
        if (load_bytes - cur_r + cur_w > max_net) max_net = load_bytes - cur_r + cur_w;
      }
    }
    // Two partial chunks plus the two staging buffers. alloc_chunk also
    // checks the page-rounded allocation directly against the cache budget.
    const size_t peak_need = max_net + 4 * stage_cap;
    const size_t old_save = entries[save_slot].bytes;
    const size_t extra_over_load = (peak_need > load_bytes) ? (peak_need - load_bytes) : 0;
    return peak_need <= budget && available >= reserve && extra_over_load <= available - reserve + old_save;
  }

  template <typename StepFn>
  bool swap(size_t save_slot, const std::string& save_key, size_t save_bytes,
            size_t load_slot, const std::string& load_key, size_t load_bytes,
            size_t available, const std::vector<std::pair<size_t, size_t>>& tensor_shapes,
            StepFn step) {
    if (!can_swap(save_slot, save_bytes, load_slot, load_key, load_bytes, available, tensor_shapes))
      return false;
    const size_t stage_cap = std::min(kChunkBytes, std::max(save_bytes, load_bytes));
    clear_entry(entries[save_slot]);
    Chunk stage_save = alloc_chunk(stage_cap);
    Chunk stage_load = alloc_chunk(stage_cap);
    if (!stage_save.data || !stage_load.data) {
      free_chunk(stage_save);
      free_chunk(stage_load);
      return false;
    }

    auto& src = entries[load_slot];
    Entry dst;
    dst.key = save_key;
    dst.bytes = save_bytes;

    size_t src_idx = 0, src_off = 0;
    size_t dst_rem = save_bytes;
    size_t dst_tail_fill = 0;

    // Hand a finished mapping directly to the next outgoing chunk. It
    // remains charged while we own it, including on every error path.
    Chunk reusable;
    auto cleanup = [&]() {
      free_chunk(reusable);
      free_chunk(stage_save);
      free_chunk(stage_load);
      clear_entry(dst);
      clear_entry(src);
    };

    auto pull_src = [&](uint8_t* out, size_t len) -> bool {
      size_t done = 0;
      while (done < len) {
        if (src_idx >= src.chunks.size()) return false;
        auto& ch = src.chunks[src_idx];
        const size_t take_n = std::min(len - done, ch.size - src_off);
        std::memcpy(out + done, ch.data.get() + src_off, take_n);
        done += take_n;
        src_off += take_n;
        if (src_off == ch.size) {
          if (!reusable.data && ch.size == kChunkBytes)
            reusable = std::move(ch);
          else
            free_chunk(ch);
          ++src_idx;
          src_off = 0;
        }
      }
      return true;
    };

    auto push_dst = [&](const uint8_t* in, size_t len) -> bool {
      size_t done = 0;
      while (done < len) {
        if (dst.chunks.empty() || dst_tail_fill == dst.chunks.back().size) {
          const size_t need = std::min(kChunkBytes, dst_rem);
          if (reusable.data && reusable.size != need) free_chunk(reusable);
          Chunk ch = reusable.data ? std::move(reusable) : alloc_chunk(need);
          if (!ch.data) return false;
          dst.chunks.push_back(std::move(ch));
          dst_tail_fill = 0;
        }
        auto& ch = dst.chunks.back();
        const size_t put_n = std::min(len - done, ch.size - dst_tail_fill);
        std::memcpy(ch.data.get() + dst_tail_fill, in + done, put_n);
        done += put_n;
        dst_tail_fill += put_n;
        dst_rem -= put_n;
      }
      return true;
    };

    for (size_t tid = 0; tid < tensor_shapes.size(); ++tid) {
      const size_t s_total = tensor_shapes[tid].first;
      const size_t l_total = tensor_shapes[tid].second;
      const size_t span = std::max(s_total, l_total);
      for (size_t off = 0; off < span; off += stage_cap) {
        const size_t s_len = (off < s_total) ? std::min(stage_cap, s_total - off) : 0;
        const size_t l_len = (off < l_total) ? std::min(stage_cap, l_total - off) : 0;
        if (l_len > 0 && !pull_src(stage_load.data.get(), l_len)) {
          cleanup();
          return false;
        }
        if (!step(tid, off, stage_save.data.get(), s_len,
                  l_len ? stage_load.data.get() : nullptr, l_len)) {
          cleanup();
          return false;
        }
        if (s_len > 0 && !push_dst(stage_save.data.get(), s_len)) {
          cleanup();
          return false;
        }
        free_chunk(reusable);
      }
    }

    free_chunk(stage_save);
    free_chunk(stage_load);
    clear_entry(src);
    entries[save_slot] = std::move(dst);
    return true;
  }
};

}  // namespace mirage::k31::v2
