#pragma once
#include "batch.cuh"
#include "mirage/backends/glm53_flash/media_core.h"
#include <cstdlib>
#include <cerrno>
#include <system_error>

namespace mirage::k31 {
namespace {
// A prefix file contains only model state for an exact tool/system prefix.
// Loading a failed file is a miss on the whole pipeline. There is never a
// partially verified generation. Network credentials and token IDs stay out.
struct PrefixFile {
  std::string file, header;
  explicit PrefixFile(std::string root, int slot, int start, int end, int n, bool speculative,
                      const std::string& key) {
    if (slot < 0 || slot > 1 || n < 1024 || n > 32768 || key.size() != 64 ||
        key.find_first_not_of("0123456789abcdef") != std::string::npos)
      throw std::invalid_argument("bad prefix request");
    file = root + "/prefix-" + std::to_string(slot) + ".bin";
    header = "K31-P1 " + std::to_string(start) + " " + std::to_string(end) + " " + std::to_string(n) + " " +
             (speculative ? "1 " : "0 ") + key + "\n";
  }
  bool match() const {
    std::ifstream in(file, std::ios::binary);
    std::string h(header.size(), '\0');
    return in.read(h.data(), h.size()) && h == header;
  }
  bool transfer(bool save, std::vector<Block>& stack, Draft* draft, int n) const {
    // Work in bounded slabs, independent of context length. Write a new
    // inode before replacing the old cache. Corruption is detected on load.
    const std::string temp = file + ".tmp";
    const std::string& path = save ? temp : file;
    int fd =
        ::open(path.c_str(), (save ? O_WRONLY | O_CREAT | O_TRUNC : O_RDONLY) | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0)
      return false;
    std::vector<uint8_t> buffer(4u << 20);
    glm53_media::Sha256 sha;
    auto io = [&](uint8_t* p, size_t bytes) {
      while (bytes > 0) {
        ssize_t moved;
        if (save)
          moved = ::write(fd, p, bytes);
        else
          moved = ::read(fd, p, bytes);
        if (moved < 0 && errno == EINTR)
          continue;
        if (moved <= 0)
          return false;
        p += moved;
        bytes -= moved;
      }
      return true;
    };
    auto tensor = [&](void* base, size_t bytes) {
      auto* ptr = static_cast<uint8_t*>(base);
      while (bytes > 0) {
        auto take = std::min(bytes, buffer.size());
        if (save)
          checked(cudaMemcpy(buffer.data(), ptr, take, cudaMemcpyDeviceToHost));
        if (!io(buffer.data(), take))
          return false;
        sha.update(buffer.data(), take);
        if (!save)
          checked(cudaMemcpy(ptr, buffer.data(), take, cudaMemcpyHostToDevice));
        bytes -= take;
        ptr += take;
      }
      return true;
    };
    std::string h = header;
    bool ok = io(reinterpret_cast<uint8_t*>(h.data()), h.size()) && h == header;
    sha.update(header.data(), header.size());
    for (auto& layer : stack) {
      if (!ok)
        break;
      if (layer.kda)
        ok = tensor(layer.kda->state, layer.kda->state_bytes());
      else
        ok = tensor(layer.dsa->kv, size_t(n) * kv_width * sizeof(BF)) &&
             tensor(layer.dsa->index, size_t(n) * index_dim * sizeof(BF));
    }
    if (ok && draft)
      ok = tensor(draft->ring, Draft::ring_size * sizeof(BF));
    auto expected = sha.finish(), digest = expected;
    ok = ok && io(digest.data(), digest.size()) && digest == expected;
    if (ok && save)
      ok = ::fdatasync(fd) == 0;
    if (!save && ok) {
      uint8_t extra;
      ok = ::read(fd, &extra, 1) == 0;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ok = (::close(fd) == 0) && ok;
    if (save) {
      if (ok)
        ok = ::rename(temp.c_str(), file.c_str()) == 0;
      if (!ok)
        ::unlink(temp.c_str());
    }
    return ok;
  }
};
} // namespace
} // namespace mirage::k31
