// Retained-descriptor snapshot of the small documents an admission reads
// (shared by the pair target and the TP group target admissions).
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mirage::experiments::deepseek_v41::serve {
namespace read_set_detail {
inline void read_set_require(bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}
}  // namespace read_set_detail

// Native admission hashes and parses one cached byte snapshot per ordinary
// document. Descriptors remain open through the final callback boundary, so a
// replaced pathname cannot reuse its inode and in-place writes change the
// retained size/mtime/ctime identity even when their JSON is later restored.
class NativeReadSet final {

 public:
  const std::string& bytes(const std::filesystem::path& path) {
    auto& entry=observe(path);
    if (!entry.bytes) {
      std::string payload(static_cast<std::size_t>(entry.identity.st_size),'\0');
      std::size_t offset=0;
      while (offset<payload.size()) {
        const auto count=::pread(entry.fd,payload.data()+offset,
          std::min<std::size_t>(payload.size()-offset,64*1024),static_cast<off_t>(offset));
        if (count<0 && errno==EINTR) continue;
        read_set_detail::read_set_require(count>0,"native document changed or failed during read");
        offset+=static_cast<std::size_t>(count);
      }
      verify_entry(entry);
      entry.bytes=std::move(payload);
    }
    return *entry.bytes;
  }
  std::uint64_t size(const std::filesystem::path& path) { return static_cast<std::uint64_t>(observe(path).identity.st_size); }
  void verify() const { for (const auto& [path,entry]:entries_) { static_cast<void>(path); verify_entry(*entry); } }
 private:
  struct Entry final {
    std::filesystem::path path;
    int fd{-1};
    struct stat identity{};
    std::optional<std::string> bytes;
    ~Entry() { if (fd>=0) ::close(fd); }
  };
  static bool same_identity(const struct stat& a,const struct stat& b) {
#if defined(__APPLE__)
    const bool timestamps=a.st_mtimespec.tv_sec==b.st_mtimespec.tv_sec && a.st_mtimespec.tv_nsec==b.st_mtimespec.tv_nsec &&
      a.st_ctimespec.tv_sec==b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec==b.st_ctimespec.tv_nsec;
#else
    const bool timestamps=a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec==b.st_mtim.tv_nsec &&
      a.st_ctim.tv_sec==b.st_ctim.tv_sec && a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
#endif
    return S_ISREG(b.st_mode) && a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_size==b.st_size &&
      a.st_mode==b.st_mode && a.st_nlink==b.st_nlink && timestamps;
  }
  static void verify_entry(const Entry& entry) {
    struct stat descriptor{},pathname{};
    read_set_detail::read_set_require(::fstat(entry.fd,&descriptor)==0 && ::lstat(entry.path.c_str(),&pathname)==0 &&
      same_identity(entry.identity,descriptor) && same_identity(entry.identity,pathname),
      "native consumed file identity changed during admission");
  }
  Entry& observe(const std::filesystem::path& path) {
    const auto key=std::filesystem::absolute(path); // Preserve kernel path semantics through any parent symlinks.
    if (const auto found=entries_.find(key);found!=entries_.end()) { verify_entry(*found->second); return *found->second; }
    auto entry=std::make_unique<Entry>(); entry->path=key;
    entry->fd=::open(key.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    read_set_detail::read_set_require(entry->fd>=0 && ::fstat(entry->fd,&entry->identity)==0 && S_ISREG(entry->identity.st_mode) && entry->identity.st_size>=0,
      "native consumed file must be ordinary and readable");
    verify_entry(*entry);
    auto* result=entry.get(); entries_.emplace(key,std::move(entry)); return *result;
  }
  std::map<std::filesystem::path,std::unique_ptr<Entry>> entries_;
};

}  // namespace mirage::experiments::deepseek_v41::serve
