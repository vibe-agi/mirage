#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace mirage::experiments::full_target_runtime {

// Private raw-completion host text bridge, not a Model/Kernel ABI or chat
// template. The caller supplies an independently trusted Build metadata SHA.
// Only fixed metadata.json/tokenizer.json children are opened; their admitted
// bytes are authenticated by the native C ABI. No source config/checkpoint is
// read. Asset FDs and temporary bytes are retired during construction.
class TextInput {
 public:
  TextInput(const std::filesystem::path& build_assets,
            std::string_view trusted_metadata_sha256,
            std::string_view raw_utf8_prompt);
  ~TextInput() noexcept;
  TextInput(const TextInput&) = delete;
  TextInput& operator=(const TextInput&) = delete;
  TextInput(TextInput&&) = delete;
  TextInput& operator=(TextInput&&) = delete;

  // Borrowed immutable IDs live until this object is destroyed. Encoding never
  // inserts special tokens. EOS comes from authenticated Build metadata.
  std::span<const std::int64_t> prompt_ids() const noexcept;
  std::span<const std::int64_t> eos_ids() const noexcept;

  // Decode the complete generated prefix, not individual token fragments.
  // Display skips true special tokens, but does not change generated IDs/EOS.
  // Unknown/padded IDs and invalid integer conversions are errors, not text.
  std::string decode(std::span<const std::int64_t> generated_ids) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mirage::experiments::full_target_runtime
