#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::experiments::full_target_runtime {
struct TextControls {
  std::filesystem::path assets;
  std::string metadata_sha256, prompt;
};
struct Options {
  std::filesystem::path activation, routed_root, shared_w13_root, shared_w2_root;
  std::vector<std::int64_t> prompt_ids, eos_ids;
  std::size_t max_new_tokens{}, reset_replays{};
  std::optional<TextControls> text;
  // Experiment-only readback destination; never an input tensor/reference.
  std::optional<std::filesystem::path> capture_dir;
  // Main-approved identity for a new finite-budget Activation, not a new Plan.
  std::optional<std::string> activation_sha256;
};
// argv excludes argv[0]. Four Package/backend paths, explicit Prompt/new-token
// budget, optional EOS CSV (empty means no EOS stop) and bounded reset replays.
// Optional text mode takes authenticated Build assets, never source checkpoint
// or model config. Parsing does not open assets or invoke a tokenizer.
Options parse_options(std::span<const std::string_view> argv);
inline constexpr std::string_view usage =
    "full_target_native ACTIVATION ROUTED_AOT_ROOT SHARED_W13_AOT_ROOT SHARED_W2_AOT_ROOT "
    "(--prompt-ids ID,ID [--eos-ids ID,ID] | --prompt-text TEXT "
    "--text-assets DIR --text-metadata-sha256 SHA) --max-new-tokens N [--reset-replays N] "
    "[--capture-dir NEW_DIRECTORY] [--activation-sha256 SHA]";
}  // namespace mirage::experiments::full_target_runtime
