#include "options.hpp"
#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mirage::experiments::full_target_runtime {
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::invalid_argument(message);
}
std::uint64_t number(std::string_view text) {
  require(!text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; }),
          "numeric controls require unsigned decimal digits");
  std::uint64_t value{};
  const auto [end, status] = std::from_chars(text.data(), text.data() + text.size(), value);
  require(status == std::errc{} && end == text.data() + text.size(), "numeric control is out of range");
  return value;
}
std::vector<std::int64_t> ids(std::string_view text, bool allow_empty) {
  std::vector<std::int64_t> out;
  if (allow_empty && text.empty()) return out;
  for (;;) {
    const auto comma = text.find(',');
    const auto value = number(text.substr(0, comma));
    require(value <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), "token ID exceeds I64");
    out.push_back(static_cast<std::int64_t>(value));
    if (comma == std::string_view::npos) break;
    text.remove_prefix(comma + 1);
  }
  return out;
}
}  // namespace
Options parse_options(std::span<const std::string_view> argv) {
  require(argv.size() >= 8 && argv.size() <= 20 && argv.size() % 2 == 0, "native token driver argument count differs");
  constexpr std::size_t byte_cap = 64 * 1024;
  std::size_t bytes{};
  for (const auto value : argv) {
    require(value.size() <= byte_cap - bytes && value.find('\0') == std::string_view::npos,
            "native token driver controls exceed their bound or contain NUL");
    bytes += value.size();
  }
  for (std::size_t i = 0; i < 4; ++i)
    require(!argv[i].empty() && !argv[i].starts_with("--"), "native Package/backend path is missing");
  Options out;
  out.activation = argv[0]; out.routed_root = argv[1]; out.shared_w13_root = argv[2]; out.shared_w2_root = argv[3];
  bool prompt_seen = false, budget_seen = false, eos_seen = false, reset_seen = false;
  bool text_seen = false, assets_seen = false, pin_seen = false;
  TextControls text;
  for (std::size_t i = 4; i < argv.size(); i += 2) {
    const auto key = argv[i], value = argv[i + 1];
    if (key == "--prompt-ids") {
      require(!prompt_seen, "duplicate Prompt control"); prompt_seen = true;
      out.prompt_ids = ids(value, false);
    } else if (key == "--prompt-text") {
      require(!text_seen && !value.empty(), "duplicate or empty raw text Prompt"); text_seen = true;
      text.prompt = value;
    } else if (key == "--text-assets") {
      require(!assets_seen && !value.empty() && !value.starts_with("--"), "duplicate or missing text assets");
      assets_seen = true; text.assets = value;
    } else if (key == "--text-metadata-sha256") {
      require(!pin_seen && value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string_view::npos,
              "text assets require one trusted lowercase SHA-256");
      pin_seen = true; text.metadata_sha256 = value;
    } else if (key == "--eos-ids") {
      require(!eos_seen, "duplicate EOS control"); eos_seen = true;
      out.eos_ids = ids(value, true);
      auto unique = out.eos_ids;
      std::sort(unique.begin(), unique.end());
      require(std::adjacent_find(unique.begin(), unique.end()) == unique.end(), "duplicate EOS ID");
    } else if (key == "--max-new-tokens") {
      require(!budget_seen, "duplicate token budget"); budget_seen = true;
      const auto n = number(value);
      require(n != 0 && n <= std::numeric_limits<std::size_t>::max(), "max_new_tokens must fit nonzero size_t");
      out.max_new_tokens = static_cast<std::size_t>(n);
    } else if (key == "--reset-replays") {
      require(!reset_seen, "duplicate reset budget"); reset_seen = true;
      const auto n = number(value);
      // Private host-report/trial budget, NOT the model's position capacity.
      require(n <= 32, "reset replays exceed this bounded bring-up command");
      out.reset_replays = static_cast<std::size_t>(n);
    } else if (key == "--capture-dir") {
      require(!out.capture_dir && !value.empty() && !value.starts_with("--"),
              "capture requires one new output directory");
      out.capture_dir = std::filesystem::path(value);
    } else if (key == "--activation-sha256") {
      require(!out.activation_sha256 && value.size() == 64 &&
              value.find_first_not_of("0123456789abcdef") == std::string_view::npos &&
              value.find_first_not_of('0') != std::string_view::npos,
              "Activation requires one trusted nonzero lowercase SHA-256");
      out.activation_sha256 = std::string(value);
    } else throw std::invalid_argument("unknown native token driver control");
  }
  require(prompt_seen != text_seen && budget_seen, "exactly one Prompt mode and max_new_tokens are required");
  if (text_seen) {
    require(assets_seen && pin_seen && !eos_seen, "text mode requires pinned assets and their unmodified EOS set");
    out.text = std::move(text);
  } else require(!assets_seen && !pin_seen, "text assets are only valid with a raw text Prompt");
  return out;
}
}  // namespace mirage::experiments::full_target_runtime
