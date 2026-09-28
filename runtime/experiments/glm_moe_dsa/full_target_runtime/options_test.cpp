#include "options.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace gen = mirage::experiments::full_target_runtime;
namespace {
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void explicit_generation_controls() {
  const std::array<std::string_view, 12> argv{
      "/package/activation", "/kernel/routed", "/kernel/w13", "/kernel/w2",
      "--prompt-ids", "10,11", "--eos-ids", "2,3", "--max-new-tokens", "3", "--reset-replays", "1"};
  const auto value = gen::parse_options(argv);
  require(value.activation == argv[0] && value.routed_root == argv[1] &&
          value.shared_w13_root == argv[2] && value.shared_w2_root == argv[3] &&
          value.prompt_ids == std::vector<std::int64_t>{10, 11} &&
          value.eos_ids == std::vector<std::int64_t>{2, 3} && value.max_new_tokens == 3 && value.reset_replays == 1,
          "explicit token driver controls differ");
}
using Args = std::vector<std::string_view>;
Args base() {
  return {"/activation", "/routed", "/w13", "/w2", "--prompt-ids", "10,11", "--max-new-tokens", "3"};
}
void reject(const Args& args) {
  bool rejected = false;
  try { static_cast<void>(gen::parse_options(args)); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "malformed native driver arguments were accepted");
}
void optional_defaults() {
  const auto normal = gen::parse_options(base());
  require(normal.eos_ids.empty() && normal.reset_replays == 0 && !normal.capture_dir &&
          !normal.activation_sha256,
          "optional controls have invented defaults");
  auto args = base(); args.insert(args.end(), {"--eos-ids", ""});
  require(gen::parse_options(args).eos_ids.empty(), "explicit empty EOS set rejected");
}
void structural_and_duplicate_rejection() {
  auto args = base(); args.pop_back(); reject(args);
  args = base(); args[4] = "--eos-ids"; reject(args);
  args = base(); args[6] = "--unknown"; reject(args);
  args = base(); args[0] = ""; reject(args);
  args = base(); args[3] = "--max-new-tokens"; reject(args);
  for (const auto pair : {std::array<std::string_view, 2>{"--prompt-ids", "12"},
                           std::array<std::string_view, 2>{"--max-new-tokens", "4"}}) {
    args = base(); args.insert(args.end(), pair.begin(), pair.end()); reject(args);
  }
  args = base(); args.insert(args.end(), {"--eos-ids", "2", "--eos-ids", "3"}); reject(args);
  args = base(); args.insert(args.end(), {"--reset-replays", "0", "--reset-replays", "1"}); reject(args);
}
void numeric_and_csv_rejection() {
  for (const auto bad : {"", "-1", "+1", " 1", "1 ", "1,,2", ",1", "1,", "1.0",
                          "9223372036854775808", "18446744073709551616"}) {
    auto args = base(); args[5] = bad; reject(args);
  }
  for (const auto bad : {"0", "-1", "+1", "1 ", "18446744073709551616"}) {
    auto args = base(); args[7] = bad; reject(args);
  }
  auto args = base(); args.insert(args.end(), {"--eos-ids", "2,2"}); reject(args);
  args = base(); args.insert(args.end(), {"--reset-replays", "33"}); reject(args);
}
void bounded_text_and_nul_rejection() {
  const std::string enormous(65537, '1');
  auto args = base(); args[5] = enormous; reject(args);
  const std::string nul("10\0,11", 6);
  args = base(); args[5] = nul; reject(args);
}
Args text_base() {
  return {"/activation", "/routed", "/w13", "/w2", "--prompt-text", "Hello, world!",
          "--text-assets", "/built-text", "--text-metadata-sha256",
          "8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64",
          "--max-new-tokens", "16"};
}
void explicit_text_asset_controls() {
  auto args = text_base(); args.insert(args.end(), {"--reset-replays", "1"});
  const auto value = gen::parse_options(args);
  require(value.text && value.text->assets == "/built-text" &&
          value.text->metadata_sha256 == args[9] && value.text->prompt == "Hello, world!" &&
          value.prompt_ids.empty() && value.eos_ids.empty() && value.max_new_tokens == 16 &&
          value.reset_replays == 1, "text controls were not kept separate from authenticated token IDs");
  require(!gen::parse_options(base()).text, "ID mode unexpectedly enables text assets");
}
void incomplete_or_mixed_text_rejection() {
  for (const auto bad : {"", "abc", "8C2904EE743D72D91D7FBA833D18FC438E750DF6E338C36F91D9299175BA3F64"}) {
    auto args = text_base(); args[9] = bad; reject(args);
  }
  auto args = text_base(); args[7] = ""; reject(args);
  args = text_base(); args[5] = ""; reject(args);
  args = text_base(); args.erase(args.begin() + 8, args.begin() + 10); reject(args);
  args = text_base(); args.erase(args.begin() + 6, args.begin() + 8); reject(args);
  args = text_base(); args.insert(args.end(), {"--prompt-ids", "10"}); reject(args);
  args = text_base(); args.insert(args.end(), {"--eos-ids", ""}); reject(args);
  args = text_base(); args.insert(args.end(), {"--prompt-text", "again"}); reject(args);
  args = base(); args.insert(args.end(), {"--text-assets", "/built-text"}); reject(args);
}
void explicit_capture_keeps_generation_controls() {
  auto args = text_base();
  args.insert(args.end(), {"--reset-replays", "1", "--capture-dir", "/new-capture"});
  const auto value = gen::parse_options(args);
  require(value.text && value.text->prompt == "Hello, world!" &&
          value.max_new_tokens == 16 && value.reset_replays == 1 &&
          value.capture_dir == std::filesystem::path("/new-capture"),
          "private capture changed the actual generation controls");
}
void invalid_capture_controls_are_rejected() {
  for (const auto bad : {"", "--reset-replays"}) {
    auto args = base(); args.insert(args.end(), {"--capture-dir", bad}); reject(args);
  }
  auto args = base();
  args.insert(args.end(), {"--capture-dir", "/first", "--capture-dir", "/second"}); reject(args);
}
void explicit_activation_identity_does_not_require_capture() {
  constexpr std::string_view pin =
      "df123dd47b8921cf75f94c135e9d8aa9771c522d9c3a86e836e8b9ac456ee955";
  auto args = base();
  args.insert(args.end(), {"--activation-sha256", pin});
  const auto value = gen::parse_options(args);
  require(value.activation_sha256 && *value.activation_sha256 == pin && !value.capture_dir &&
          value.activation == "/activation" && value.prompt_ids == std::vector<std::int64_t>{10, 11} &&
          value.max_new_tokens == 3, "explicit Activation identity changed the request or required capture");
  args = text_base();
  args.insert(args.end(), {"--reset-replays", "1", "--capture-dir", "/new-capture",
                           "--activation-sha256", pin});
  const auto captured = gen::parse_options(args);
  require(captured.activation_sha256 && *captured.activation_sha256 == pin &&
          captured.capture_dir == std::filesystem::path("/new-capture") &&
          captured.text && captured.text->prompt == "Hello, world!" &&
          captured.max_new_tokens == 16 && captured.reset_replays == 1,
          "explicit Activation identity changed captured text/reset controls");
}
void invalid_activation_identity_controls_are_rejected() {
  const std::string pin(64, 'a');
  for (const auto& bad : {std::string{}, std::string(63, 'a'), std::string(65, 'a'),
                         std::string(64, '0'), std::string(64, 'A'), std::string(64, 'g'),
                         std::string(63, 'a') + ' ', std::string(63, 'a') + '\0'}) {
    auto args = base(); args.insert(args.end(), {"--activation-sha256", bad}); reject(args);
  }
  auto args = base(); args.push_back("--activation-sha256"); reject(args);
  args = base();
  args.insert(args.end(), {"--activation-sha256", pin, "--activation-sha256", pin}); reject(args);
}
}  // namespace
int main() {
  try {
    explicit_generation_controls(); std::cout << "PASS explicit native driver controls\n";
    optional_defaults(); std::cout << "PASS optional EOS/reset defaults\n";
    structural_and_duplicate_rejection(); std::cout << "PASS missing/duplicate/unknown controls\n";
    numeric_and_csv_rejection(); std::cout << "PASS decimal/CSV/range validation\n";
    bounded_text_and_nul_rejection(); std::cout << "PASS bounded controls and embedded NUL rejection\n";
    explicit_text_asset_controls(); std::cout << "PASS explicit authenticated text controls\n";
    incomplete_or_mixed_text_rejection(); std::cout << "PASS incomplete/mixed text controls rejected\n";
    explicit_capture_keeps_generation_controls(); std::cout << "PASS private capture keeps actual generation controls\n";
    invalid_capture_controls_are_rejected(); std::cout << "PASS invalid capture controls rejected\n";
    explicit_activation_identity_does_not_require_capture(); std::cout << "PASS explicit Activation identity without capture\n";
    invalid_activation_identity_controls_are_rejected(); std::cout << "PASS invalid Activation identity controls rejected\n";
    return 0;
  }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
