// Real filesystem tests through only the frozen F6 diagnostic Interface.
#include "capture_files.hpp"
#include "sha256.hpp"

#include <cstdlib>
#include <array>
#include <cerrno>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

namespace f6 = mirage::experiments::full_target_runtime;
namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {
constexpr std::string_view kOriginalActivationPin =
    "df123dd47b8921cf75f94c135e9d8aa9771c522d9c3a86e836e8b9ac456ee955";

void require(const bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Action>
void rejects(Action&& action, const std::string& diagnostic) {
  try { action(); }
  catch (const std::exception& error) {
    require(std::string(error.what()).find(diagnostic) != std::string::npos,
            "wrong rejection diagnostic: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error("operation accepted invalid input; expected " + diagnostic);
}

template <typename Action>
void bounded_child(Action&& action) {
  const auto pid = ::fork();
  require(pid >= 0, "fork failed");
  if (pid == 0) {
    ::alarm(3);
    try { action(); ::_exit(0); }
    catch (const std::exception& error) {
      std::cerr << "bounded child: " << error.what() << '\n';
      ::_exit(1);
    }
  }
  int status;
  pid_t reaped;
  do { reaped = ::waitpid(pid, &status, 0); } while (reaped < 0 && errno == EINTR);
  require(reaped == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "bounded filesystem child failed or exceeded 3 seconds");
}

struct TemporaryDirectory final {
  fs::path path;
  TemporaryDirectory() {
    auto name = (fs::canonical(fs::temp_directory_path()) /
                 "mirage-capture-files-test-XXXXXX").string();
    if (::mkdtemp(name.data()) == nullptr) throw std::runtime_error("mkdtemp failed");
    path = name;
  }
  ~TemporaryDirectory() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

Json read_json(const fs::path& file) {
  std::ifstream input(file, std::ios::binary);
  require(static_cast<bool>(input), "cannot open published JSON: " + file.string());
  return Json::parse(input);
}

void stage_controls(const fs::path& originals, const fs::path& root) {
  fs::create_directory(root / "model");
  for (const auto name : {"activation.json", "binding.json"}) {
    fs::copy_file(originals / name, root / name);
  }
  for (const auto name : {"model.index.json", "plan.json"}) {
    fs::copy_file(originals / name, root / "model" / name);
  }
}

std::string replace_activation(const fs::path& root, const Json& activation) {
  const auto bytes = activation.dump() + '\n';
  std::ofstream output(root / "activation.json", std::ios::binary | std::ios::trunc);
  output << bytes;
  output.close();
  require(static_cast<bool>(output), "cannot write the caller-pinned Activation fixture");
  return mirage::detail::sha256_hex(bytes);
}

void pinned_plan_is_read_from_the_actual_four_control_files(const fs::path& originals) {
  TemporaryDirectory test;
  stage_controls(originals, test.path);
  const auto plan = f6::load_capture_plan(test.path / "activation.json");
  require(plan.contains("nodes") && plan.at("nodes").size() == 1150,
          "published plan must contain all 1150 nodes");
  require(plan.at("routed_domains").size() == 75,
          "published plan must retain all 75 routed domains");
  require(plan == read_json(originals / "plan.json"),
          "returned plan differs from the explicitly pinned original bytes");
  // No Resident/Expert index, pack, source checkpoint, or Oracle exists here.
  require(!fs::exists(test.path / "model/resident") &&
          !fs::exists(test.path / "model/experts"), "fixture gained weights");
}

void explicit_cache_activation_retains_the_pinned_model_plan(const fs::path& originals) {
  TemporaryDirectory test;
  stage_controls(originals, test.path);
  const auto expected = read_json(originals / "plan.json");
  const auto activation_path = test.path / "activation.json";
  require(f6::load_capture_plan(activation_path, kOriginalActivationPin) == expected,
          "explicit original Activation does not retain the default Plan");
  const auto original = read_json(originals / "activation.json");
  for (const std::size_t slots : {512, 896, 1024, 1792}) {
    auto changed = original;
    changed.at("expert_pools").at(0).at("slots") = slots;
    changed.at("io").at("queue_depth") = slots;
    const auto pin = replace_activation(test.path, changed);
    rejects([&] { (void)f6::load_capture_plan(activation_path); }, "fixed control SHA-256 differs");
    require(f6::load_capture_plan(activation_path, pin) == expected,
            "caller-approved cache capacity changed the exact Plan");
  }
}

void explicit_activation_rejects_bad_pins_and_changed_identity(const fs::path& originals) {
  for (const auto& bad : {std::string{}, std::string(63, 'a'), std::string(65, 'a'),
                         std::string(64, '0'), std::string(64, 'A'), std::string(64, 'g'),
                         std::string(63, 'a') + ' ', std::string(63, 'a') + '\0'}) {
    // Invalid trust input must fail before attempting to open even an empty path.
    rejects([&] { (void)f6::load_capture_plan({}, bad); }, "trusted nonzero lowercase SHA-256");
  }
  TemporaryDirectory test;
  stage_controls(originals, test.path);
  const auto path = test.path / "activation.json";
  rejects([&] { (void)f6::load_capture_plan(path, std::string(64, 'a')); },
          "fixed control SHA-256 differs");
  const auto original = read_json(originals / "activation.json");
  for (const auto field : {"compute_dtype", "model_id", "graph_sha256"}) {
    auto changed = original;
    changed.at("target").at(field) = "different-target";
    const auto pin = replace_activation(test.path, changed);
    rejects([&] { (void)f6::load_capture_plan(path, pin); }, "identity closure differs");
  }
  auto changed = original;
  changed.at("model_index_sha256") = std::string(64, 'a');
  const auto pin = replace_activation(test.path, changed);
  rejects([&] { (void)f6::load_capture_plan(path, pin); }, "identity closure differs");
}

void explicit_activation_keeps_relative_path_and_content_closure(const fs::path& originals) {
  TemporaryDirectory test;
  stage_controls(originals, test.path);
  fs::create_directory(test.path / "controls");
  fs::rename(test.path / "binding.json", test.path / "controls/binding.json");
  fs::rename(test.path / "model", test.path / "relocated-model");
  auto relocated = read_json(originals / "activation.json");
  relocated.at("binding_receipt") = "controls/binding.json";
  relocated.at("model_package_dir") = "relocated-model";
  const auto path = test.path / "activation.json";
  const auto pin = replace_activation(test.path, relocated);
  // The caller can approve safe relative relocation, not different content.
  require(f6::load_capture_plan(path, pin) == read_json(originals / "plan.json"),
          "safe caller-approved relative paths changed the content-pinned Plan");
  for (const auto field : {"binding_receipt", "model_package_dir"}) {
    for (const std::string_view bad : {"/escape", "../escape", "controls/../binding.json",
                                       "controls\\binding.json"}) {
      auto changed = relocated;
      changed.at(field) = bad;
      const auto wrong = replace_activation(test.path, changed);
      rejects([&] { (void)f6::load_capture_plan(path, wrong); },
              bad.starts_with('/') ? "safe relative path" : "unsafe component");
    }
  }
  auto changed = relocated;
  changed.at("binding_receipt") = "relocated-model/plan.json";
  const auto wrong_binding = replace_activation(test.path, changed);
  rejects([&] { (void)f6::load_capture_plan(path, wrong_binding); }, "fixed control SHA-256 differs");
  fs::copy_file(test.path / "controls/binding.json", test.path / "controls/model.index.json");
  changed = relocated;
  changed.at("model_package_dir") = "controls";
  const auto wrong_model = replace_activation(test.path, changed);
  rejects([&] { (void)f6::load_capture_plan(path, wrong_model); }, "fixed control SHA-256 differs");
}

void new_capture_preserves_exact_frame_bytes_hash_and_actual_metadata() {
  TemporaryDirectory test;
  const auto output = test.path / "capture";
  const Json layout{{"role", "literal-host-fixture"}, {"offset", 0}, {"bytes", 3}};
  const Json actual{{"position", 63}, {"token_id", 42}, {"greedy_id", 7}};
  const std::array frame{std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
  {
    f6::CaptureFiles files(output, 3, 2, layout);
    require(files.completed_frames() == 0, "constructor claimed a completed frame");
    require(fs::exists(output / "layout.json"), "constructor did not publish layout");
    const auto saved = read_json(output / "layout.json");
    require(saved.at("frame_bytes") == 3 && saved.at("maximum_frames") == 2 &&
            saved.at("layout_metadata") == layout && saved.at("diagnostic_only") == true &&
            saved.at("numerical_accepted") == false, "layout contract differs");
    files.write_frame(0, frame, actual);
    require(files.completed_frames() == 1, "durable frame index was not counted");
  }
  std::ifstream raw(output / "frame-000000.bin", std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(raw)), {});
  require(bytes == "abc", "frame bytes changed");
  const auto index = read_json(output / "frame-000000.json");
  require(index.at("ordinal") == 0 && index.at("file") == "frame-000000.bin" &&
          index.at("bytes") == 3 && index.at("sha256") ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" &&
          index.at("actual_step_metadata") == actual &&
          index.at("diagnostic_only") == true && index.at("numerical_accepted") == false,
          "frame index does not describe the actual durable diagnostic");
  require(std::distance(fs::directory_iterator(output), fs::directory_iterator{}) == 3,
          "destructor added acceptance or an unexpected file");
}

void output_geometry_is_bounded_before_directory_creation() {
  TemporaryDirectory test;
  constexpr std::size_t limit = 16U * 1024U * 1024U;
  const std::array<std::array<std::size_t, 2>, 6> invalid{{
    {0, 1}, {1, 0}, {limit + 1, 1}, {1, 129},
    {std::numeric_limits<std::size_t>::max(), 1},
    {1, std::numeric_limits<std::size_t>::max()}}};
  std::size_t number = 0;
  for (const auto& shape : invalid) {
    const auto output = test.path / ("invalid-" + std::to_string(number++));
    rejects([&] { f6::CaptureFiles files(output, shape[0], shape[1], Json::object()); },
            "frame geometry");
    require(!fs::exists(output), "invalid geometry created a directory");
  }
  f6::CaptureFiles maximum(test.path / "maximum", limit, 128, Json::object());
  require(maximum.completed_frames() == 0, "maximum geometry fabricated frames");
}

void metadata_must_be_bounded_strict_json_without_acceptance_override() {
  TemporaryDirectory test;
  const std::array invalid{
    Json(), Json::array(), Json{{"value", std::numeric_limits<double>::quiet_NaN()}},
    Json{{"nested", Json::array({std::numeric_limits<double>::infinity()})}},
    Json{{"bytes", Json::binary({1, 2})}}, Json{{"text", std::string(1, '\xff')}},
    Json{{"text", std::string(2U * 1024U * 1024U, 'a')}}};
  std::size_t number = 0;
  for (const auto& metadata : invalid) {
    const auto output = test.path / ("invalid-" + std::to_string(number++));
    rejects([&] { f6::CaptureFiles files(output, 3, 2, metadata); }, "metadata");
    require(!fs::exists(output), "invalid layout metadata created a directory");
  }
  const Json override{{"numerical_accepted", true}, {"diagnostic_only", false},
                      {"ordinal", 99}, {"bytes", 99}, {"position", 64}};
  const auto output = test.path / "valid";
  f6::CaptureFiles files(output, 3, 2, override);
  const std::array frame{std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
  for (const auto& metadata : invalid) {
    rejects([&] { files.write_frame(0, frame, metadata); }, "metadata");
    require(files.completed_frames() == 0 && !fs::exists(output / "frame-000000.bin"),
            "invalid per-step metadata published raw/index evidence");
  }
  files.write_frame(0, frame, override);
  for (const auto name : {"layout.json", "frame-000000.json"}) {
    const auto document = read_json(output / name);
    require(document.at("diagnostic_only") == true && document.at("numerical_accepted") == false,
            "caller metadata overrode a reserved diagnostic field");
  }
  const auto step = read_json(output / "frame-000000.json");
  require(step.at("ordinal") == 0 && step.at("bytes") == 3 &&
          step.at("actual_step_metadata") == override, "actual metadata nesting changed");
}

void frames_are_exact_contiguous_bounded_and_argument_failures_can_retry() {
  TemporaryDirectory test;
  const auto output = test.path / "capture";
  f6::CaptureFiles files(output, 3, 2, Json::object());
  const std::array frame{std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
  const auto metadata = Json{{"position", 0}};
  rejects([&] { files.write_frame(1, frame, metadata); }, "ordinal");
  rejects([&] { files.write_frame(std::numeric_limits<std::size_t>::max(), frame, metadata); },
          "ordinal");
  rejects([&] { files.write_frame(0, std::span(frame).first(2), metadata); }, "frame size");
  rejects([&] { files.write_frame(0, {}, metadata); }, "frame size");
  require(files.completed_frames() == 0 && !fs::exists(output / "frame-000000.bin"),
          "rejected step wrote data or advanced the counter");
  files.write_frame(0, frame, metadata);
  const auto previous = read_json(output / "frame-000000.json");
  rejects([&] { files.write_frame(0, frame, metadata); }, "ordinal");
  files.write_frame(1, frame, Json{{"position", 1}});
  rejects([&] { files.write_frame(2, frame, Json{{"position", 2}}); }, "ordinal");
  require(files.completed_frames() == 2 && read_json(output / "frame-000000.json") == previous &&
          !fs::exists(output / "frame-000002.bin") &&
          !fs::exists(output / "frame-000002.json"), "invalid step altered existing evidence");
}

void all_control_roles_reject_fifos_directories_and_symlinks(const fs::path& originals) {
  const std::array roles{"activation.json", "binding.json", "model/model.index.json",
                         "model/plan.json"};
  for (const auto role : roles) {
    for (const auto kind : {"fifo", "directory", "symlink"}) {
      TemporaryDirectory test;
      stage_controls(originals, test.path);
      const auto path = test.path / role;
      const auto saved = fs::path(path.string() + ".saved");
      fs::rename(path, saved);
      if (std::string_view(kind) == "fifo") {
        require(::mkfifo(path.c_str(), 0600) == 0, "mkfifo failed");
      } else if (std::string_view(kind) == "directory") {
        fs::create_directory(path);
      } else {
        fs::create_symlink(saved.filename(), path);
      }
      bounded_child([&] {
        rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json"); },
                std::string_view(kind) == "symlink" ? "cannot open" : "not a regular file");
        rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json", kOriginalActivationPin); },
                std::string_view(kind) == "symlink" ? "cannot open" : "not a regular file");
      });
      require(fs::is_regular_file(saved), "reader altered original control evidence");
    }
  }
}

void fixed_control_hashes_and_byte_caps_are_enforced(const fs::path& originals) {
  for (const auto role : {"activation.json", "binding.json", "model/model.index.json",
                           "model/plan.json"}) {
    TemporaryDirectory test;
    stage_controls(originals, test.path);
    const auto path = test.path / role;
    {
      std::ofstream changed(path, std::ios::binary | std::ios::app);
      changed << '\n';
    }
    rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json"); },
            "fixed control SHA-256 differs");
    rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json", kOriginalActivationPin); },
            "fixed control SHA-256 differs");
    fs::resize_file(path, 2U * 1024U * 1024U + 1);
    rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json"); },
            "bounded byte limit");
    rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json", kOriginalActivationPin); },
            "bounded byte limit");
  }
}

void reader_rejects_ancestor_symlinks_and_traversal(const fs::path& originals) {
  TemporaryDirectory test;
  stage_controls(originals, test.path);
  fs::rename(test.path / "model", test.path / "retained-model");
  fs::create_directory_symlink("retained-model", test.path / "model");
  rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json"); }, "cannot open");
  rejects([&] { (void)f6::load_capture_plan(test.path / "activation.json", kOriginalActivationPin); },
          "cannot open");
  fs::remove(test.path / "model");
  fs::rename(test.path / "retained-model", test.path / "model");
  fs::create_directory_symlink(".", test.path / "alias");
  rejects([&] { (void)f6::load_capture_plan(test.path / "alias/activation.json"); }, "cannot open");
  rejects([&] { (void)f6::load_capture_plan(test.path / "alias/activation.json", kOriginalActivationPin); },
          "cannot open");
  rejects([&] { (void)f6::load_capture_plan(test.path / "model/../activation.json"); },
          "path traversal");
  rejects([&] { (void)f6::load_capture_plan(test.path / "model/../activation.json", kOriginalActivationPin); },
          "path traversal");
  rejects([&] { (void)f6::load_capture_plan(test.path / "bad\\activation.json"); },
          "unsafe component");
  rejects([&] { (void)f6::load_capture_plan(test.path / "bad\\activation.json", kOriginalActivationPin); },
          "unsafe component");
}

void output_requires_a_new_path_without_ancestor_aliases() {
  TemporaryDirectory test;
  const auto sentinel = test.path / "sentinel";
  { std::ofstream file(sentinel); file << "original"; }
  for (const auto kind : {"file", "directory", "symlink", "fifo"}) {
    const auto path = test.path / kind;
    if (std::string_view(kind) == "file") fs::copy_file(sentinel, path);
    else if (std::string_view(kind) == "directory") fs::create_directory(path);
    else if (std::string_view(kind) == "symlink") fs::create_symlink("sentinel", path);
    else require(::mkfifo(path.c_str(), 0600) == 0, "mkfifo failed");
    bounded_child([&] {
      rejects([&] { f6::CaptureFiles files(path, 3, 2, Json::object()); }, "must be new");
    });
    require(fs::symlink_status(path).type() != fs::file_type::not_found,
            "existing output object was removed");
  }
  fs::create_directory_symlink("directory", test.path / "alias");
  rejects([&] { f6::CaptureFiles files(test.path / "alias/new", 3, 2, Json::object()); },
          "cannot open");
  rejects([&] { f6::CaptureFiles files(test.path / "directory/../new", 3, 2, Json::object()); },
          "path traversal");
  require(!fs::exists(test.path / "directory/new") && !fs::exists(test.path / "new"),
          "invalid output path created a directory");
  std::ifstream original(sentinel);
  std::string value;
  original >> value;
  require(value == "original", "preexisting target was overwritten");
}

void renamed_output_retains_the_actual_open_directory_fd() {
  TemporaryDirectory test;
  const auto output = test.path / "capture";
  const auto retained = test.path / "retained";
  f6::CaptureFiles files(output, 3, 2, Json::object());
  fs::rename(output, retained);
  fs::create_directory(output);
  const std::array frame{std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
  files.write_frame(0, frame, Json{{"position", 0}});
  require(files.completed_frames() == 1 && fs::is_empty(output) &&
          read_json(retained / "frame-000000.json").at("sha256") ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "capture used a replaced path instead of the retained directory FD");
}

void actual_raw_and_index_short_writes_preserve_partial_evidence_and_poison() {
  for (const std::size_t frame_bytes : {128, 3}) {
    TemporaryDirectory test;
    const auto output = test.path / "capture";
    bounded_child([&] {
      f6::CaptureFiles files(output, frame_bytes, 3, Json::object());
      const std::vector frame(frame_bytes, std::byte{'a'});
      files.write_frame(0, frame, Json{{"position", 0}});
      const auto original = read_json(output / "frame-000000.json");
      struct rlimit limit{};
      require(::getrlimit(RLIMIT_FSIZE, &limit) == 0, "getrlimit failed");
      require(::signal(SIGXFSZ, SIG_IGN) != SIG_ERR, "cannot ignore child SIGXFSZ");
      limit.rlim_cur = 64;
      require(::setrlimit(RLIMIT_FSIZE, &limit) == 0, "cannot impose actual 64-byte file cap");
      rejects([&] { files.write_frame(1, frame, Json{{"position", 1}}); },
              "diagnostic write failed");
      require(files.completed_frames() == 1 &&
              !fs::exists(output / "frame-000001.json") &&
              read_json(output / "frame-000000.json") == original,
              "short write published a completed index or changed previous evidence");
      if (frame_bytes == 128) {
        require(fs::file_size(output / "frame-000001.bin.partial") == 64 &&
                !fs::exists(output / "frame-000001.bin") &&
                !fs::exists(output / "frame-000001.json.partial"),
                "raw short write did not stop before index creation");
      } else {
        require(fs::file_size(output / "frame-000001.bin") == 3 &&
                fs::file_size(output / "frame-000001.json.partial") == 64,
                "index short write did not retain the already durable raw and partial index");
      }
      rejects([&] { files.write_frame(1, frame, Json{{"position", 1}}); }, "poisoned");
      require(files.completed_frames() == 1, "poisoned writer advanced");
    });
    require(!fs::exists(output / "frame-000001.json"),
            "destructor fabricated an index after a failed write");
  }
}

void existing_frame_names_never_get_replaced_or_followed() {
  for (const auto kind : {"final-file", "partial-file", "partial-fifo", "partial-symlink"}) {
    TemporaryDirectory test;
    const auto output = test.path / "capture";
    const auto sentinel = test.path / "sentinel";
    { std::ofstream original(sentinel); original << "preserve-me"; }
    const auto final = std::string_view(kind) == "final-file";
    bounded_child([&] {
      f6::CaptureFiles files(output, 3, 1, Json::object());
      const auto path = output / (final ? "frame-000000.bin" : "frame-000000.bin.partial");
      if (std::string_view(kind) == "partial-fifo") {
        require(::mkfifo(path.c_str(), 0600) == 0, "mkfifo failed");
      } else if (std::string_view(kind) == "partial-symlink") {
        fs::create_symlink(sentinel, path);
      } else {
        fs::copy_file(sentinel, path);
      }
      const std::array frame{std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
      rejects([&] { files.write_frame(0, frame, Json::object()); },
              final ? "exclusively publish" : "cannot open");
      require(files.completed_frames() == 0 && !fs::exists(output / "frame-000000.json"),
              "collision was accepted as a completed frame");
      rejects([&] { files.write_frame(0, frame, Json::object()); }, "poisoned");
      if (final || std::string_view(kind) == "partial-file") {
        std::ifstream original(path);
        std::string value;
        original >> value;
        require(value == "preserve-me", "preexisting frame/partial file was overwritten");
      }
    });
    std::ifstream original(sentinel);
    std::string value;
    original >> value;
    require(value == "preserve-me", "symlink target changed");
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: capture_files_test PUBLISHED_CONTROL_DIR");
    pinned_plan_is_read_from_the_actual_four_control_files(fs::path(argv[1]));
    explicit_cache_activation_retains_the_pinned_model_plan(fs::path(argv[1]));
    explicit_activation_rejects_bad_pins_and_changed_identity(fs::path(argv[1]));
    explicit_activation_keeps_relative_path_and_content_closure(fs::path(argv[1]));
    new_capture_preserves_exact_frame_bytes_hash_and_actual_metadata();
    output_geometry_is_bounded_before_directory_creation();
    metadata_must_be_bounded_strict_json_without_acceptance_override();
    frames_are_exact_contiguous_bounded_and_argument_failures_can_retry();
    all_control_roles_reject_fifos_directories_and_symlinks(fs::path(argv[1]));
    fixed_control_hashes_and_byte_caps_are_enforced(fs::path(argv[1]));
    reader_rejects_ancestor_symlinks_and_traversal(fs::path(argv[1]));
    output_requires_a_new_path_without_ancestor_aliases();
    renamed_output_retains_the_actual_open_directory_fd();
    actual_raw_and_index_short_writes_preserve_partial_evidence_and_poison();
    existing_frame_names_never_get_replaced_or_followed();
    std::cout << "capture_files_tests_passed=15\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "capture_files_test: " << error.what() << '\n';
    return 1;
  }
}
