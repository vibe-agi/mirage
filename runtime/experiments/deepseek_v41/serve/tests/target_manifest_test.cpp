#include "target_manifest.hpp"
#include "sha256.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using J = nlohmann::json;
namespace fs = std::filesystem;
using mirage::experiments::deepseek_v41::serve::read_target_manifest;
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
int main() {
  const auto dir = fs::temp_directory_path() / ("mirage-target-manifest-" + std::to_string(getpid()));
  fs::create_directory(dir);
  const auto path = dir / "target.json";
  std::size_t cases = 0;
  try {
    std::ifstream input(MIRAGE_TARGET_FIXTURE_PATH);
    const J schema1 = J::parse(input);
    auto accepts = [&](const std::string& text, bool valid) {
      { std::ofstream out(path); out << text; }
      bool accepted = false;
      try { static_cast<void>(read_target_manifest(path)); accepted = true; }
      catch (const std::exception&) {}
      if (accepted != valid) throw std::runtime_error("target acceptance differs at case " + std::to_string(cases) + ": " + text);
      ++cases;
    };
    // Pin to the actual public probe's canonical layout, catching stale literals.
    std::ifstream probe_input(MIRAGE_LAYOUT_PROBE_PATH);
    const std::string probe((std::istreambuf_iterator<char>(probe_input)), std::istreambuf_iterator<char>());
    const auto begin = probe.find("R\"JSON(");
    check(begin != std::string::npos, "probe layout missing");
    const auto end = probe.find(")JSON\"", begin);
    check(end != std::string::npos, "probe layout end missing");
    auto layout = J::parse(probe.substr(begin + 7, end - begin - 7));
    const auto layout_hash = layout.at("layout_sha256"); layout.erase("layout_sha256");
    check(layout_hash == mirage::detail::sha256_hex(layout.dump()) &&
          layout_hash == schema1.at("layout_sha256"), "public layout pin differs"); ++cases;
    accepts(schema1.dump(), true);
    auto p = read_target_manifest(path);
    check(p.schema_version == 1 && !p.release_build_id && p.build_id == std::string(64, 'c'), "schema1 changed");
    J schema2 = schema1; schema2["schema_version"] = 2; schema2["release_build_id"] = std::string(64, 'f');
    accepts(schema2.dump(), true); p = read_target_manifest(path);
    check(p.schema_version == 2 && p.release_build_id == std::string(64, 'f') && p.build_id == std::string(64, 'c'), "schema2 changed package ID");
    for (const auto& value : {J(nullptr), J(""), J(4), J(std::string(64, 'F')), J(std::string(64, 'g')), J(std::string(63, 'a')), J(std::string(65, 'a'))}) {
      auto bad = schema2; bad["release_build_id"] = value; accepts(bad.dump(), false);
      bad = schema1; bad["release_build_id"] = value; accepts(bad.dump(), false);
    }
    auto bad = schema1; bad["release_build_id"] = std::string(64, 'f'); accepts(bad.dump(), false);
    bad = schema2; bad.erase("release_build_id"); accepts(bad.dump(), false);
    for (auto base : {schema1, schema2}) {
      for (const auto& item : base.items()) {
        bad = base; bad.erase(item.key()); accepts(bad.dump(), false);
      }
      bad = base; bad["extra"] = 1; accepts(bad.dump(), false);
      for (int schema : {0, 3}) { bad = base; bad["schema_version"] = schema; accepts(bad.dump(), false); }
      auto text = base.dump(); text.insert(1, "\"schema_version\":1,"); accepts(text, false);
      accepts(base.dump() + " {}", false);
    }
    bad = schema2; bad["overlay_sha256"] = std::string(64, 'a'); accepts(bad.dump(), false);
    bad = schema2; bad["package_sha256"] = J::array({std::string(64,'a')}); accepts(bad.dump(), false);
    bad = schema2; bad["workspace_bytes_per_token"] = 1; accepts(bad.dump(), false);
    fs::remove(path);
    bool rejected = false; try { static_cast<void>(read_target_manifest(path)); } catch (const std::exception&) { rejected = true; }
    check(rejected, "missing file accepted"); ++cases;
    rejected = false; try { static_cast<void>(read_target_manifest(dir)); } catch (const std::exception&) { rejected = true; }
    check(rejected, "directory accepted"); ++cases;
    fs::remove_all(dir);
    std::cout << "target_manifest " << cases << " cases PASS\n";
  } catch (const std::exception& e) { fs::remove_all(dir); std::cerr << e.what() << '\n'; return 1; }
}
