# Narrow namespace adaptation of Mirage's existing build-only ELF embed helper.
if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT OR NOT DEFINED SOURCE)
  message(FATAL_ERROR "INPUT, OUTPUT and SOURCE are required")
endif()
file(READ "${INPUT}" bytes HEX)
string(SUBSTRING "${bytes}" 0 8 magic)
if(NOT magic STREQUAL "7f454c46")
  message(FATAL_ERROR "Qwen basic artifact must be an ELF cubin, never PTX")
endif()
file(SHA256 "${INPUT}" cubin_sha)
file(SHA256 "${SOURCE}" source_sha)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${bytes}")
file(WRITE "${OUTPUT}" "#pragma once\nnamespace mirage::backends::qwen3_moe_resident::embedded {\n"
  "alignas(16) inline constexpr unsigned char basic_cubin[]{${bytes}};\n"
  "inline constexpr char basic_cubin_sha256[] = \"${cubin_sha}\";\n"
  "inline constexpr char basic_source_sha256[] = \"${source_sha}\";\n}\n")
