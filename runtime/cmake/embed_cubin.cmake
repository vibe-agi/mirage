# Build-only embedding of an actual ELF cubin, never PTX. The output is private
# generated C++ data; Driver activation loads these immutable bytes once.
if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT OR NOT DEFINED SOURCE)
  message(FATAL_ERROR "INPUT, SOURCE and OUTPUT are required")
endif()
if(NOT DEFINED SYMBOL_PREFIX)
  set(SYMBOL_PREFIX shared_glue)
endif()
if(NOT DEFINED NAMESPACE)
  message(FATAL_ERROR "NAMESPACE is required (the C++ namespace of the generated header)")
endif()
if(NOT SYMBOL_PREFIX MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR "SYMBOL_PREFIX must be a C++ identifier")
endif()
if(NOT NAMESPACE MATCHES "^[A-Za-z_][A-Za-z0-9_]*(::[A-Za-z_][A-Za-z0-9_]*)*$")
  message(FATAL_ERROR "NAMESPACE must be a C++ namespace")
endif()
file(READ "${INPUT}" cubin_hex HEX)
string(SUBSTRING "${cubin_hex}" 0 8 cubin_magic)
if(NOT cubin_magic STREQUAL "7f454c46")
  message(FATAL_ERROR "shared add artifact is not an ELF cubin")
endif()
file(SHA256 "${INPUT}" cubin_sha256)
if(DEFINED EXPECTED_SHA256 AND NOT cubin_sha256 STREQUAL EXPECTED_SHA256)
  message(FATAL_ERROR "cubin SHA-256 differs from the admitted artifact")
endif()
file(SHA256 "${SOURCE}" source_sha256)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," cubin_bytes "${cubin_hex}")
file(WRITE "${OUTPUT}"
  "#pragma once\nnamespace ${NAMESPACE} {\n"
  "alignas(16) inline constexpr unsigned char ${SYMBOL_PREFIX}_cubin[]{${cubin_bytes}};\n"
  "inline constexpr char ${SYMBOL_PREFIX}_cubin_sha256[] = \"${cubin_sha256}\";\n"
  "inline constexpr char ${SYMBOL_PREFIX}_source_sha256[] = \"${source_sha256}\";\n"
  "}\n")
