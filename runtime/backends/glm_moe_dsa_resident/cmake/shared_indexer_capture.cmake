# Private build-only binding of the two original HAS_INDEXER=False captures.
# Runtime receives embedded ELF bytes, never these receipts, PTX or Python.
include_guard(GLOBAL)

function(mirage_verify_native_artifact input expected)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/verified_cubin.py"
            --check "${input}" --sha256 "${expected}"
    RESULT_VARIABLE result ERROR_VARIABLE diagnostic TIMEOUT 15)
  if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "Native artifact rejected: ${input}\n${diagnostic}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
endfunction()

function(mirage_embed_verified_cubin cubin source header symbol cubin_sha source_sha)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(helper "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/verified_cubin.py")
  # The immutable bytes verified through an opened FD are also the bytes embedded.
  # No path-based file(SHA256) followed by a separate, unchecked file(READ).
  add_custom_command(OUTPUT "${header}"
    COMMAND "${Python3_EXECUTABLE}" "${helper}"
            --input "${cubin}" --source "${source}" --output "${header}"
            --input-sha256 "${cubin_sha}" --source-sha256 "${source_sha}"
            --symbol "${symbol}"
    DEPENDS "${cubin}" "${source}" "${helper}" VERBATIM)
endfunction()

function(mirage_embed_shared_indexer kind source output_variable)
  set(MIRAGE_SHARED_INDEXER_CAPTURE_DIR "" CACHE PATH
      "Parent of the accepted first/second shared-indexer captures")
  if(kind STREQUAL "norm")
    set(symbol norm_rope_shared)
    set(cubin_sha 736729c999bf4d28db8caee9379df67f1f3848f17507a28971eb8d04f599d9ad)
    set(ptx_sha 543c548ac7c08f6440b3db3ef608919454ce9118b1d58c98763d0fceef6ed1d6)
  elseif(kind STREQUAL "query")
    set(symbol query_rope_shared)
    set(cubin_sha 0492745295c4a75d197b1d58d8cbcbd83c1e4f12cae1f09cb0d682c7d0c2ed1f)
    set(ptx_sha 7ae475213bbf3933afd0729b4d59a942c08ef1be059478cbd686cf463fa1962d)
  else()
    message(FATAL_ERROR "Unknown private shared-indexer artifact")
  endif()
  set(captures first second)
  set(receipts
      200a8e40012fd9656c8e6d34e755cae85c52d466c4a98fb42208429e1c2c33a6
      458b837335ca7ae313e41e51bcec45bdfe305353446965c69bd4cf4a86c845e7)
  foreach(capture receipt IN ZIP_LISTS captures receipts)
    set(files receipt.json vllm.LICENSE triton.LICENSE)
    set(hashes ${receipt}
        c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4
        92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946)
    foreach(position 0 1 63 64)
      list(APPEND files position-${position}/observed/${kind}/kernel.cubin
                        position-${position}/observed/${kind}/diagnostic.ptx)
      list(APPEND hashes ${cubin_sha} ${ptx_sha})
    endforeach()
    foreach(name expected IN ZIP_LISTS files hashes)
      set(input "${MIRAGE_SHARED_INDEXER_CAPTURE_DIR}/${capture}/${name}")
      mirage_verify_native_artifact("${input}" "${expected}")
    endforeach()
  endforeach()
  # This same unchanged upstream file is already admitted by the full branch.
  set(source_sha 9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0)
  mirage_verify_native_artifact("${source}" "${source_sha}")
  set(cubin "${MIRAGE_SHARED_INDEXER_CAPTURE_DIR}/first/position-0/observed/${kind}/kernel.cubin")
  set(header "${CMAKE_CURRENT_BINARY_DIR}/${symbol}_cubin.hpp")
  mirage_embed_verified_cubin("${cubin}" "${source}" "${header}" "${symbol}"
                             "${cubin_sha}" "${source_sha}")
  set(${output_variable} "${header}" PARENT_SCOPE)
endfunction()
