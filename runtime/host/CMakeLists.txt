cmake_minimum_required(VERSION 3.24)
project(mirage_runtime_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
enable_testing()

# Prefer an installed package; otherwise use the same pinned archive as the
# native runtime. No developer cache or CUDA SDK is needed for this entry.
find_package(nlohmann_json 3.12.0 EXACT CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  set(JSON_BuildTests OFF CACHE INTERNAL "")
  FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH
      SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(nlohmann_json)
endif()

include(../cmake/cpu_store.cmake)
add_subdirectory(../modules/model_runtime model_runtime)
# The CUDA platform's CPU tests compile the real adapters against SDK stand-ins.
# Its cudart adapter remains opt-in; this project does not discover CUDA.
if(NOT TARGET mirage_cuda_execution_platform)
  add_subdirectory(../modules/model_runtime/cuda cuda_host)
endif()
add_subdirectory(../modules/expert_transport expert_transport)
add_subdirectory(../modules/tp2_serving tp2_serving)
add_subdirectory(../modules/cuda_core cuda_core)
add_subdirectory(../experiments/deepseek_v41/serve v41_serve)
