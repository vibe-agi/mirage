# L2 Shared SM121a Compute Substrate (header-only CUDA/C++20 primitives shared by Kimi V2 and GLM-5.3-Flash).
add_library(mirage_cuda_core INTERFACE)
target_include_directories(mirage_cuda_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(mirage_cuda_core INTERFACE cxx_std_20)

add_executable(mirage_cuda_core_host_test tests/cuda_core_host_test.cpp)
target_link_libraries(mirage_cuda_core_host_test PRIVATE mirage_cuda_core)
target_compile_options(mirage_cuda_core_host_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_cuda_core_host_test COMMAND mirage_cuda_core_host_test)
set_tests_properties(mirage_cuda_core_host_test PROPERTIES TIMEOUT 30)
