cmake_minimum_required(VERSION 3.24)
project(mirage_glm_moe_dsa_routed_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(mirage_glm_moe_dsa_routed_expert STATIC
            src/routed_expert.cpp)
target_include_directories(
  mirage_glm_moe_dsa_routed_expert
  PUBLIC include ../../include
)
target_compile_options(
  mirage_glm_moe_dsa_routed_expert
  PRIVATE -Wall -Wextra -Wpedantic -Werror
)

enable_testing()
add_executable(mirage_glm_moe_dsa_routed_expert_test
               tests/routed_expert_test.cpp)
target_link_libraries(mirage_glm_moe_dsa_routed_expert_test
                      PRIVATE mirage_glm_moe_dsa_routed_expert)
target_compile_options(
  mirage_glm_moe_dsa_routed_expert_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror
)
add_test(NAME mirage_glm_moe_dsa_routed_expert_test
         COMMAND mirage_glm_moe_dsa_routed_expert_test)
