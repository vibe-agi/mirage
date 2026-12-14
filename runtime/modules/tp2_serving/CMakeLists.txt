# Two-rank (TP2) serving seams shared by the DeepSeek-V4-0731 harness and the
# DeepSeek-V4.1 server: endpoints and deadlines, the session control link
# (TCP and in-process), the session replay loop (session_replica.hpp,
# header-only template over the model's state store), the single-GPU
# loopback collective and the fail-stop of a serving process (fail_stop.hpp).
# The NCCL collective (spmd_collective.hpp) is header-only; only targets built
# with NCCL include it. The NCCL-free socket collective (socket_collective.hpp,
# module A3: several rank processes on one GPU) is header-only too.
find_package(Threads REQUIRED)
add_library(mirage_tp2_serving STATIC tp2_link.cpp)
target_compile_features(mirage_tp2_serving PUBLIC cxx_std_20)
target_include_directories(mirage_tp2_serving PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mirage_tp2_serving PUBLIC
  mirage_expert_transport mirage_session_backend_service Threads::Threads)
# star_connection (tp2_link.cpp) derives per-link identities with SHA-256.
target_include_directories(mirage_tp2_serving PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
target_link_libraries(mirage_tp2_serving PRIVATE mirage_sha256)
target_compile_options(mirage_tp2_serving PRIVATE -Wall -Wextra -Wpedantic -Werror)

# The R4 fold kernels and staging allocation of SpmdCollective at world > 2
# (r4_fold.hpp / r4_fold.cu). CUDA builds only; NCCL targets link it.
get_property(mirage_tp2_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if("CUDA" IN_LIST mirage_tp2_languages)
  find_package(CUDAToolkit REQUIRED)
  add_library(mirage_tp2_r4_cuda STATIC r4_fold.cu)
  target_include_directories(mirage_tp2_r4_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(mirage_tp2_r4_cuda PUBLIC CUDA::cudart)
  target_compile_options(mirage_tp2_r4_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)

  # Module S4: the device side of the stream-ordered co-located collective
  # (MIRAGE_V41_COLLECTIVE=stream; stream_protocol.hpp / stream_collective.cu):
  # host-segment mapping, stream memory-op waits and writes, the publish and
  # the checked consume kernels.
  add_library(mirage_tp2_stream_cuda STATIC stream_collective.cu)
  target_include_directories(mirage_tp2_stream_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(mirage_tp2_stream_cuda PUBLIC CUDA::cudart CUDA::cuda_driver)
  target_compile_options(mirage_tp2_stream_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)

  # S4 on a GPU (the window's step 0; not in ctest: it needs the GPU and
  # >= 1 GiB of /dev/shm): probes, a cross-context ping-pong, the collective
  # in four rank processes against the host reference, the socket / shm /
  # stream A/B bench and a rank-death check.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(mirage_tp2_stream_collective_gpu_test
      tests/stream_collective_gpu_test.cpp tests/stream_collective_gpu_kernels.cu)
    target_link_libraries(mirage_tp2_stream_collective_gpu_test PRIVATE
      mirage_tp2_serving mirage_tp2_r4_cuda mirage_tp2_stream_cuda CUDA::cudart CUDA::cuda_driver)
    target_compile_options(mirage_tp2_stream_collective_gpu_test PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror;-UNDEBUG>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
  endif()
endif()

# The RDMA decode gather of SpmdCollective (rdma_gather.hpp / rdma_gather.cu):
# one-hop RoCE writes under the unchanged R4 fold. Needs CUDA and libibverbs
# (headers and the unversioned .so for the linker; the build image mounts them
# from the host). Targets linking it see MIRAGE_HAVE_RDMA_GATHER=1.
option(MIRAGE_BUILD_RDMA_GATHER "Build the RoCE RDMA decode gather of SpmdCollective" OFF)
if(MIRAGE_BUILD_RDMA_GATHER)
  if(NOT "CUDA" IN_LIST mirage_tp2_languages)
    message(FATAL_ERROR "MIRAGE_BUILD_RDMA_GATHER needs the CUDA language")
  endif()
  find_path(MIRAGE_IBVERBS_INCLUDE infiniband/verbs.h REQUIRED)
  find_library(MIRAGE_IBVERBS_LIBRARY ibverbs REQUIRED)
  add_library(mirage_tp2_rdma_gather STATIC rdma_gather.cu)
  target_include_directories(mirage_tp2_rdma_gather PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${MIRAGE_IBVERBS_INCLUDE})
  target_link_libraries(mirage_tp2_rdma_gather PUBLIC CUDA::cudart Threads::Threads
    PRIVATE ${MIRAGE_IBVERBS_LIBRARY})
  target_compile_definitions(mirage_tp2_rdma_gather PUBLIC MIRAGE_HAVE_RDMA_GATHER=1)
  target_compile_options(mirage_tp2_rdma_gather PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)

  # Unified L1 dual-rail RoCE collective fabric (rdma_fabric.hpp / rdma_fabric.cu):
  # split-relay Gather + AllToAll + RS+AG BF16/FP32->BF16 + single-stream PDL + coolidle.
  add_library(mirage_tp2_rdma_fabric STATIC rdma_fabric.cu)
  target_include_directories(mirage_tp2_rdma_fabric PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${MIRAGE_IBVERBS_INCLUDE})
  target_link_libraries(mirage_tp2_rdma_fabric PUBLIC CUDA::cudart Threads::Threads
    PRIVATE ${MIRAGE_IBVERBS_LIBRARY})
  target_compile_definitions(mirage_tp2_rdma_fabric PUBLIC MIRAGE_HAVE_RDMA_FABRIC=1)
  target_compile_options(mirage_tp2_rdma_fabric PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
endif()

# Host-only: RdmaFabric immediate codec, sequence wrap, RS(FP32)+AG(BF16) chunk
# alignment, config validation, and rank-order FP32->BF16 bit-exactness.
add_executable(mirage_tp2_rdma_fabric_test tests/rdma_fabric_test.cpp)
target_link_libraries(mirage_tp2_rdma_fabric_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_tp2_rdma_fabric_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_tp2_rdma_fabric_test COMMAND mirage_tp2_rdma_fabric_test)
set_tests_properties(mirage_tp2_rdma_fabric_test PROPERTIES TIMEOUT 30)

# Host-only: the RDMA gather's topology plan over the four-Spark ring as the
# hosts report it, its relay assignment, the frame codecs and the refusals.
add_executable(mirage_tp2_rdma_plan_test tests/rdma_plan_test.cpp)
target_link_libraries(mirage_tp2_rdma_plan_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_tp2_rdma_plan_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_tp2_rdma_plan_test COMMAND mirage_tp2_rdma_plan_test)
set_tests_properties(mirage_tp2_rdma_plan_test PROPERTIES TIMEOUT 30)

# Host-only (P1a): the RDMA bulk gather's routes (split relay), link balance,
# issue schedule and proxy (rdma_bulk_proxy.hpp, the object rdma_gather.cu
# runs) over a simulated four-rank ring: byte-exact gathers, no slot reuse
# before consumption, no deadlock, and the window > slots / 2 hazard caught.
add_executable(mirage_tp2_rdma_bulk_test tests/rdma_bulk_test.cpp)
target_link_libraries(mirage_tp2_rdma_bulk_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_tp2_rdma_bulk_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_tp2_rdma_bulk_test COMMAND mirage_tp2_rdma_bulk_test)
set_tests_properties(mirage_tp2_rdma_bulk_test PROPERTIES TIMEOUT 120)

# Host-only: rank 0 and rank 1 replicas over the in-process link with a toy
# state store and model (commands, checkpoints, rollback, chunks, layer-major
# prefill payloads, sampling words, multi-frame commands), Memory Rule H4, the
# fail-stop exit (a forked child) and the TCP close probe.
add_executable(mirage_tp2_serving_test tests/session_replica_test.cpp)
target_link_libraries(mirage_tp2_serving_test PRIVATE mirage_tp2_serving mirage_deepseek_v41_prefill_driver)
target_compile_options(mirage_tp2_serving_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
add_test(NAME mirage_tp2_serving_test COMMAND mirage_tp2_serving_test)
set_tests_properties(mirage_tp2_serving_test PROPERTIES TIMEOUT 60)

# Host-only: the speculative-decoding drafter (prompt lookup with truncation,
# against a direct scan) and the acceptance rule (speculation.hpp).
add_executable(mirage_tp2_speculation_test tests/speculation_test.cpp)
target_link_libraries(mirage_tp2_speculation_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_tp2_speculation_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_tp2_speculation_test COMMAND mirage_tp2_speculation_test)
set_tests_properties(mirage_tp2_speculation_test PROPERTIES TIMEOUT 60)

# Separate process: global allocation tracking measures real lookup/slot state.
add_executable(mirage_tp2_lookup_memory_test tests/lookup_memory_test.cpp)
target_link_libraries(mirage_tp2_lookup_memory_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_tp2_lookup_memory_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_tp2_lookup_memory_test COMMAND mirage_tp2_lookup_memory_test)
set_tests_properties(mirage_tp2_lookup_memory_test PROPERTIES TIMEOUT 120)

# Actual authenticated TCP health replies and fail-closed protocol faults.
add_executable(mirage_tp2_memory_protocol_test tests/memory_protocol_test.cpp)
target_link_libraries(mirage_tp2_memory_protocol_test PRIVATE mirage_tp2_serving mirage_deepseek_v41_pipeline_serving)
target_compile_options(mirage_tp2_memory_protocol_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
add_test(NAME mirage_tp2_memory_protocol_test COMMAND mirage_tp2_memory_protocol_test)
set_tests_properties(mirage_tp2_memory_protocol_test PROPERTIES TIMEOUT 30)

add_executable(mirage_tp2_joint_protocol_test tests/joint_protocol_test.cpp)
target_link_libraries(mirage_tp2_joint_protocol_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_tp2_joint_protocol_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
add_test(NAME mirage_tp2_joint_protocol_test COMMAND mirage_tp2_joint_protocol_test)
set_tests_properties(mirage_tp2_joint_protocol_test PROPERTIES TIMEOUT 30)

# Host-only: the R4 rank-ordered fold (r4_fold.hpp, shared with the CUDA
# kernel) against an independent reference, world 2..8, special values.
add_executable(mirage_tp2_r4_fold_test tests/r4_fold_test.cpp)
target_link_libraries(mirage_tp2_r4_fold_test PRIVATE mirage_tp2_serving)
target_compile_options(mirage_tp2_r4_fold_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_tp2_r4_fold_test COMMAND mirage_tp2_r4_fold_test)
set_tests_properties(mirage_tp2_r4_fold_test PROPERTIES TIMEOUT 60)

# Exercise the actual native collective lifecycle with an instrumented peer
# and CPU NCCL C interface. Uses real TP2 deadline helpers; Linux owns the
# socket-close implementation, so no POLLRDHUP compatibility shim is needed.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(mirage_tp2_spmd_lifecycle_test tests/spmd_lifecycle_test.cpp)
  target_include_directories(mirage_tp2_spmd_lifecycle_test BEFORE PRIVATE tests/fake_nccl)
  target_link_libraries(mirage_tp2_spmd_lifecycle_test PRIVATE mirage_tp2_serving)
  target_compile_options(mirage_tp2_spmd_lifecycle_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_tp2_spmd_lifecycle_test COMMAND mirage_tp2_spmd_lifecycle_test)
  set_tests_properties(mirage_tp2_spmd_lifecycle_test PROPERTIES TIMEOUT 10)

  # World 4 on one host: SpmdCollective bootstrap/close proofs/fail-stop over
  # localhost TCP (CPU NCCL interface), loopback R4 collectives, and the
  # SessionStar control plane with three followers over localhost TCP.
  add_executable(mirage_tp2_n_rank_test tests/n_rank_test.cpp)
  target_include_directories(mirage_tp2_n_rank_test BEFORE PRIVATE tests/fake_nccl)
  target_link_libraries(mirage_tp2_n_rank_test PRIVATE mirage_tp2_serving)
  target_compile_options(mirage_tp2_n_rank_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME mirage_tp2_n_rank_test COMMAND mirage_tp2_n_rank_test)
  set_tests_properties(mirage_tp2_n_rank_test PROPERTIES TIMEOUT 60)

  # P1a: SpmdCollective with the RDMA bulk ring (recording rings, CPU NCCL):
  # bootstrap order, routing by payload size, hello disagreement, env parser;
  # coolidle U6: neither builder sets RdmaGatherConfig's idle fields.
  add_executable(mirage_tp2_spmd_bulk_test tests/spmd_bulk_test.cpp)
  target_include_directories(mirage_tp2_spmd_bulk_test BEFORE PRIVATE tests/fake_nccl)
  target_link_libraries(mirage_tp2_spmd_bulk_test PRIVATE mirage_tp2_serving)
  target_compile_options(mirage_tp2_spmd_bulk_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME mirage_tp2_spmd_bulk_test COMMAND mirage_tp2_spmd_bulk_test)
  set_tests_properties(mirage_tp2_spmd_bulk_test PROPERTIES TIMEOUT 60)

  # coolidle A2 (docs/plans/glm-coolidle.md section 11, U1-U3): the RDMA proxies'
  # idle gate (rdma_idle_gate.hpp, a private futex, hence Linux only): the word
  # encoding, EAGAIN, bounded parks, wake_all and a 100k-cycle activate /
  # set_idle stress against a parker; the park policy over a fake clock (linger,
  # sampling, the PARK_MS cap, NAP_US = 0, re-park); the canary's classify,
  # through the policy's own park step.
  add_executable(mirage_tp2_rdma_idle_gate_test tests/rdma_idle_gate_test.cpp)
  target_link_libraries(mirage_tp2_rdma_idle_gate_test PRIVATE mirage_tp2_serving)
  target_compile_options(mirage_tp2_rdma_idle_gate_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_tp2_rdma_idle_gate_test COMMAND mirage_tp2_rdma_idle_gate_test)
  set_tests_properties(mirage_tp2_rdma_idle_gate_test PROPERTIES TIMEOUT 120)

  # Module A3: the NCCL-free socket collective (socket_collective.hpp) at
  # world 4 over localhost TCP (loopback ends 127.0.0.1 <-> 127.0.0.2..4):
  # R4 bit-equal to the r4_fold reference, exact gathers and broadcasts,
  # close proofs, fail-closed shape disagreement and peer death.
  add_executable(mirage_tp2_socket_collective_test tests/socket_collective_test.cpp)
  target_link_libraries(mirage_tp2_socket_collective_test PRIVATE mirage_tp2_serving)
  target_compile_options(mirage_tp2_socket_collective_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME mirage_tp2_socket_collective_test COMMAND mirage_tp2_socket_collective_test)
  set_tests_properties(mirage_tp2_socket_collective_test PROPERTIES TIMEOUT 120)

  # Module S2: the shared-memory mode (MIRAGE_V41_COLLECTIVE=shm,
  # shm_collective.hpp) with four forked rank processes per group (host plans
  # 0,1,2,3 / 0,1|2,3 / uneven / three hosts): R4 bit-equal to the r4_fold
  # reference, exact gathers and broadcasts, fail-closed shape disagreement,
  # abort and rank death, segment hygiene, host plans. `--bench [N]`: per-call
  # latency, socket vs shm (not part of ctest). Needs >= 512 MiB of /dev/shm
  # (four 64 MiB segments per group; Docker's default --shm-size is 64 MiB).
  add_executable(mirage_tp2_shm_collective_test tests/shm_collective_test.cpp)
  target_link_libraries(mirage_tp2_shm_collective_test PRIVATE mirage_tp2_serving)
  target_compile_options(mirage_tp2_shm_collective_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME mirage_tp2_shm_collective_test COMMAND mirage_tp2_shm_collective_test)
  set_tests_properties(mirage_tp2_shm_collective_test PROPERTIES TIMEOUT 300)

  # Module S4: the stream-ordered mode (MIRAGE_V41_COLLECTIVE=stream) with
  # four forked rank processes and emulated streams (stream_emulation.hpp):
  # bits against the r4_fold reference with every call enqueued ahead, the
  # slot ring under back-pressure on two streams, the M = 2 proxies, and the
  # failure paths (shape disagreement from each rank, abort, death, stall):
  # every rank fails within seconds and no output is written. Needs >= 512 MiB
  # of /dev/shm.
  add_executable(mirage_tp2_stream_collective_test tests/stream_collective_test.cpp)
  target_link_libraries(mirage_tp2_stream_collective_test PRIVATE mirage_tp2_serving)
  target_compile_options(mirage_tp2_stream_collective_test PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME mirage_tp2_stream_collective_test COMMAND mirage_tp2_stream_collective_test)
  set_tests_properties(mirage_tp2_stream_collective_test PROPERTIES TIMEOUT 600)
endif()
