// DSpark drafter resident kernels, launches (module M3b: M3b-attn's window append and
// block attention, M3b-glue's five small nodes at the end). Included by plugin.cpp
// inside its anonymous namespace after launch_attention_local, whose helpers
// (launch_kernel, launch_act_quant, launch_fp8_gemm, launch_hc_pre, the cuBLAS
// handle) and device twins (act_quant, wo_a gemvx, fp8 gemv M = 1, sparse
// attention split, widen / narrow) it composes; the row-position kernels are
// cuda/dspark_v41.cu. Node contracts: plugin_dspark_nodes_v41.inc.
//
// Official arithmetic (inference/model.py DSparkAttention.forward, the reference
// runtime/experiments/deepseek_v41/official_reference/dspark_reference.py):
//   append_main: main_kv_s = act_quant(rope(kv_norm_s(wkv_s(main_x)), q)) into ring
//                slot q mod 128 of every stage s, slot_position[q mod 128] = q + 1;
//   block:       hc_mixes / hc_pre / attn_norm, q = rope(wq_b(q_norm(wq_a(h))), P+1+i),
//                block kv_i = act_quant(rope(kv_norm(wkv(h_i)), P+1+i)), sparse_attn
//                over [ring slots of (P-128, P]; the 5 block rows] (non-causal), inverse
//                RoPE, act_quant, wo_a groups, wo_b (K split, FP32 R4 all-reduce,
//                BF16), hc_post.
// Every projection is the target's kernel over 5 (or E) rows: the fp8_gemm
// cubins are row-invariant (grid.y covers 32 rows each), the glue kernels take
// a row grid, the twins take a row count. Drafts are not bit-gated against the
// official stack; every row is nevertheless the target's C1 arithmetic. M11: at 2..8
// rows the FP8 GEMMs (q_a, q_b, kv, wo_b, the append's kv) run the few-row twin of
// the verify span (same bits, B read once; MIRAGE_V41_DSPARK_GEMV_ROWS=0 = the cubin).

constexpr auto dspark_invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
constexpr auto dspark_failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
constexpr auto dspark_success = static_cast<std::int32_t>(KernelStatusV1::success);

// fp8_gemm_kernel__kernel over `rows` rows (grid.y = 32-row blocks, as the prefill's
// row launcher); one row takes the M = 1 twin like the decode.
bool launch_dspark_fp8_gemm(const ResidentInstance& instance, CUfunction function,
                            CUdeviceptr input, CUdeviceptr weight, CUdeviceptr output,
                            CUdeviceptr input_scale, CUdeviceptr weight_scale, unsigned tiles,
                            std::size_t k, int rows, CUstream stream) noexcept {
  if (rows < 1) return false;
  if (rows == 1)
    return launch_fp8_gemm(instance, function, input, weight, output, input_scale, weight_scale,
                           tiles, k, stream, 1);
  std::array<void*, 6> arguments{&input, &weight, &output, &input_scale, &weight_scale, &rows};
  return launch_kernel(function, tiles, static_cast<unsigned>((rows + 31) / 32), 1, 128, 1, 1,
                       10240, stream, arguments.data(), nullptr) == CUDA_SUCCESS;
}

// M11: 2..8 rows of an attention FP8 GEMM (n = tiles x 128 columns, K = k) on the decode
// M = 1 twin's schedule with the rows in the MMA row slots (cuda/prefill_gemv_rows_v41.cu:
// per element the cubin's chain, so every row equals the cubin's and fp8_gemv_m1's bits;
// B is read once by n / 32 CTAs instead of the cubin's n / 128). Output row r at
// output + r * ldc (BF16 elements). Returns false with nothing launched when the
// instance keeps the cubin (MIRAGE_V41_DSPARK_GEMV_ROWS=0), for one row (the M = 1
// twin's path) and for a shape / alignment the kernel declines; `failed` is set when
// a launch was attempted and failed.
bool launch_dspark_gemv_rows(const ResidentInstance& instance, CUdeviceptr input, CUdeviceptr weight,
                             CUdeviceptr output, CUdeviceptr input_scale, CUdeviceptr weight_scale,
                             int n, std::size_t k, long long ldc, int rows, CUstream stream,
                             bool& failed) noexcept {
  failed = false;
  if (!instance.dspark_gemv_rows || instance.aot_fp8_gemm || rows < 2 || rows > 8) return false;
  const cudaError_t status = mirage_v41_prefill::fp8_gemv_rows(
      reinterpret_cast<const void*>(input), reinterpret_cast<const void*>(input_scale),
      reinterpret_cast<const void*>(weight), reinterpret_cast<const void*>(weight_scale),
      reinterpret_cast<void*>(output), ldc, n, 0, rows, n, static_cast<int>(k),
      reinterpret_cast<cudaStream_t>(stream));
  if (status == cudaErrorInvalidValue) return false;  // declined before any launch
  failed = status != cudaSuccess;
  return !failed;
}

// The drafter's dense [rows][tiles x 128] FP8 GEMM: the few-row twin when it takes the
// shape, else the cubin / M = 1 path above (identical bits).
bool launch_dspark_gemm(const ResidentInstance& instance, CUfunction function, CUdeviceptr input,
                        CUdeviceptr weight, CUdeviceptr output, CUdeviceptr input_scale,
                        CUdeviceptr weight_scale, unsigned tiles, std::size_t k, int rows,
                        CUstream stream) noexcept {
  const int n = static_cast<int>(tiles * 128U);
  bool failed = false;
  if (launch_dspark_gemv_rows(instance, input, weight, output, input_scale, weight_scale, n, k, n, rows,
                              stream, failed))
    return true;
  return !failed && launch_dspark_fp8_gemm(instance, function, input, weight, output, input_scale,
                                           weight_scale, tiles, k, rows, stream);
}

// glue deepseek_v41_rmsnorm, one 512-thread CTA per row (any row count; in place allowed).
bool launch_dspark_rmsnorm(const ResidentInstance& instance, CUdeviceptr input, CUdeviceptr weight,
                           CUdeviceptr output, int elements, int rows, CUstream stream) noexcept {
  std::array<void*, 4> arguments{&input, &weight, &output, &elements};
  return launch_kernel(instance.rmsnorm, static_cast<unsigned>(rows), 1, 1, 512, 1, 1, 0, stream,
                       arguments.data(), nullptr) == CUDA_SUCCESS;
}

// launch_mhc over `rows` rows: bf16 -> fp32, the cuBLAS projection (24 x rows x
// 20480, pedantic), scale_mhc (one CTA per row), the admitted Sinkhorn cubin.
bool launch_dspark_mhc(ResidentInstance& instance, CUdeviceptr hidden_rows, CUdeviceptr function_weight,
                       CUdeviceptr scale, CUdeviceptr base, CUdeviceptr flat, CUdeviceptr mixes,
                       CUdeviceptr pre, CUdeviceptr post, CUdeviceptr comb, int rows,
                       CUstream stream) noexcept {
  int convert_elements = rows * 20480;
  std::array<void*, 3> convert_arguments{&hidden_rows, &flat, &convert_elements};
  if (launch_kernel(instance.bf16_to_fp32, static_cast<unsigned>((convert_elements + 255) / 256), 1, 1,
                    256, 1, 1, 0, stream, convert_arguments.data(), nullptr) != CUDA_SUCCESS)
    return false;
  const float alpha = 1.0F, beta = 0.0F;
  if (dspark_mhc_rows_on(instance)) {  // M11 opt-in: the decode's one-row order per row
    if (!launch_dspark_mhc_dot_rows(instance, function_weight, flat, mixes, rows, stream)) return false;
  } else if (dspark_mhc_sn_on(instance)) {  // the cuBLAS n = 5 order, bit for bit, in 48 CTAs
    if (!launch_dspark_mhc_dot_sn(instance, function_weight, flat, mixes, rows, stream)) return false;
  } else if (cublasGemmEx(instance.blas, CUBLAS_OP_T, CUBLAS_OP_N, 24, rows, 20480, &alpha,
                          reinterpret_cast<const void*>(function_weight), CUDA_R_32F, 20480,
                          reinterpret_cast<const void*>(flat), CUDA_R_32F, 20480, &beta,
                          reinterpret_cast<void*>(mixes), CUDA_R_32F, 24, CUBLAS_COMPUTE_32F_PEDANTIC,
                          CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  int flat_elements = 20480;
  std::array<void*, 3> scale_arguments{&flat, &mixes, &flat_elements};
  if (launch_kernel(instance.scale_mhc, static_cast<unsigned>(rows), 1, 1, 512, 1, 1, 0, stream,
                    scale_arguments.data(), nullptr) != CUDA_SUCCESS)
    return false;
  std::array<void*, 7> split_arguments{&comb, &base, &scale, &mixes, &post, &pre, &rows};
  return launch_kernel(instance.mhc, static_cast<unsigned>(rows), 1, 1, 64, 1, 1, 96, stream,
                       split_arguments.data(), nullptr) == CUDA_SUCCESS;
}

// deepseek_v41.dspark_window_append.v1: rows 0..E-1 of main_x (E = tokens) are the
// committed positions P-E+1 .. P (P = position); per stage the kv projection, kv_norm,
// RoPE at the row's position, the in-place act_quant, then the scatter into the
// ring slots q mod 128 and (once) the slot map. Replicated work on every rank.
std::int32_t launch_dspark_window_append(ResidentInstance& instance, const ResidentLaunchV1& request,
                                         CUstream stream) noexcept {
  const auto* descriptor = request.descriptor;
  const std::size_t rows = request.tokens;
  const std::uint64_t anchor = request.position;
  if (rows < 1 || rows > dspark_window || anchor + 1 < rows ||
      anchor > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 2 * dspark_window ||
      request.inputs == nullptr || request.mutable_state == nullptr ||
      request.resident_operands == nullptr || request.workspace == nullptr ||
      reinterpret_cast<std::uintptr_t>(request.workspace) % 256 != 0 ||
      reinterpret_cast<std::uintptr_t>(request.stream) <= 2)
    return dspark_invalid;
  const long long first = static_cast<long long>(anchor) - static_cast<long long>(rows) + 1;
  const int count = static_cast<int>(rows);
  const auto operand = [&](std::size_t index) {
    return reinterpret_cast<CUdeviceptr>(request.resident_operands[index]);
  };
  const std::lock_guard lock(instance.submission);
  const auto base = reinterpret_cast<std::uintptr_t>(request.workspace);
  WorkspaceCursor cursor{base, base + descriptor->workspace_bytes};
  const CUdeviceptr input_fp8 = cursor.take(rows * hidden);
  const CUdeviceptr input_scale = cursor.take(rows * (hidden / 32));
  const CUdeviceptr kv_rows = cursor.take(rows * dspark_head_dim * 2);
  const CUdeviceptr kv_scale = cursor.take(rows * (dspark_head_dim / 32));
  if (input_fp8 == 0 || input_scale == 0 || kv_rows == 0 || kv_scale == 0) return dspark_failure;
  const CUdeviceptr main_x = reinterpret_cast<CUdeviceptr>(request.inputs[0]);
  auto* slot_position = static_cast<long long*>(request.mutable_state[dspark_stages]);
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  bool ok = launch_act_quant(instance.quant_hidden, main_x, input_fp8, input_scale,
                             static_cast<unsigned>(hidden / 32), stream, count);
  for (std::size_t stage = 0; ok && stage < dspark_stages; ++stage) {
    const CUdeviceptr ring = reinterpret_cast<CUdeviceptr>(request.mutable_state[stage]);
    ok = launch_dspark_gemm(instance, instance.kv, input_fp8, operand(3 * stage), kv_rows, input_scale,
                            operand(3 * stage + 1), 4, hidden, count, stream) &&
         launch_dspark_rmsnorm(instance, kv_rows, operand(3 * stage + 2), kv_rows,
                               static_cast<int>(dspark_head_dim), count, stream) &&
         mirage_v41_dspark_rope_rows(reinterpret_cast<void*>(kv_rows),
                                     static_cast<long long>(dspark_head_dim), 1, first, count, 0,
                                     cuda_stream) == cudaSuccess &&
         launch_act_quant(instance.quant_kv_inplace, kv_rows, kv_rows, kv_scale,
                          static_cast<unsigned>(dspark_head_dim / 32), stream, count) &&
         mirage_v41_dspark_window_scatter(reinterpret_cast<const void*>(kv_rows), count, first,
                                          reinterpret_cast<void*>(ring),
                                          stage + 1 == dspark_stages ? slot_position : nullptr,
                                          cuda_stream) == cudaSuccess;
  }
  return ok ? dspark_success : dspark_failure;
}

// The strided-to-dense device copy of `rows` q rows (heads x 512 BF16 each) out of the
// q_b cubin's row stride.
CUDA_MEMCPY2D q_compaction(CUdeviceptr dense, CUdeviceptr wide, int heads, std::size_t wide_stride,
                           int rows) noexcept {
  CUDA_MEMCPY2D copy{};
  copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.srcDevice = wide;
  copy.srcPitch = wide_stride * 2;
  copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.dstDevice = dense;
  copy.dstPitch = static_cast<std::size_t>(heads) * 512 * 2;
  copy.WidthInBytes = copy.dstPitch;
  copy.Height = static_cast<std::size_t>(rows);
  return copy;
}

// deepseek_v41.dspark_attention.tp4_local.v1: one DSparkBlock's attention over the
// B = 5 block rows at positions P+1 .. P+5 (P = position; tokens is E and not a row
// count here) on this rank's 16 heads, 2 o-groups and wo_b K slice; the keys are
// the valid ring slots plus the 5 block rows (non-causal). Outputs: hc_post'ed
// hidden [5, 4, 5120] and the attention pre-mix [5, 4].
std::int32_t launch_dspark_attention(ResidentInstance& instance, const ResidentLaunchV1& request,
                                     CUstream stream) noexcept {
  const auto* descriptor = request.descriptor;
  const std::uint64_t anchor = request.position;
  if (instance.world != 4 || request.tokens < 1 || request.tokens > dspark_window ||
      anchor > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 2 * dspark_window ||
      request.inputs == nullptr || request.outputs == nullptr || request.mutable_state == nullptr ||
      request.resident_operands == nullptr || request.workspace == nullptr ||
      reinterpret_cast<std::uintptr_t>(request.workspace) % 256 != 0 ||
      reinterpret_cast<std::uintptr_t>(request.stream) <= 2 || instance.aot_fp8_gemm)
    return dspark_invalid;
  constexpr int rows = static_cast<int>(dspark_block);
  const TpShard shard = tp_shard(4);
  const int heads = static_cast<int>(shard.heads);                 // 16
  const auto o_rows = static_cast<std::size_t>(shard.o_rows());   // 2,048: wo_b's K slice
  const auto at = attention_operands(false, false, false);
  const long long first_row = static_cast<long long>(anchor) + 1;  // block row 0's position
  const int topk = mirage_v41_dspark_window_list_length(static_cast<long long>(anchor), rows);
  const auto operand = [&](std::size_t index) {
    return reinterpret_cast<CUdeviceptr>(request.resident_operands[index]);
  };
  const auto& activation = instance.activation;
  const std::lock_guard lock(instance.submission);
  if (cublasSetStream(instance.blas, reinterpret_cast<cudaStream_t>(stream)) != CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(instance.blas, request.workspace, small_blas_workspace) != CUBLAS_STATUS_SUCCESS)
    return dspark_failure;
  const auto base = reinterpret_cast<std::uintptr_t>(request.workspace);
  WorkspaceCursor cursor{base + small_blas_workspace, base + descriptor->workspace_bytes};
  const CUdeviceptr flat = cursor.take(rows * 20480 * 4);
  const CUdeviceptr mixes = cursor.take(rows * 24 * 4);
  const CUdeviceptr post = cursor.take(rows * 4 * 4);
  const CUdeviceptr comb = cursor.take(rows * 16 * 4);
  const CUdeviceptr attention_input = cursor.take(rows * hidden * 2);
  const CUdeviceptr attention_norm = cursor.take(rows * hidden * 2);
  const CUdeviceptr input_fp8 = cursor.take(rows * hidden);
  const CUdeviceptr input_scale = cursor.take(rows * 160);
  const CUdeviceptr q_a = cursor.take(rows * 1280 * 2);
  const CUdeviceptr q_norm = cursor.take(rows * 1280 * 2);
  const CUdeviceptr q_fp8 = cursor.take(rows * 1280);
  const CUdeviceptr q_scale = cursor.take(rows * 40);
  // The admitted q_b cubin bakes the TP2 row stride (16,384 = 32 heads x 512): its
  // M-row output is compacted into the [rows][16][512] layout the twins read.
  constexpr std::size_t q_b_row_stride = 16384;
  const CUdeviceptr q_wide = cursor.take(rows * q_b_row_stride * 2);
  const CUdeviceptr q = cursor.take(rows * heads * 512 * 2);
  const CUdeviceptr attended = cursor.take(rows * heads * 512 * 2);
  const CUdeviceptr kv_block = cursor.take(rows * dspark_head_dim * 2);
  const CUdeviceptr kv_scale = cursor.take(rows * 16);
  const CUdeviceptr list = cursor.take(static_cast<std::size_t>(rows) * static_cast<std::size_t>(topk) * 4);
  const CUdeviceptr o_lora = cursor.take(rows * o_rows * 2);
  const CUdeviceptr o_fp8 = cursor.take(rows * o_rows);  // also the 1017 Q/DQ's temporary scales
  const CUdeviceptr o_scale = cursor.take(rows * (o_rows / 32));
  const CUdeviceptr partial = cursor.take(rows * hidden * 2);
  const CUdeviceptr partial32 = cursor.take(rows * hidden * 4);
  const unsigned long long scratch_bytes = mirage_v41_sparse_attention_scratch_bytes(rows, topk);
  const CUdeviceptr scratch = cursor.take(static_cast<std::size_t>(scratch_bytes));
  bool ok = flat != 0 && mixes != 0 && post != 0 && comb != 0 && attention_input != 0 &&
            attention_norm != 0 && input_fp8 != 0 && input_scale != 0 && q_a != 0 && q_norm != 0 &&
            q_fp8 != 0 && q_scale != 0 && q_wide != 0 && q != 0 && attended != 0 && kv_block != 0 &&
            kv_scale != 0 &&
            list != 0 && o_lora != 0 && o_fp8 != 0 && o_scale != 0 && partial != 0 && partial32 != 0 &&
            scratch != 0 && topk > 0;
  const CUdeviceptr hidden_input = reinterpret_cast<CUdeviceptr>(request.inputs[0]);
  const CUdeviceptr previous_pre = reinterpret_cast<CUdeviceptr>(request.inputs[1]);
  const CUdeviceptr attention_hidden = reinterpret_cast<CUdeviceptr>(request.outputs[0]);
  const CUdeviceptr attention_pre = reinterpret_cast<CUdeviceptr>(request.outputs[1]);
  const CUdeviceptr ring = reinterpret_cast<CUdeviceptr>(request.mutable_state[0]);
  const auto* slot_position = static_cast<const long long*>(request.mutable_state[1]);
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  // q_b: the few-row twin writes the dense [rows][16][512] q directly (row stride =
  // its N); else the cubin into the TP2-stride staging and the compaction copy.
  const auto q_b_rows = [&] {
    bool failed = false;
    if (launch_dspark_gemv_rows(instance, q_fp8, operand(at.wq_b), q, q_scale, operand(at.wq_b_scale),
                                heads * 512, 1280, static_cast<long long>(heads) * 512, rows, stream, failed))
      return true;
    if (failed) return false;
    const CUDA_MEMCPY2D copy = q_compaction(q, q_wide, heads, q_b_row_stride, rows);
    return launch_dspark_fp8_gemm(instance, instance.q_b, q_fp8, operand(at.wq_b), q_wide, q_scale,
                                  operand(at.wq_b_scale), static_cast<unsigned>(heads * 4), 1280, rows,
                                  stream) &&
           cuMemcpy2DAsync(&copy, stream) == CUDA_SUCCESS;
  };
  // wo_b over this rank's K slice (2,048; no admitted cubin bakes it, aot/tp4_shapes.md):
  // the few-row twin (B read once) or each row on the bit-exact M = 1 twin.
  const auto wo_b_rows = [&] {
    bool failed = false;
    if (launch_dspark_gemv_rows(instance, o_fp8, operand(at.wo_b), partial, o_scale, operand(at.wo_b_scale),
                                static_cast<int>(hidden), o_rows, static_cast<long long>(hidden), rows, stream,
                                failed))
      return true;
    if (failed) return false;
    for (int row = 0; row < rows; ++row) {
      if (mirage_deepseek_v41_fp8_gemv_m1(
              reinterpret_cast<const void*>(o_fp8 + static_cast<CUdeviceptr>(row) * o_rows),
              reinterpret_cast<const void*>(operand(at.wo_b)),
              reinterpret_cast<void*>(partial + static_cast<CUdeviceptr>(row) * hidden * 2),
              reinterpret_cast<const void*>(o_scale + static_cast<CUdeviceptr>(row) * (o_rows / 32)),
              reinterpret_cast<const void*>(operand(at.wo_b_scale)), static_cast<int>(hidden),
              static_cast<int>(o_rows), reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
        return false;
    }
    return true;
  };
  ok = ok &&
       launch_dspark_mhc(instance, hidden_input, operand(0), operand(1), operand(2), flat, mixes,
                         attention_pre, post, comb, rows, stream) &&
       launch_hc_pre(instance.hc_pre, hidden_input, previous_pre, attention_input, stream, rows) &&
       launch_dspark_rmsnorm(instance, attention_input, operand(3), attention_norm,
                             static_cast<int>(hidden), rows, stream) &&
       launch_act_quant(instance.quant_hidden, attention_norm, input_fp8, input_scale, 160, stream,
                        rows) &&
       launch_dspark_gemm(instance, instance.q_a, input_fp8, operand(4), q_a, input_scale, operand(5), 10,
                          hidden, rows, stream) &&
       launch_dspark_rmsnorm(instance, q_a, operand(6), q_norm, 1280, rows, stream) &&
       launch_act_quant(instance.quant_q_lora, q_norm, q_fp8, q_scale, 40, stream, rows) &&
       q_b_rows() &&
       launch_dspark_gemm(instance, instance.kv, input_fp8, operand(at.wkv), kv_block, input_scale,
                          operand(at.wkv_scale), 4, hidden, rows, stream) &&
       launch_dspark_rmsnorm(instance, kv_block, operand(at.kv_norm), kv_block,
                             static_cast<int>(dspark_head_dim), rows, stream) &&
       mirage_v41_dspark_rope_rows(reinterpret_cast<void*>(q), static_cast<long long>(heads) * 512,
                                   heads, first_row, rows, 0, cuda_stream) == cudaSuccess &&
       mirage_v41_dspark_rope_rows(reinterpret_cast<void*>(kv_block),
                                   static_cast<long long>(dspark_head_dim), 1, first_row, rows, 0,
                                   cuda_stream) == cudaSuccess &&
       launch_act_quant(instance.quant_kv_inplace, kv_block, kv_block, kv_scale, 16, stream, rows) &&
       mirage_v41_dspark_window_list(slot_position, static_cast<long long>(anchor), rows, rows,
                                     reinterpret_cast<int*>(list), cuda_stream) == cudaSuccess &&
       // The CSA2 twin over [ring (128 slots); block kv (5 rows)] with the official list:
       // entries < 128 read the ring, 128 + i the block row i.
       mirage_v41_sparse_attention_split_heads(
           heads, reinterpret_cast<const void*>(operand(at.sink)), reinterpret_cast<const void*>(ring),
           static_cast<int>(dspark_window), reinterpret_cast<const void*>(kv_block), rows,
           reinterpret_cast<void*>(attended), reinterpret_cast<const void*>(q),
           reinterpret_cast<const void*>(list), topk, rows, reinterpret_cast<void*>(scratch),
           scratch_bytes, cuda_stream) == cudaSuccess &&
       mirage_v41_dspark_rope_rows(reinterpret_cast<void*>(attended),
                                   static_cast<long long>(heads) * 512, heads, first_row, rows, 1,
                                   cuda_stream) == cudaSuccess &&
       mirage_v41_attention_input_quant_heads(
           reinterpret_cast<void*>(attended), reinterpret_cast<void*>(o_fp8), rows, heads,
           static_cast<std::uint32_t>(activation.attention_profile), cuda_stream) == cudaSuccess &&
       mirage_v41_wo_a_fp8_rows_groups(reinterpret_cast<const void*>(attended),
                                       reinterpret_cast<const void*>(operand(at.wo_a)),
                                       reinterpret_cast<const void*>(operand(at.wo_a_scale)),
                                       reinterpret_cast<void*>(o_lora), rows,
                                       static_cast<int>(shard.groups), cuda_stream) == cudaSuccess &&
       launch_act_quant(instance.quant_o_lora, o_lora, o_fp8, o_scale,
                        static_cast<unsigned>(o_rows / 32), stream, rows) &&
       wo_b_rows();
  // RowParallelLinear at world 4: widen, the FP32 R4 all-reduce, narrow (the target's
  // wo_b fold), then hc_post over the 5 rows.
  auto* partial_fp32 = reinterpret_cast<float*>(partial32);
  const CUdeviceptr attention_output = attention_input;  // consumed; reused for the sum
  ok = ok &&
       mirage_v41_bf16_widen(reinterpret_cast<const void*>(partial), partial_fp32,
                             static_cast<long long>(rows) * static_cast<long long>(hidden),
                             cuda_stream) == cudaSuccess &&
       activation.all_reduce_fp32(activation.tensor_parallel_opaque, partial_fp32, partial_fp32,
                                  rows * hidden, stream) &&
       mirage_v41_fp32_narrow(partial_fp32, reinterpret_cast<void*>(attention_output),
                              static_cast<long long>(rows) * static_cast<long long>(hidden),
                              cuda_stream) == cudaSuccess;
  if (ok) {
    CUdeviceptr value_argument = attention_output;
    CUdeviceptr residual_argument = hidden_input;
    CUdeviceptr post_argument = post;
    CUdeviceptr comb_argument = comb;
    CUdeviceptr output_argument = attention_hidden;
    std::array<void*, 5> post_arguments{&value_argument, &residual_argument, &post_argument,
                                        &comb_argument, &output_argument};
    ok = launch_kernel(instance.hc_post, 80, static_cast<unsigned>(rows), 1, 256, 1, 1, 0, stream,
                       post_arguments.data(), nullptr) == CUDA_SUCCESS;
  }
  ok = release_blas(instance) && ok;
  return ok ? dspark_success : dspark_failure;
}

// ---- M3b-glue launches (cuda/dspark_glue_v41.cu; contracts in plugin_dspark_nodes_v41.inc)
// Each composes this rank's kernel pieces with the official collective through the
// ActivationInput hooks (BF16 R4 all-reduce; all_gather_fp32 carrying BF16 row quarters
// as packed words and the 8-byte (max, index) pairs), in the same stream order on every
// rank. launch_shape is skipped for drafter nodes, so the pointers are checked here.
bool dspark_glue_pointers(const ResidentLaunchV1& launch) noexcept {
  const auto& node = *launch.descriptor;
  const auto aligned = [](const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
  };
  if (launch.inputs == nullptr || launch.outputs == nullptr ||
      reinterpret_cast<std::uintptr_t>(launch.stream) <= 2 ||
      (node.workspace_bytes != 0 && !aligned(launch.workspace, 256)) ||
      (node.resident_operand_count != 0 && launch.resident_operands == nullptr))
    return false;
  for (std::size_t index = 0; index < node.input_count; ++index)
    if (!aligned(launch.inputs[index], 16)) return false;
  for (std::size_t index = 0; index < node.output_count; ++index)
    if (!aligned(launch.outputs[index], 16)) return false;
  for (std::size_t index = 0; index < node.resident_operand_count; ++index)
    if (!aligned(launch.resident_operands[index], 16)) return false;
  return true;
}

// deepseek_v41.dspark_embedding.tp4_local.v1: rows [anchor, noise x 4] from this rank's
// vocab quarter (+0 off the rank), the BF16 R4 all-reduce, pre_mix [1, 0, 0, 0].
// M11: the anchor stays on the device (no host read, no mid-step stream drain): the
// kernel bounds every read (an id outside this rank's rows gives the official +0 row)
// and an anchor outside the vocab fails closed downstream (markov.0 emits -1, a
// negative draft the replica cuts; the serve's anchor is a sampled id, and the drafter
// checks it on the host before the upload). MIRAGE_V41_DSPARK_EMBED_HOST_CHECK=1 reads
// the anchor here and rejects an invalid id, as before M11.
std::int32_t launch_dspark_embedding(ResidentInstance& instance, const ResidentLaunchV1& request,
                                     CUstream stream) noexcept {
  const std::lock_guard lock(instance.submission);
  const auto* anchor = static_cast<const long long*>(request.inputs[0]);
  if (instance.dspark_embed_host_check) {
    long long token{};
    if (cuMemcpyDtoHAsync(&token, reinterpret_cast<CUdeviceptr>(anchor), sizeof(token), stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
      return dspark_failure;
    if (token < 0 || token >= dspark_vocab) return dspark_invalid;
  }
  auto* hidden_output = request.outputs[0];
  if (mirage_v41_dspark_embedding(anchor, MIRAGE_V41_DSPARK_NOISE_TOKEN, request.resident_operands[0],
                                  static_cast<long long>(instance.rank) * dspark_vocab_part, dspark_vocab_part,
                                  hidden_output, static_cast<float*>(request.outputs[1]),
                                  static_cast<int>(dspark_block),
                                  reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
    return dspark_failure;
  const auto& activation = instance.activation;
  return activation.all_reduce_bf16(activation.tensor_parallel_opaque, hidden_output, hidden_output,
                                    dspark_block * 4 * hidden, stream)
             ? dspark_success
             : dspark_failure;
}

// deepseek_v41.dspark_main_proj.tp4_local.v1: tokens is E (1..128 valid rows). act_quant
// of the E rows (the admitted twin), this rank's 1,280 output rows (own FP8 GEMM), the
// BF16 row quarters all-gathered in place (rank-major staging), then main_norm.
std::int32_t launch_dspark_main_proj(ResidentInstance& instance, const ResidentLaunchV1& request,
                                     CUstream stream) noexcept {
  if (request.tokens < 1 || request.tokens > dspark_window) return dspark_invalid;
  const int rows = static_cast<int>(request.tokens);
  auto* workspace = static_cast<std::byte*>(request.workspace);
  auto* fp8 = workspace;
  auto* scales = workspace + dspark_main_fp8_bytes;
  auto* gathered = workspace + dspark_main_gather_offset;
  const std::size_t quarter_words =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(dspark_main_rows) / 2;  // BF16 pairs
  auto* quarter = gathered + static_cast<std::size_t>(instance.rank) * quarter_words * 4;
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  if (mirage_v41_act_quant(request.inputs[0], fp8, scales, rows, static_cast<int>(dspark_main_width),
                           cuda_stream) != cudaSuccess ||
      mirage_v41_dspark_main_proj_rows(fp8, scales, request.resident_operands[0], request.resident_operands[1],
                                       quarter, rows, cuda_stream) != cudaSuccess)
    return dspark_failure;
  const auto& activation = instance.activation;
  if (!activation.all_gather_fp32(activation.tensor_parallel_opaque, quarter, gathered, quarter_words, stream))
    return dspark_failure;
  return mirage_v41_dspark_main_norm_gathered(gathered, request.resident_operands[2], request.outputs[0], rows,
                                              cuda_stream) == cudaSuccess
             ? dspark_success
             : dspark_failure;
}

// deepseek_v41.router_sqrtsoftplus_top3.v1: the drafter Gate over the 5 block rows.
std::int32_t launch_dspark_router(const ResidentLaunchV1& request, CUstream stream) noexcept {
  return mirage_v41_dspark_router_top3(request.inputs[0], request.resident_operands[0],
                                       static_cast<const float*>(request.resident_operands[1]),
                                       static_cast<int*>(request.outputs[0]),
                                       static_cast<float*>(request.outputs[1]), static_cast<int>(dspark_block),
                                       reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
             ? dspark_success
             : dspark_failure;
}

// deepseek_v41.dspark_markov_step.tp4_local.v1 (markov.{i}): the embed row, this rank's
// head quarter + local argmax of logits[i] + bias, the 8-byte pair all-gather, the
// global argmax (ties: the lowest vocab id).
// V2 coupled drafts (MIRAGE_V41_DSPARK_COUPLED=1, ActivationInput::dspark_sampling mode 1):
// the same embed row, bias and greedy pair (+ this rank's biased quarter kept in the
// instance scratch), the 8-byte pair gather, the greedy select (the fallback token), then
// the target's sampler over the drafter's logits through the M7b candidate exchange:
// header + SamplerParams (position = anchor P + 2 + i, the draft's absolute position, as
// the target draws the token at P + 2 + i) -> tp_local -> block gather -> tp_merge
// [-> owner scan + 8-byte slot gather when top_p >= 1, the only case with that path] ->
// the decision's token. Rank-identical: every decision is a function of gathered bytes.
std::int32_t launch_dspark_markov_coupled(ResidentInstance& instance, const ResidentLaunchV1& request, int step,
                                          const DsparkSampling& sampling, CUstream stream) noexcept {
  if (instance.dspark_coupled == 0 || sampling.mode != 1U || !(sampling.temperature > 0.0F)) return dspark_invalid;
  const auto& layout = instance.dspark_coupled_layout;
  const auto* logits_row = static_cast<const float*>(request.inputs[0]) +
                           static_cast<std::size_t>(step) * static_cast<std::size_t>(dspark_vocab);
  auto* workspace = static_cast<std::byte*>(request.workspace);
  auto* pairs = workspace + dspark_markov_pairs_offset;
  auto* pair_slot = pairs + static_cast<std::size_t>(instance.rank) * 8;
  auto* scratch = reinterpret_cast<std::byte*>(instance.dspark_coupled);
  auto* m7b_logits = reinterpret_cast<float*>(scratch);
  auto* params = scratch + layout.params + static_cast<std::size_t>(step) * sizeof(mirage::backends::deepseek_v4_ffn::SamplerParams);
  auto* decision = scratch + layout.decision;
  auto* slots = scratch + layout.slots;
  auto* blocks = scratch + layout.blocks;
  auto* sampler_workspace = scratch + layout.workspace;
  auto* token_out = static_cast<long long*>(request.outputs[0]);
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  const auto& activation = instance.activation;
  const int rank = static_cast<int>(instance.rank);
  const int part = static_cast<int>(dspark_vocab_part);
  const MirageV41DsparkSampling draw{sampling.mode, sampling.temperature, sampling.top_p, sampling.top_k, sampling.seed};
  if (mirage_v41_dspark_markov_local_values(logits_row, static_cast<const long long*>(request.inputs[1]),
                                            request.resident_operands[0], request.resident_operands[1],
                                            static_cast<long long>(instance.rank) * dspark_vocab_part,
                                            request.outputs[1], workspace, pair_slot,
                                            m7b_logits + dspark_coupled_shard_offset, cuda_stream) != cudaSuccess ||
      !activation.all_gather_fp32(activation.tensor_parallel_opaque, pair_slot, pairs, 2, stream) ||
      mirage_v41_dspark_markov_select(pairs, 4, token_out, cuda_stream) != cudaSuccess ||
      mirage_v41_dspark_markov_sample_prepare(pairs, 4, m7b_logits, &draw, request.position + 2U + static_cast<unsigned>(step),
                                              params, cuda_stream) != cudaSuccess ||
      mirage_deepseek_v4_sample_tp_local(m7b_logits, dspark_coupled_shard_offset, part, rank, 4, params,
                                         sampler_workspace, blocks + static_cast<std::size_t>(rank) * layout.block_bytes,
                                         stream) != 0 ||
      !activation.all_gather_fp32(activation.tensor_parallel_opaque,
                                  blocks + static_cast<std::size_t>(rank) * layout.block_bytes, blocks,
                                  layout.block_bytes / 4, stream) ||
      mirage_deepseek_v4_sample_tp_merge(blocks, 4, params, decision, stream) != 0)
    return dspark_failure;
  // The owner scan is reachable only when tau == the total mass: top-k off and top_p >= 1
  // (sampler.hpp step 6; at top_p < 1, tau < the total, which is at least 2^40). The rule
  // reads only the request's parameters, so every rank runs the same collectives.
  if (!(sampling.top_p < 1.0F)) {
    auto* own_slot = slots + static_cast<std::size_t>(instance.rank) * 8;
    if (mirage_deepseek_v4_sample_tp_scan(decision, dspark_coupled_shard_offset, part, rank, sampler_workspace,
                                          own_slot, stream) != 0 ||
        !activation.all_gather_fp32(activation.tensor_parallel_opaque, own_slot, slots, 2, stream) ||
        mirage_deepseek_v4_sample_tp_finish(slots, decision, stream) != 0)
      return dspark_failure;
  }
  return mirage_v41_dspark_markov_sample_finish(decision, token_out, cuda_stream) == cudaSuccess ? dspark_success
                                                                                                 : dspark_failure;
}

std::int32_t launch_dspark_markov(ResidentInstance& instance, const ResidentLaunchV1& request,
                                  CUstream stream) noexcept {
  const int step = dspark_markov_step(request.descriptor->operation_id);
  if (step < 0) return dspark_invalid;
  if (const auto* sampling = instance.activation.dspark_sampling.get(); sampling != nullptr && sampling->mode != 0U)
    return launch_dspark_markov_coupled(instance, request, step, *sampling, stream);
  const auto* logits_row = static_cast<const float*>(request.inputs[0]) +
                           static_cast<std::size_t>(step) * static_cast<std::size_t>(dspark_vocab);
  auto* workspace = static_cast<std::byte*>(request.workspace);
  auto* pairs = workspace + dspark_markov_pairs_offset;
  auto* slot = pairs + static_cast<std::size_t>(instance.rank) * 8;
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  if (mirage_v41_dspark_markov_local(logits_row, static_cast<const long long*>(request.inputs[1]),
                                     request.resident_operands[0], request.resident_operands[1],
                                     static_cast<long long>(instance.rank) * dspark_vocab_part,
                                     request.outputs[1], workspace, slot, cuda_stream) != cudaSuccess)
    return dspark_failure;
  const auto& activation = instance.activation;
  if (!activation.all_gather_fp32(activation.tensor_parallel_opaque, slot, pairs, 2, stream)) return dspark_failure;
  return mirage_v41_dspark_markov_select(pairs, 4, static_cast<long long*>(request.outputs[0]), cuda_stream) ==
                 cudaSuccess
             ? dspark_success
             : dspark_failure;
}

// deepseek_v41.dspark_confidence.v1: inputs [output, ffn_pre, embed.0..4, token.1..5].
std::int32_t launch_dspark_confidence(const ResidentLaunchV1& request, CUstream stream) noexcept {
  MirageV41DsparkConfidenceInputs inputs{};
  for (std::size_t i = 0; i < dspark_block; ++i) {
    inputs.embed_bf16[i] = request.inputs[2 + i];
    inputs.token[i] = static_cast<const long long*>(request.inputs[2 + dspark_block + i]);
  }
  return mirage_v41_dspark_confidence(request.inputs[0], static_cast<const float*>(request.inputs[1]), &inputs,
                                      request.resident_operands[0], static_cast<long long*>(request.outputs[0]),
                                      static_cast<float*>(request.outputs[1]),
                                      reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
             ? dspark_success
             : dspark_failure;
}

// deepseek_v41.dspark_lm_head.tp4_local_bf16.v1 (M12): logits[i][32,320 r + v] for the 5 block
// rows = the BF16 gemvx rows twin over the drafter's own BF16 vocab quarter (one weight read;
// each row is the decode's one-row chain, FP32 over the exact widening of the checkpoint's
// BF16 rows, i.e. the official ParallelHead math). The other quarters of every row are left
// unwritten: the markov.i steps read only this rank's quarter (as M11's FP32 head).
std::int32_t launch_dspark_lm_head(ResidentInstance& instance, const ResidentLaunchV1& request,
                                   CUstream stream) noexcept {
  auto* logits = static_cast<float*>(request.outputs[0]) +
                 static_cast<std::size_t>(instance.rank) * static_cast<std::size_t>(dspark_vocab_part);
  return mirage_v41_lm_head_bf16_rows(request.inputs[0], static_cast<long long>(hidden),
                                      request.resident_operands[0], logits, static_cast<long long>(dspark_vocab),
                                      static_cast<int>(dspark_vocab_part), static_cast<int>(dspark_block),
                                      static_cast<int>(hidden), reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
             ? dspark_success
             : dspark_failure;
}

// deepseek_v41.dspark_lm_head.tp4_local_fp8.v1 (D4, H8): the same logits layout as the M12
// head, from the drafter's FP8 vocab quarter (E4M3 values, UE8M0 32 x 32 scales) through the FP8
// gemvx rows twin (one weight read for the 5 block rows, FP32 accumulation). Drafts are not
// bit-gated; its acceptance was measured (docs/plans/deepseek-v41-d4-drafter-numerics-and-finetune.md).
std::int32_t launch_dspark_lm_head_fp8(ResidentInstance& instance, const ResidentLaunchV1& request,
                                       CUstream stream) noexcept {
  auto* logits = static_cast<float*>(request.outputs[0]) +
                 static_cast<std::size_t>(instance.rank) * static_cast<std::size_t>(dspark_vocab_part);
  return mirage_v41_lm_head_fp8_rows(request.inputs[0], static_cast<long long>(hidden),
                                     request.resident_operands[1], request.resident_operands[2], logits,
                                     static_cast<long long>(dspark_vocab), static_cast<int>(dspark_vocab_part),
                                     static_cast<int>(dspark_block), static_cast<int>(hidden),
                                     reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
             ? dspark_success
             : dspark_failure;
}

std::int32_t launch_dspark(ResidentInstance& instance, const ResidentLaunchV1& request,
                           DsparkKind kind, CUstream stream) noexcept {
  if (!instance.local || instance.world != 4) return dspark_invalid;
  if (dspark_glue(kind) && !dspark_glue_pointers(request)) return dspark_invalid;
  switch (kind) {
    case DsparkKind::window_append: return launch_dspark_window_append(instance, request, stream);
    case DsparkKind::attention: return launch_dspark_attention(instance, request, stream);
    case DsparkKind::embedding: return launch_dspark_embedding(instance, request, stream);
    case DsparkKind::main_proj: return launch_dspark_main_proj(instance, request, stream);
    case DsparkKind::router: return launch_dspark_router(request, stream);
    case DsparkKind::markov: return launch_dspark_markov(instance, request, stream);
    case DsparkKind::confidence: return launch_dspark_confidence(request, stream);
    case DsparkKind::lm_head: return launch_dspark_lm_head(instance, request, stream);
    case DsparkKind::lm_head_fp8: return launch_dspark_lm_head_fp8(instance, request, stream);
    case DsparkKind::none: break;
  }
  return dspark_invalid;
}
