#pragma once
// Host-side numerical evidence shared by the assembly and CUDA component gates.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve {
enum class GateValueKind { bytes, bf16, fp32 };
enum class GateStateKind { window, compressor_tail, compressed_kv, index_keys, integer };
struct GateNumericExtent final {
  GateValueKind kind{GateValueKind::bytes};
  std::size_t live_bytes{}; // trailing canaries/sentinels remain byte-only
};
inline GateNumericExtent joint_state_numeric_extent(GateStateKind state, std::size_t bytes,
    std::size_t row_bytes, std::uint64_t position, unsigned ratio=1) {
  if(!row_bytes || bytes%row_bytes || !ratio) throw std::runtime_error("joint state geometry differs");
  // Synthetic ratio-1 component fixtures also allocate unused tail buffers.
  // Their bytes are canaries; only the ratio-2 compressor owns numeric tails.
  if(state==GateStateKind::integer || (state==GateStateKind::compressor_tail && ratio!=2)) return {};
  const auto capacity=bytes/row_bytes;
  const auto rows=state==GateStateKind::compressed_kv || state==GateStateKind::index_keys?
      position/ratio:position;
  return {state==GateStateKind::compressor_tail?GateValueKind::fp32:GateValueKind::bf16,
          static_cast<std::size_t>(std::min<std::uint64_t>(capacity,rows))*row_bytes};
}
struct GateComparison final {
  std::size_t mismatch_bytes{},nonfinite_values{};
  std::uint64_t expected_hash{1469598103934665603ULL},actual_hash{1469598103934665603ULL};
  [[nodiscard]] std::size_t failures() const {return mismatch_bytes+nonfinite_values;}
};
inline GateComparison compare_joint_gate_bytes(std::span<const std::byte> actual,
    std::span<const std::byte> expected, GateNumericExtent numeric,
    std::string_view label, std::ostream& out) {
  const std::size_t element=numeric.kind==GateValueKind::fp32?4:numeric.kind==GateValueKind::bf16?2:1;
  if(actual.size()!=expected.size() || numeric.live_bytes>actual.size() || numeric.live_bytes%element)
    throw std::runtime_error("joint gate comparison extent differs");
  GateComparison result;
  for(std::size_t i=0;i<actual.size();++i) {
    const auto a=std::to_integer<unsigned>(actual[i]),b=std::to_integer<unsigned>(expected[i]);
    result.expected_hash=(result.expected_hash^b)*1099511628211ULL;
    result.actual_hash=(result.actual_hash^a)*1099511628211ULL;
    if(a!=b) {
      if(result.mismatch_bytes<8) out << " mismatch=" << label << ':' << i << ':' << b << ':' << a;
      ++result.mismatch_bytes;
    }
  }
  for(std::size_t i=0;numeric.kind!=GateValueKind::bytes && i<numeric.live_bytes;i+=element) {
    // Inspect exponent bits without evaluating floats (including signaling NaNs)
    // or assuming the downloaded byte buffers satisfy floating-point alignment.
    std::uint32_t a{},b{},mask{};
    if(numeric.kind==GateValueKind::fp32) {
      std::memcpy(&a,actual.data()+i,4);std::memcpy(&b,expected.data()+i,4);
      mask=0x7f800000U;
    } else {
      std::uint16_t a16{},b16{};
      std::memcpy(&a16,actual.data()+i,2);std::memcpy(&b16,expected.data()+i,2);
      a=a16;b=b16;mask=0x7f80U;
    }
    if((a&mask)==mask || (b&mask)==mask) {
      if(result.nonfinite_values<8) out << " nonfinite=" << label << ':' << i
          << ":expected_bits=" << b << ":actual_bits=" << a;
      ++result.nonfinite_values;
    }
  }
  out << " buffer=" << label << " bytes=" << actual.size() << " numeric_bytes=" << numeric.live_bytes
      << " expected_hash=" << result.expected_hash << " actual_hash=" << result.actual_hash
      << " mismatch_bytes=" << result.mismatch_bytes << " nonfinite=" << result.nonfinite_values;
  return result;
}
}
