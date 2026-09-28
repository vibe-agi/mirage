#pragma once
#include "mirage/kernel_plugin.hpp"
namespace mirage::backends::qwen3_moe_resident::gqa_detail {
KernelStatusV1 prepare() noexcept;
KernelStatusV1 execute(const ResidentLaunchV1&) noexcept;
}
