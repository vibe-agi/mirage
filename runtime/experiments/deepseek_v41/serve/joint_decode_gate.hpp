#pragma once
#include "prefill_bindings.hpp"
namespace mirage::experiments::deepseek_v41::serve {
// Finite four-bank assembly proof. Width eight is a component-only obligation.
int run_joint_decode_gate_main(const PrefillGateInputs&, std::ostream&);
}
