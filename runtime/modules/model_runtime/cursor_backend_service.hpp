#pragma once
#include "session_backend_service.hpp"

namespace mirage::model_service {
// Explicit schema3 operations on the model thread. The caller tears down its
// lane/pair on any exception; this service never recovers resident state.
// Empty EOF cancels remaining bookkeeping without model work.
void serve_cursor_stdio(SessionEngine& engine, const SessionBackendInfo& info, std::istream& input,
                        std::ostream& output);
void serve_joint_cursor_stdio(SessionEngine& engine, JointExecutor& executor,
                              const SessionBackendInfo& info, std::istream& input,
                              std::ostream& output);
}  // namespace mirage::model_service
