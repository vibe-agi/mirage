#pragma once
// Test compile only, included before cuda_runtime_api.cpp, NOT the test TU.
// Trace the external POSIX allocation boundary while still using real malloc
// storage. Production uses ::posix_memalign and ::free; std is not changed.
#include <cstdlib>
extern "C" int mirage_policy_fake_posix_memalign(void**,std::size_t,std::size_t) noexcept;
extern "C" void mirage_policy_fake_free(void*) noexcept;
#define posix_memalign mirage_policy_fake_posix_memalign
#define free mirage_policy_fake_free
