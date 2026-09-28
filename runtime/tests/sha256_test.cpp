#include "sha256.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::atomic_bool armed{false};
std::atomic_size_t allocations{0};
void* tracked_malloc(std::size_t n, const char*, int) {
  if (armed.load()) ++allocations;
  return std::malloc(n);
}
void* tracked_realloc(void* p, std::size_t n, const char*, int) {
  if (armed.load()) ++allocations;
  return std::realloc(p, n);
}
void tracked_free(void* p, const char*, int) {
  if (armed.load()) ++allocations;
  std::free(p);
}

std::string hex(const std::array<std::byte, 32>& bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result(64, '0');
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const auto b = std::to_integer<unsigned>(bytes[i]);
    result[2*i] = digits[b >> 4]; result[2*i+1] = digits[b & 15];
  }
  return result;
}

template<class Error, class Operation>
void rejects(Operation operation) {
  try { operation(); } catch (const Error&) { return; }
  throw std::runtime_error("invalid SHA lifecycle/input accepted");
}

void padding_and_allocation_contract() {
  struct Vector { std::size_t bytes; const char* sha; };
  // SHA-256 padding edges plus the NIST million-a vector. The boundary
  // constants were independently calculated with Python hashlib before the
  // implementation changed; tests never derive expected output from OpenSSL.
  constexpr Vector vectors[]{
    {55, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
    {56, "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
    {63, "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"},
    {64, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
    {65, "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"},
    {1'000'000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"}};
  for (const auto& vector : vectors) {
    std::vector<std::byte> input(vector.bytes + 1, std::byte{'a'});
    const auto* unaligned = input.data() + 1;
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{17}, std::size_t{64}, vector.bytes}) {
      allocations = 0; armed = true;
      mirage::detail::Sha256 state;
      state.update(nullptr, 0);
      for (std::size_t offset = 0; offset < vector.bytes;) {
        const auto n = std::min(chunk, vector.bytes - offset);
        state.update(unaligned + offset, n);
        offset += n;
      }
      const auto digest = state.finish();
      armed = false;
      require(allocations.load() == 0, "OpenSSL allocated during init/update/final");
      require(hex(digest) == vector.sha, "unaligned/padding/chunked SHA differs");
      rejects<std::logic_error>([&] { state.update(nullptr, 0); });
      rejects<std::logic_error>([&] { (void)state.finish(); });
    }
  }
  mirage::detail::Sha256 state;
  const std::byte a{'a'};
  rejects<std::invalid_argument>([&] { state.update(nullptr, 1); });
  if constexpr (SIZE_MAX > UINT64_MAX / 8U) {
    rejects<std::overflow_error>([&] { state.update(&a, UINT64_MAX / 8U + 1); });
    state.update(&a, 1);
    rejects<std::overflow_error>([&] { state.update(&a, UINT64_MAX / 8U); });
    require(hex(state.finish()) ==
      "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
      "rejected update changed hash state");
  }
}

}  // namespace

int main() {
  try {
    // Observe C allocation inside the actual library, not only C++ new. The
    // deliberate allocation proves this guard is sensitive before it is used.
    require(CRYPTO_set_mem_functions(tracked_malloc, tracked_realloc, tracked_free) == 1,
            "OpenSSL allocation hooks installed too late");
    armed = true;
    void* negative = OPENSSL_malloc(1);
    const bool allocated = negative != nullptr;
    OPENSSL_free(negative);
    armed = false;
    require(allocated && allocations.load() >= 2, "OpenSSL allocation guard ineffective");
    padding_and_allocation_contract();
    require(mirage::detail::sha256_hex("") ==
                "e3b0c44298fc1c149afbf4c8996fb924"
                "27ae41e4649b934ca495991b7852b855",
            "empty SHA-256 differs");
    require(mirage::detail::sha256_hex("abc") ==
                "ba7816bf8f01cfea414140de5dae2223"
                "b00361a396177a9cb410ff61f20015ad",
            "abc SHA-256 differs");
    mirage::detail::Sha256 incremental;
    const std::string left = "a";
    const std::string right = "bc";
    incremental.update(reinterpret_cast<const std::byte*>(left.data()),
                       left.size());
    incremental.update(reinterpret_cast<const std::byte*>(right.data()),
                       right.size());
    const auto bytes = incremental.finish();
    constexpr char digits[] = "0123456789abcdef";
    std::string encoded(bytes.size() * 2, '0');
    for (std::size_t index = 0; index < bytes.size(); ++index) {
      const auto value = std::to_integer<unsigned char>(bytes[index]);
      encoded[index * 2] = digits[value >> 4U];
      encoded[index * 2 + 1] = digits[value & 0x0fU];
    }
    require(encoded == mirage::detail::sha256_hex("abc"),
            "incremental SHA-256 differs");
    std::cout << "sha256 tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    armed = false;
    std::cerr << "sha256 test: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
