// SPDX-License-Identifier: Apache-2.0
// Host FP16 <-> fp32 conversion (exact; round to nearest even) and a libm-free random generator for
// the CPU-only KV codec tests. No CUDA headers, so the tests also build with a plain C++20 compiler.
#pragma once

#include <cstdint>
#include <cstring>

namespace onecat::test {

inline float h2f(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
  uint32_t f;
  if (e == 31) {
    f = s | 0x7F800000u | m << 13;
  } else if (e != 0) {
    f = s | (e + 112) << 23 | m << 13;
  } else {  // zero or subnormal: m * 2^-24 is exact in fp32
    const float v = static_cast<float>(m) * 5.9604644775390625e-8f;
    std::memcpy(&f, &v, 4);
    f |= s;
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

inline uint16_t f2h(float x) {
  uint32_t f;
  std::memcpy(&f, &x, 4);
  const uint32_t s = (f >> 16) & 0x8000u, e = (f >> 23) & 0xFFu, m = f & 0x7FFFFFu;
  if (e == 0xFFu) return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x200u : 0u));
  const int32_t he = static_cast<int32_t>(e) - 112;
  if (he >= 31) return static_cast<uint16_t>(s | 0x7C00u);
  uint32_t q, rem, half;
  if (he <= 0) {
    if (he < -10) return static_cast<uint16_t>(s);
    const uint32_t mm = m | 0x800000u, sh = static_cast<uint32_t>(14 - he);
    q = mm >> sh;
    rem = mm & ((1u << sh) - 1u);
    half = 1u << (sh - 1);
  } else {
    q = (static_cast<uint32_t>(he) << 10) | (m >> 13);
    rem = m & 0x1FFFu;
    half = 0x1000u;
  }
  if (rem > half || (rem == half && (q & 1u))) ++q;  // a carry into the exponent or inf is correct
  return static_cast<uint16_t>(s | q);
}

struct Rng {  // splitmix64
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  double gauss() {  // Irwin-Hall, 12 uniforms: same rows on every machine
    double a = 0.0;
    for (int i = 0; i < 12; ++i) a += uni();
    return a - 6.0;
  }
};

}  // namespace onecat::test
