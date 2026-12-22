// SPDX-License-Identifier: Apache-2.0
// test_kv_quant_emul (T1, ONECAT_DSV41_KV_FP4_EMUL): deterministic FP16 rows -> the emulation's rounding.
//   --kind 0|1|2  (0 latent: FP4 + E4M3/16, dim 512; 1 index k/q: FP4 + E8M0/32, dim 128; 2 window: FP8 + E8M0/32, dim 512)
//   --rows N --seed S       rows from a fixed generator (splitmix64): mixed shapes, ties, zeros, tiny and huge blocks
//   --out PREFIX            host mode: write PREFIX.in.f16 and PREFIX.out.f16 (the CPU check compares them with W10's
//                           oracle kernel_cpu.fake_fp4 / fake_fp8 under torch, lab-notes/optb/kv-fp4/kvq_check.py)
//   --device D              device mode: the library kernel on GPU D, row mode and ring mode, against the host rounding,
//                           bit for bit. Prints "PASS kind=.. rows=.. hash_in=.. hash_out=.." or FAIL lines; exit 0 / 1.
// Build: host only, without CUDA: g++ -std=c++20 -O2 -x c++ -DKVQ_HOST_ONLY -I kernels/attention tests/test_kv_quant_emul.cu
//        device: CMake target test_kv_quant_emul (manual, links lib1cat_sm70).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dsv41_kv_quant_emul.cuh"

#ifndef KVQ_HOST_ONLY
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "onecat/ops.h"
#include "onecat/runtime.h"
#endif

namespace {

using onecat::kvq::block_scale;
using onecat::kvq::quant_value;

// ---- IEEE half <-> float on the host (exact; RNE for float -> half) ----
float h2f(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
  uint32_t f;
  if (e == 0) {
    if (m == 0) {
      f = s;
    } else {  // subnormal half: normalise
      int ee = -1;
      uint32_t mm = m;
      do { ++ee; mm <<= 1; } while ((mm & 0x400u) == 0);
      f = s | static_cast<uint32_t>(127 - 15 - ee) << 23 | (mm & 0x3FFu) << 13;
    }
  } else if (e == 31) {
    f = s | 0x7F800000u | m << 13;
  } else {
    f = s | (e + 112) << 23 | m << 13;
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

uint16_t f2h(float x) {  // round to nearest even, overflow -> inf, underflow -> subnormal / zero
  uint32_t f;
  std::memcpy(&f, &x, 4);
  const uint16_t s = static_cast<uint16_t>((f >> 16) & 0x8000u);
  const uint32_t e = (f >> 23) & 0xFF, m = f & 0x7FFFFFu;
  if (e == 0xFF) return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x200u : 0u));
  const int32_t he = static_cast<int32_t>(e) - 127 + 15;
  if (he >= 31) return static_cast<uint16_t>(s | 0x7C00u);
  if (he <= 0) {
    if (he < -10) return s;
    const uint32_t mm = m | 0x800000u;
    const int sh = 14 - he;  // bits to drop
    uint32_t q = mm >> sh;
    const uint32_t rem = mm & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    return static_cast<uint16_t>(s | q);
  }
  uint32_t q = (static_cast<uint32_t>(he) << 10) | (m >> 13);
  const uint32_t rem = m & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;  // may carry into the exponent / inf: correct
  return static_cast<uint16_t>(s | q);
}

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  // Irwin-Hall (12 uniforms - 6): no libm call, so every machine draws the same rows (the lab check compares hashes).
  double gauss() {
    double a = 0.0;
    for (int i = 0; i < 12; ++i) a += uni();
    return a - 6.0;
  }
};

int dim_of(int kind) { return kind == 1 ? 128 : 512; }
int block_of(int kind) { return kind == 0 ? 16 : 32; }

// One row: 14 shapes, chosen by the generator. Every value is an FP16 bit pattern (finite).
void gen_row(Rng& r, int kind, uint16_t* row) {
  const int dim = dim_of(kind), blk = block_of(kind);
  const int shape = static_cast<int>(r.next() % 14);
  // per-row draws for the boundary shapes 12 and 13
  const int bk = static_cast<int>(r.next() % 9) - 4, bj = static_cast<int>(r.next() % 8), bn = static_cast<int>(r.next() % 5) - 2;
  for (int b = 0; b < dim / blk; ++b) {
    const double bs = std::ldexp(1.0 + r.uni(), static_cast<int>(r.next() % 13) - 6);  // per-block spread, 2^-6..2^7
    for (int i = 0; i < blk; ++i) {
      uint16_t h;
      const int j = b * blk + i;
      switch (shape) {
        case 0: case 1: case 2:  // Gaussian, RMSNorm-like
          h = f2h(static_cast<float>(r.gauss() * bs));
          break;
        case 3:  // Student-t-ish heavy tail
          h = f2h(static_cast<float>(r.gauss() / (std::abs(r.gauss()) + 0.05) * 0.3 * bs));
          break;
        case 4: {  // any finite FP16 pattern (all exponents, subnormals, -0)
          do { h = static_cast<uint16_t>(r.next()); } while (((h >> 10) & 0x1F) == 31);
          break;
        }
        case 5:  // all zero, or -0
          h = (r.next() & 1) ? 0x8000u : 0u;
          break;
        case 6:  // tiny: below the scale floors
          h = static_cast<uint16_t>((r.next() & 0x8000u) | (r.next() % 64));
          break;
        case 7:  // huge: FP4 E4M3 scale overflow (amax/6 > 448 needs |x| > 2688), FP8 large
          h = f2h(static_cast<float>((r.next() & 1 ? -1 : 1) * (2000.0 + 63000.0 * r.uni())));
          break;
        case 8: {  // exact E2M1 / E4M3 ties: block max 6*2^k (or 448*2^k), the rest on midpoints
          const int k = static_cast<int>(r.next() % 9) - 4;
          static const float mids4[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f};
          if (kind == 2) {
            const float v = (i == 0) ? 448.0f : static_cast<float>(1 + r.next() % 447) + 0.5f;
            h = f2h(std::ldexp((r.next() & 1 ? -1.0f : 1.0f) * v, k - 4));
          } else {
            const float v = (i == 0) ? 6.0f : mids4[r.next() % 8];
            h = f2h(std::ldexp((r.next() & 1 ? -1.0f : 1.0f) * v, k));
          }
          break;
        }
        case 9:  // one nonzero value per block
          h = (i == static_cast<int>(r.next() % blk)) ? f2h(static_cast<float>(r.gauss() * bs)) : 0u;
          break;
        case 10:  // FP16 subnormals only
          h = static_cast<uint16_t>((r.next() & 0x8000u) | (1 + r.next() % 0x3FF));
          break;
        case 11:  // RoPE-like: last 64 dims larger
          h = f2h(static_cast<float>(r.gauss() * (j >= dim - 64 ? 3.0 : 1.0)));
          break;
        case 12: {  // block max right at the scale floor (+-3 %): kind 0 6*2^-9, kind 2 1e-4; kind 1: 6*2^-14
          const double fl = kind == 0 ? 0.01171875 : (kind == 2 ? 1e-4 : 6.0 * std::ldexp(1.0, -14));
          const double v = (i == 0) ? fl * (0.97 + 0.06 * r.uni()) : fl * 0.97 * (2.0 * r.uni() - 1.0);
          h = f2h(static_cast<float>(v));
          break;
        }
        default: {  // block max on a scale boundary, nudged by bn FP16 ulps: E8M0 6*2^k / 448*2^k, E4M3 midpoints * 6
          double m = kind == 2 ? 448.0 : 6.0;
          if (kind == 0) m = 6.0 * (1.0 + (2 * bj + 1) / 16.0);
          if (i == 0) {
            const uint16_t c = f2h(static_cast<float>(std::ldexp(m, bk)));
            h = static_cast<uint16_t>(c + bn);
          } else {
            h = f2h(static_cast<float>(std::ldexp(m, bk) * 0.999 * (2.0 * r.uni() - 1.0)));
          }
          if (r.next() & 1) h ^= 0x8000u;
          break;
        }
      }
      row[j] = h;
    }
  }
}

void host_round(int kind, const uint16_t* in, uint16_t* out, int rows) {
  const int dim = dim_of(kind), blk = block_of(kind);
  for (int64_t rr = 0; rr < rows; ++rr) {
    for (int b = 0; b < dim / blk; ++b) {
      const uint16_t* p = in + rr * dim + b * blk;
      float amax = 0.0f;
      for (int i = 0; i < blk; ++i) amax = std::fmax(amax, std::fabs(h2f(p[i])));
      const float s = block_scale(kind, amax);
      for (int i = 0; i < blk; ++i) out[rr * dim + b * blk + i] = f2h(quant_value(kind, h2f(p[i]), s));
    }
  }
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const auto* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

bool write_file(const std::string& path, const void* p, size_t n) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(p, 1, n, f) == n;
  return std::fclose(f) == 0 && ok;
}

}  // namespace

int main(int argc, char** argv) {
  int kind = 0, rows = 100000, device = -1;
  uint64_t seed = 1;
  std::string out;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--kind") kind = std::atoi(argv[i + 1]);
    else if (a == "--rows") rows = std::atoi(argv[i + 1]);
    else if (a == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 10);
    else if (a == "--out") out = argv[i + 1];
    else if (a == "--device") device = std::atoi(argv[i + 1]);
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (kind < 0 || kind > 2 || rows <= 0) { std::fprintf(stderr, "bad --kind or --rows\n"); return 2; }
  const int dim = dim_of(kind);
  const size_t n = static_cast<size_t>(rows) * dim;
  std::vector<uint16_t> in(n), ref(n);
  Rng r{seed * 0x100000001B3ull + static_cast<uint64_t>(kind)};
  for (int rr = 0; rr < rows; ++rr) gen_row(r, kind, in.data() + static_cast<size_t>(rr) * dim);
  host_round(kind, in.data(), ref.data(), rows);
  const uint64_t hin = fnv(in.data(), n * 2), hout = fnv(ref.data(), n * 2);
  if (!out.empty()) {
    if (!write_file(out + ".in.f16", in.data(), n * 2) || !write_file(out + ".out.f16", ref.data(), n * 2)) {
      std::fprintf(stderr, "cannot write %s.*\n", out.c_str());
      return 2;
    }
  }
  std::printf("HOST kind=%d rows=%d dim=%d hash_in=%016llx hash_out=%016llx\n", kind, rows, dim,
              static_cast<unsigned long long>(hin), static_cast<unsigned long long>(hout));
  if (device < 0) return 0;
#ifdef KVQ_HOST_ONLY
  std::fprintf(stderr, "built without CUDA: no --device\n");
  return 2;
#else
  if (cudaSetDevice(device) != cudaSuccess) { std::printf("FAIL cudaSetDevice %d\n", device); return 1; }
  OnecatStream stream = nullptr;  // default stream of the current device
  int bad = 0;
  // 1. Row mode, all rows.
  void* d = nullptr;
  cudaMalloc(&d, n * 2);
  cudaMemcpy(d, in.data(), n * 2, cudaMemcpyHostToDevice);
  OnecatKvQuantEmulDesc desc{};
  desc.x_fp16 = d; desc.rows = rows; desc.dim = dim; desc.block = (kind == 0 ? 16 : 32); desc.kind = kind;
  if (onecat_dsv41_kv_quant_emul_fp16(&desc, stream) != ONECAT_OK) { std::printf("FAIL row launch\n"); return 1; }
  std::vector<uint16_t> got(n);
  cudaMemcpy(got.data(), d, n * 2, cudaMemcpyDeviceToHost);
  size_t diff = 0;
  for (size_t i = 0; i < n; ++i) diff += got[i] != ref[i];
  if (diff) { std::printf("FAIL row mode: %zu of %zu values differ from the host rounding\n", diff, n); ++bad; }
  // 2. Ring mode (kind 2 only, as in the engine): 3 slots x 144 rows; 64 tokens of 3 sequences, some skipped.
  if (kind == 2) {
    const int ring_len = 144, slots = 3, toks = 64;
    std::vector<uint16_t> ring(static_cast<size_t>(slots) * ring_len * dim);
    for (size_t i = 0; i < ring.size(); ++i) ring[i] = in[i % n];
    std::vector<int32_t> t2s(toks), pos(toks), ss = {2, -1, 0};
    for (int t = 0; t < toks; ++t) { t2s[t] = (t % 7 == 6) ? -1 : t % 3; pos[t] = (t % 11 == 10) ? -1 : 1000 + 37 * t; }
    std::vector<uint16_t> want = ring;
    for (int t = 0; t < toks; ++t) {
      if (pos[t] < 0 || t2s[t] < 0 || ss[t2s[t]] < 0) continue;
      const size_t row = (static_cast<size_t>(ss[t2s[t]]) * ring_len + pos[t] % ring_len) * dim;
      std::vector<uint16_t> tmp(dim);
      host_round(kind, ring.data() + row, tmp.data(), 1);
      std::memcpy(want.data() + row, tmp.data(), dim * 2);
    }
    void *dr = nullptr, *dt = nullptr, *dp = nullptr, *ds = nullptr;
    cudaMalloc(&dr, ring.size() * 2); cudaMalloc(&dt, toks * 4); cudaMalloc(&dp, toks * 4); cudaMalloc(&ds, slots * 4);
    cudaMemcpy(dr, ring.data(), ring.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dt, t2s.data(), toks * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dp, pos.data(), toks * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, ss.data(), slots * 4, cudaMemcpyHostToDevice);
    OnecatKvQuantEmulDesc rd{};
    rd.x_fp16 = dr; rd.token_to_seq = static_cast<const int32_t*>(dt); rd.state_slots = static_cast<const int32_t*>(ds);
    rd.positions = static_cast<const int32_t*>(dp); rd.rows = toks; rd.dim = dim; rd.block = 32; rd.kind = 2; rd.ring_len = ring_len;
    if (onecat_dsv41_kv_quant_emul_fp16(&rd, stream) != ONECAT_OK) { std::printf("FAIL ring launch\n"); return 1; }
    std::vector<uint16_t> rg(ring.size());
    cudaMemcpy(rg.data(), dr, ring.size() * 2, cudaMemcpyDeviceToHost);
    size_t rdiff = 0;
    for (size_t i = 0; i < rg.size(); ++i) rdiff += rg[i] != want[i];
    if (rdiff) { std::printf("FAIL ring mode: %zu values differ (rounded rows and untouched rows)\n", rdiff); ++bad; }
  }
  if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL CUDA error\n"); return 1; }
  if (!bad)
    std::printf("PASS kind=%d rows=%d hash_in=%016llx hash_out=%016llx\n", kind, rows,
                static_cast<unsigned long long>(hin), static_cast<unsigned long long>(hout));
  return bad ? 1 : 0;
#endif
}
