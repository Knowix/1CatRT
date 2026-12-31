# SASS `exempt` marks on sm_70: kill test (issue #93)

**Verdict: killed. Do not ship the patched library.** The V100 honours `exempt`, and the marked prefill kernels
are about 1 % faster. But a marked probe kernel read an illegal address and raised Xid 13, and the cause is not
known. The tool, the probe and the build option stay in the tree, off by default, so that the result can be
repeated.

The idea is from arXiv:2611.24437. A warp that waits at a barrier may still issue instructions that cannot
conflict with other warps, if their control code says `exempt`.

## Encoding

Checked against the sm_70 cubins that NVIDIA ships in cuBLAS and cuBLASLt 12.8.

| Bits | Meaning on sm_70 |
| --- | --- |
| 108:105 | stall cycles |
| 109 | yield, **active low**: raw 0 yields, raw 1 does not |
| 115:110, 121:116 | scoreboards, wait mask |
| 124:122 | operand reuse flags on arithmetic, or a mark: `101` is `exempt` |

- NVIDIA's own `volta_igemm_*` and `volta_fp16_sgemm_*` kernels carry the mark: 20,598 `LDG`, 5,400 `STG`,
  2,664 `F2F` (raw bit 109 = 1) and 12,788 `BRA` (raw bit 109 = 0). So "set yield" in the paper means *clear raw
  bit 109* here.
- `SEL`, `R2P` and `P2R` are fixed-latency arithmetic on sm_70, and `SEL` and `R2P` carry reuse flags. They are
  skipped, not marked. The barrier does not block them anyway (probe below).

## What the tool does

`onecat-sass exempt` edits the cubins inside a shared library after ptxas. It walks from each barrier along both
sides of every branch, marks the blocked instructions that are safe by opcode, and stops at the first one that
is not (shared or global memory, atomics, barriers, calls, anything unknown). It changes bits 124:122, and bit
109 on `BRA` and `NOP`. It writes nothing else.

It refuses a file that holds PTX or compressed code, and any toolkit outside its allowlist. The only entry is
ptxas `V12.8.93` with cubin ABI 7, toolkit 0x80 and flags 0x460546.

**ptxas 12.8 rarely emits the barrier the paper needs.** `__syncthreads()` becomes the blocking form
`BAR.SYNC` 8,377 times in this library, and `BAR.SYNC.DEFER_BLOCKING` only 15 times. Those 15 are in one kernel
template, the D=256 paged prefill (`bm96_bn32`), once per KV codec. The deferred form is an opcode bit, not a
control bit, so the tool does not convert barriers in the library.

Marks per kernel, all in `flash_v100_paged_prefill_d256_bm96_bn32_kernel` (5 barriers each):

| KV codec | F2F | BMOV | BSSY | BRA | BSYNC | MUFU | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 18 | 7 | 7 | 7 | 4 | 2 | 45 |
| INT8 | 17 | 8 | 8 | 7 | 4 | 2 | 46 |
| FP8 | 19 | 8 | 8 | 7 | 4 | 2 | 48 |
| **3 of 2,380 functions** | **54** | **23** | **23** | **21** | **12** | **6** | **139** |

## Build and check

```bash
cargo build --manifest-path crates/Cargo.toml --release --locked -p onecat-sass
cmake -S csrc/sm70 -B build/sass -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DONECAT_SASS_EXEMPT=ON
cmake --build build/sass
bash tools/v2/sass_exempt_verify.sh build/sass/lib1cat_sm70.so build/sass/sass-exempt/lib1cat_sm70.so \
  crates/target/release/onecat-sass
```

With the option on, both libraries are built without PTX (`70-real`, `-no-compress`), so the driver has nothing
to compile in place of the patched code. With it off, the build flags are the same as before.

The check gave: 139 instructions differ, only in bits 124:122 and 109. The `cuobjdump -sass` text of 2,380
functions and 2,393,576 instructions is identical once the hex encodings are removed. There is no PTX, and all
113 cubins are sm_70. Runs with `CUDA_DISABLE_PTX_JIT=1` work, and a run with `CUDA_FORCE_PTX_JIT=1` fails.

`onecat audit-ptx --strict` **fails, with the same 8 kernels**, on the default library, the PTX-free library and
the patched library. The marks change nothing in that report, but the gate was already red on this base.

## Results on one Tesla V100-PCIE-32GB

Driver 580.196.07, CUDA 12.8, ptxas V12.8.93, 150 W cap.

**Probe.** One warp spins 4,000 cycles before it reaches the barrier. The other arrives early and runs one
instruction, then a shared load. Times are SM cycles after the late warp's arrival, median of 15 launches, so a
negative value was issued while the barrier was pending.

| Instruction | `BAR.SYNC` | `BAR.SYNC` + exempt | `DEFER_BLOCKING` | `DEFER_BLOCKING` + exempt |
| --- | --- | --- | --- | --- |
| FADD, SEL, DFMA (never marked) | 46 to 49 | 46 to 49 | -3766 to -3763 | -3766 to -3763 |
| MUFU, F2I, I2F, POPC, FLO | 53 | 53 | 51 | **-3759** |
| F2F | 57 | 57 | 55 | **-3755** |
| S2R, SHFL | 59 | 59 | 57 | **-3754** |
| LDC | 791 | 792 | 779 | **-3023** |
| LDG.CONSTANT | 327 | 328 | 247 | **-3485** |
| BRA loop | 225 | 225 | 207 | **-3586** |
| Divergent loop | 188 | 188 | 185 | **-3843** |
| LDG, LDS (controls, never marked) | 327, 65 | 328, 65 | 247, 57 | 247, 57 |

The mark works, but only after the deferred form. The plain form blocks everything, marked or not. No load after
the barrier was stale in any arm.

**The crash.** The probe also times bags of uneven length. Its first version had two barriers per bag. It ran
clean and gained nothing, because the early warps met a shared load at once. The second version has one barrier
and lets early warps start on the next bag. The first three arms ran clean. The deferred and marked arm stopped
with `an illegal memory access was encountered` and Xid 13, `Out Of Range Address`. Every address in that kernel
is masked to the array, so a register must have held a wrong value.

What is known about the cause:

- NVIDIA's marked kernels contain no `BSSY`, `BSYNC`, `BMOV`, `BREAK` or `SHFL` at all. They mark only `LDG`,
  `STG`, `F2F` and `BRA`.
- The crashing kernel has marks on the first four, and on the dummy `@!PT SHFL.IDX` that ptxas puts at the top
  of the loop.
- 58 of the 139 marks in the library are on `BSSY`, `BSYNC` and `BMOV`. The library has not failed, but it uses
  marks from the same unproven group.

So the paper's rule, that the opcode alone makes a mark safe, is not proven on Volta. Which mark is at fault was
not tested, because the gate stops at the first Xid.

**Parity.** 26 tests on one card (all 22 CTests and 4 manual ones) passed with both libraries. Three more manual
tests need four cards or arguments and stopped early in both. Every copy from the device was hashed. Each test ran
twice unpatched and once patched, and three ran 10 more times per library.

- `test_prefix_numerics` and `test_attn_ssm_spec` call the operator that holds the marked kernels. Over 10 runs per
  library, no copy that is stable without the marks changed with them. Six copies of the second test already
  differ between unpatched runs.
- `test_qwen4_v41_inkling`: one copy differed in 2 of 11 patched runs and in 0 of 12 unpatched runs.
- `test_wna16`: four copies differed in the one patched run and agreed in the two unpatched runs. Two more
  differed between the unpatched runs, and there the patched run matched one of them. It was not repeated.
- Six of the 16 tests that copy data have copies that differ between unpatched runs.

`test_qwen4_v41_inkling` and `test_wna16` never call the marked kernels, and every other kernel is byte-identical in both libraries. So
rare differences that were there before are the likely cause. That was not shown, so bit-exact parity is **not
proven** for the full suite.

**Speed.** `bench_sass_exempt`, arms alternated, 6 runs per arm. Each cell is the median of the run medians, with
their range. The output hash was the same in all 12 runs of every row.

| Codec | Query, KV, KV heads | Unpatched, us | Patched, us | Change | Ranges apart |
| --- | --- | --- | --- | --- | --- |
| FP16 | 512, 4096, 1 | 885.1 [882.9..919.8] | 875.3 [874.6..883.6] | -1.11 % | no |
| INT8 | 512, 4096, 1 | 926.4 [925.9..926.6] | 917.7 [917.0..918.4] | -0.94 % | yes |
| FP8 | 512, 4096, 1 | 1018.8 [1018.2..1019.6] | 1007.8 [1007.4..1008.0] | -1.08 % | yes |
| FP16 | 2048, 8192, 1 | 4955.2 [4947.0..4964.5] | 4928.1 [4903.5..4946.3] | -0.55 % | yes |
| INT8 | 2048, 8192, 1 | 5079.4 [5066.0..5083.8] | 5049.1 [5022.8..5075.6] | -0.60 % | no |
| FP8 | 2048, 8192, 1 | 5416.8 [5379.6..5421.2] | 5372.9 [5353.7..5380.8] | -0.81 % | no |
| FP16 | 960, 960, 4 | 225.4 [224.8..235.2] | 229.7 [223.0..232.3] | +1.94 % | no |
| INT8 | 960, 960, 4 | 237.6 [235.5..239.0] | 235.9 [233.1..245.5] | -0.72 % | no |
| FP8 | 960, 960, 4 | 254.9 [254.7..258.3] | 253.4 [252.1..262.9] | -0.57 % | no |

The card hit its 150 W power cap in 28 of 112 samples during this benchmark, and the SM clock moved between 1,042
and 1,380 MHz. There was no thermal or hardware slowdown.

## If someone picks this up

1. Find the bad mark first. Run the crashing kernel with one opcode class marked at a time, on a card with no
   other work. Start with `LDG` and `BRA` only, which NVIDIA ships.
2. The gain is capped by the barrier form. 99.8 % of the barriers are the blocking form, so marks alone cannot
   help those kernels. Converting them changes an opcode and needs its own proof.
