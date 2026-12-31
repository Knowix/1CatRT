# Packed 4-bit KV for DeepSeek-V4.1

Opt-in storage formats for the compressed KV of DeepSeek-V4.1. The default stays INT8.

| Switch (unset or `0` = off) | Stores | Row bytes, INT8 -> 4-bit |
| --- | --- | --- |
| `ONECAT_DSV41_KV_FP4=1` | latent (512 values): E2M1 codes, one E4M3 scale byte per 16 values | 544 -> 288 |
| `ONECAT_DSV41_KV_FP4_MIXED=1` | latent, mixed: the first 448 values as above, the 64 RoPE values as INT8 with their FP32 scale | 544 -> 320 |
| `ONECAT_DSV41_KV_FP4_INDEXER=1` | index key (128 values): E2M1 codes, one E8M0 scale byte per 32 values | 136 -> 68 |

The index switch combines with every latent format. The two latent switches exclude each other: setting both refuses
the start. One token has 2.5 rows over all layers. Bytes per token, divided by the DCP size on each card:

| Latent | INT8 index key | 4-bit index key |
| --- | --- | --- |
| INT8 | 1,700 | 1,530 |
| mixed | 1,140 | 970 |
| FP4 | 1,060 | 890 |

## How it works

- **Write.** The kernel encodes from the FP16 row after RoPE. There is no INT8 step, so a value is rounded once.
- **Read.** The attention and index kernels take the format as a template parameter. Only the tile load differs: a
  4-bit load expands to FP16 with integer shifts and two FP16 multiplies. The INT8 instantiations are untouched.
- **Rounding rule.** `mla_kv_fp4_codec.cuh` takes scales and grid values from the header behind
  `ONECAT_DSV41_KV_FP4_EMUL`, so a decoded value equals the emulated one bit for bit for finite input.
- **Mixed row.** 224 B of FP4 codes, then 64 B of INT8 codes; 28 E4M3 scale bytes, then one FP32 scale. The INT8 part
  is the last group of 64 of an INT8 row, byte for byte.
- **Row sizes.** `Dsv41KvFormat` is the only place that knows them. The planner, pool, block copies, host parking,
  local copies, and prefill/decode transfer read them from there.
- **Pool.** Prefix snapshots keep the slots INT8 would get. The bytes saved per row become pool blocks.

A 4-bit row is not a longer context by itself: chats share the pool, and a chat is admitted when its blocks are free.
Start-up refuses a packed pool that cannot hold one chat of `--max-context` tokens, for any `--max-concurrency`.

## Support

With or without DCP, and with pipeline stages. The packed format does not depend on the TP size, and sizing works for
any. The DeepSeek-V4.1 attention kernels themselves take 16 query heads per card in every KV format, which is TP4 for
the 64-head model, so today the packed format runs where INT8 runs. These are refused at start with a message:

- a TP split that does not leave 16 query heads per card;
- the 4-bit index key on a checkpoint without 32 index heads in total;
- a prefill/decode pair whose two sides use different formats.

## Why this layout

`bench_kv_fp4_layouts` (host program, no GPU) compares layouts with the FP16 row as reference. Relative squared error
of the values / KL divergence of the attention weights:

| Rows | INT8 (544 B) | official FP4 (288 B) | FP4, RoPE values INT8 (320 B) | TQ4, scale per row (260 B) | TQ4, scale per 64 (288 B) |
| --- | --- | --- | --- | --- | --- |
| flat Gaussian | 3.5e-5 / 5.8e-6 | 9.0e-3 / 2.2e-3 | 7.9e-3 / 2.0e-3 | 9.4e-3 / 1.5e-3 | 8.9e-3 / 1.5e-3 |
| spread 0.5 | 7.5e-5 / 1.3e-5 | 8.4e-3 / 2.5e-3 | 7.4e-3 / 2.1e-3 | 1.2e-2 / 3.1e-3 | 9.5e-3 / 1.6e-3 |
| outlier dimensions | 1.5e-4 / 2.4e-5 | 8.3e-3 / 5.3e-3 | 6.4e-3 / 4.7e-3 | 4.5e-2 / 1.6e-1 | 9.8e-3 / 1.7e-3 |
| heavy tail | 8.5e-5 / 1.4e-5 | 8.4e-3 / 2.2e-3 | 7.3e-3 / 1.9e-3 | 1.9e-2 / 6.3e-3 | 1.0e-2 / 1.8e-3 |

The rows are synthetic, so these numbers rank rounding error, not answer quality. They do not single out one layout:
TQ4 with a scale per 64 values has the lowest KL of the 4-bit layouts in most rows. Official FP4 is used because:

- it is the grid the official inference code rounds this cache to, so its error is one the model already runs with;
- its error stays flat when a few dimensions are large, where one scale per row fails;
- decoding is a shift and two multiplies, while TQ4 needs an inverse Hadamard step on every load;
- keeping the RoPE values in INT8 lowers the squared error by 12-23 % for 11 % more memory, and departs from the
  official grid.

On the real model the FP4 latent missed the quality gate: top-1 agreement with INT8 97.48 % (gate 98 %), 7 of 20 greedy
replies identical (gate 16), all needles found (results in PR #95). The mixed format was added after that, to measure
whether exact RoPE values close the gap.

The 4-bit index key changes which rows are read: on synthetic keys its top 512 shares 84-89 % with the FP16 top 512,
against 99 % for INT8. That is why it has its own switch.

## Checks

- `ctest -R test_kv_fp4_codec`: codec against the emulation (all codes and scales, edge values, partial blocks), and
  mixed rows, whose RoPE part must equal the INT8 row's bytes.
- `test_mla_kv_fp4`: manual, one V100. The write kernel against the host codec in every format; the attention and
  index kernels against INT8 rows that hold the same FP16 values. It does not cover the four-card P2P entry.
