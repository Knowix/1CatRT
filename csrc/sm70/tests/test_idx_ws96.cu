// SPDX-License-Identifier: Apache-2.0
// W18: ONECAT_DSV41_WORKSPACE_MIB=96 above 87K tokens, the indexer side, one GPU, no communicator.
//
// In no-DCP mode a prefill step of more than 240 rows scores its index keys in chunks that fill the idle
// `d_workspace` (`mla_dcp.rs`, `ws_cap_rows`). With a 96 MiB workspace instead of 160 MiB the chunks get
// smaller once a row no longer fits often enough:
//   layer 20 (ratio 1, also emits the 8-token block maxima for the candidate blocks of layers 24+):
//     row = stride x 2 + stride / 8 x 2 bytes; 512 rows fit in 96 MiB up to 87,379 compressed keys;
//   layers 2, 8, 14 (ratio 2): row = stride x 2; 512 rows fit up to 98,302 compressed keys (196,604 tokens).
// Above that one step makes more score + top-k launches, and every launch after the first reuses the owned-
// block list of the first (q_is_ag_layout bit 0x10), exactly as the engine does. This test runs the engine's
// chunk loop with the chunk the engine would pick for 160 MiB and for 96 MiB, and once with all rows in one
// launch, and compares the selected top-512 token ids (and on ratio 1 the top-2048 candidate blocks) BIT FOR BIT.
// The chunk sizes are computed with the engine's formulas (`chunk_for` below, mla_dcp.rs at pin 3892dae6f).
//
// Cases: contexts 87,040 (below the first threshold: 160 and 96 pick the same chunk, a control), 87,552,
// 131,072, 196,608 and 262,144 tokens; ratio 1 and 2; one chat of 512 rows, and five chats of 102-103 rows
// each at 100 / 80 / 60 / 40 / 20 % of the context. Random INT8 keys and scales, FP16 queries, FP32 head weights,
// 32 index heads of 128 (the no-DCP indexer), deterministic top-k (ONECAT_DSV41_DETERMINISTIC_TOPK=1).
// Negative control per case: the one-launch arm with row 0's query negated must select other ids in row 0.
//
// Manual target (not a CTest): it uses a GPU. Run only under the lab GPU lock with the pre-flight
// (4 GPUs empty, 150 W cap) and the AER watcher: lab-notes/optb/w18-nodcp/ws96/ws96-unit.sh.
//
// Usage: test_idx_ws96 [--device 2] [--ctx 87040,87552,131072,196608,262144] [--rows 512] [--seed N]
//                      [--max-context 262144]  (the engine's MAX_CONTEXT: it sets the default score buffer)
// Exit 0 = every comparison equal and every control different; 1 = a difference or a failed call.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kBlockSize = 16;      // tokens per KV block (engine block_size)
constexpr int kHeads = 32;          // no-DCP indexer heads (nodcp.rs check_full_indexer)
constexpr int kDim = 128;           // index head dim
constexpr int kTopk = 512;          // DSV41_INDEX_TOPK
constexpr int kCandBlocks = 2048;   // DSV41_CAND_TOPK_BLOCKS
constexpr size_t kChunkRows = 240;  // DSV41_DCP_CHUNK_ROWS
constexpr size_t kScoreElemsMin = size_t{32} << 20;  // IDX_SCORE_DEFAULT_ELEMS
constexpr size_t kMiB = size_t{1} << 20;

int g_fail = 0;
/// `d_idx_scores` elements of the engine at its MAX_CONTEXT (dcp 1, IDX_SCORE_FIT off): max(32M, stride x 96), stride =
/// MAX_CONTEXT (at least 32,768, a multiple of 64). Set by --max-context (default 262,144).
size_t g_score_elems = kScoreElemsMin;

#define CHECK_OK(expr)                                                                      \
  do {                                                                                      \
    OnecatStatus _st = (expr);                                                              \
    if (_st != ONECAT_OK) {                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__, __LINE__, #expr,      \
                   static_cast<int>(_st), onecat_last_error());                             \
      ++g_fail;                                                                             \
      return false;                                                                         \
    }                                                                                       \
  } while (0)

template <typename T>
struct DevBuf {
  OnecatSession sess = nullptr;
  T* ptr = nullptr;
  size_t count = 0;
  DevBuf(OnecatSession s, size_t n) : sess(s), count(n) {
    void* raw = nullptr;
    if (n > 0 && onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK) ptr = static_cast<T*>(raw);
  }
  ~DevBuf() {
    if (ptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  bool ok() const { return count == 0 || ptr != nullptr; }
};

template <typename T>
bool upload(DevBuf<T>& d, const std::vector<T>& h, OnecatStream st) {
  if (h.size() > d.count) return false;
  return onecat_memcpy_h2d_async(d.ptr, h.data(), h.size() * sizeof(T), st) == ONECAT_OK &&
         onecat_stream_sync(st) == ONECAT_OK;
}

template <typename T>
bool download(std::vector<T>& h, const T* d, size_t n, OnecatStream st) {
  h.resize(n);
  return onecat_memcpy_d2h_async(h.data(), d, n * sizeof(T), st) == ONECAT_OK &&
         onecat_stream_sync(st) == ONECAT_OK;
}

size_t align256(size_t x) { return (x + 255) & ~size_t{255}; }

/// The engine's choice for one step (dcp 1): rows per launch, and whether they live in the workspace
/// (`mla_dcp.rs`: default_chunk, row_ws_bytes, ws_cap_rows and the layout check).
struct Chunk {
  size_t rows;
  bool in_ws;
  size_t off_blk;  // offset of the block maxima in the workspace
};

Chunk chunk_for(size_t ws_bytes, size_t total, size_t stride, bool blk) {
  const size_t default_chunk = std::max<size_t>(1, std::min(kChunkRows, std::max<size_t>(1, g_score_elems / stride)));
  const size_t scores_row = stride * 2;
  const size_t blk_row = blk ? std::max<size_t>(1, stride / 8) * 2 : 0;
  const size_t row = scores_row + blk_row;
  const size_t cap = total > kChunkRows ? std::min(total, (ws_bytes - 2048) / row) : 0;
  if (cap > default_chunk) {
    const size_t o_bm = align256(cap * scores_row);
    const size_t o_pl = align256(o_bm + cap * blk_row);
    if (o_pl <= ws_bytes) return {cap, true, o_bm};
  }
  return {default_chunk, false, 0};
}

struct Case {
  int ctx;
  int ratio;
  int seqs;
};

struct Inputs {
  int ratio = 1, page = 16, num_seqs = 1, rows = 0, max_kv = 0, max_comp = 0, stride = 0, max_blocks = 0;
  int dummy = 0;
  std::vector<int32_t> table, t2s, pos;
  std::vector<int8_t> keys;
  std::vector<float> kscales, qw;
  std::vector<__half> q;
};

Inputs make_inputs(const Case& c, int rows, std::mt19937_64& rng) {
  Inputs in;
  in.ratio = c.ratio;
  in.page = kBlockSize / c.ratio;
  in.num_seqs = c.seqs;
  in.rows = rows;
  std::vector<int> len(c.seqs);
  for (int s = 0; s < c.seqs; ++s) {
    const int l = static_cast<int>(static_cast<int64_t>(c.ctx) * (c.seqs - s) / c.seqs);
    len[s] = std::max(l / kBlockSize * kBlockSize, 2 * rows);
  }
  in.max_kv = *std::max_element(len.begin(), len.end());
  in.max_blocks = (in.max_kv + kBlockSize - 1) / kBlockSize + 1;
  in.max_comp = std::min((in.max_kv + c.ratio - 1) / c.ratio, in.max_blocks * in.page);
  in.stride = (in.max_comp + 63) / 64 * 64;
  int blocks = 0;
  for (int l : len) blocks += (l + kBlockSize - 1) / kBlockSize;
  in.dummy = blocks;
  in.table.assign(static_cast<size_t>(c.seqs) * in.max_blocks, in.dummy);
  int next = 0;
  for (int s = 0; s < c.seqs; ++s)
    for (int b = 0; b < (len[s] + kBlockSize - 1) / kBlockSize; ++b) in.table[s * in.max_blocks + b] = next++;
  // Rows: the last rows of each chat (one prefill step at its end), split as evenly as the engine's batch.
  for (int s = 0; s < c.seqs; ++s) {
    const int n = rows / c.seqs + (s < rows % c.seqs ? 1 : 0);
    for (int i = 0; i < n; ++i) {
      in.t2s.push_back(s);
      in.pos.push_back(len[s] - n + i);
    }
  }
  const size_t slots = static_cast<size_t>(blocks + 1) * in.page;
  in.keys.resize(slots * kDim);
  for (size_t i = 0; i < in.keys.size(); i += 8) {
    uint64_t v = rng();
    std::memcpy(&in.keys[i], &v, std::min<size_t>(8, in.keys.size() - i));
  }
  std::uniform_real_distribution<float> u(0.25f, 1.5f), g(-1.0f, 1.0f);
  in.kscales.resize(slots * 2);
  for (float& v : in.kscales) v = u(rng) * 0.01f;
  in.q.resize(static_cast<size_t>(rows) * kHeads * kDim);
  for (__half& v : in.q) v = __float2half(g(rng));
  in.qw.resize(static_cast<size_t>(rows) * kHeads);
  for (float& v : in.qw) v = g(rng) / 64.0f;
  return in;
}

struct Out {
  std::vector<int32_t> topk, cand;
};

/// The engine's chunk loop with `chunk_rows` rows per launch. `ws` is the workspace when the chunk lives there,
/// else the default score buffers are used. Returns false on a failed call.
bool run_arm(OnecatSession sess, OnecatStream st, const Inputs& in, DevBuf<__half>& q, DevBuf<float>& qw,
             DevBuf<int8_t>& keys, DevBuf<float>& ksc, DevBuf<int32_t>& table, DevBuf<int32_t>& t2s,
             DevBuf<int32_t>& pos, const Chunk& ch, uint8_t* ws, size_t ws_bytes, bool blk, Out& out,
             int* launches) {
  const size_t rows_total = static_cast<size_t>(in.rows), stride = static_cast<size_t>(in.stride);
  const size_t blk_stride = std::max<size_t>(1, stride / 8);
  DevBuf<int32_t> olb(sess, static_cast<size_t>(in.num_seqs) * in.max_blocks);
  DevBuf<int32_t> ocnt(sess, in.num_seqs);
  DevBuf<int32_t> topk(sess, rows_total * kTopk);
  DevBuf<int32_t> cand(sess, blk ? rows_total * kCandBlocks : 0);
  // Default buffers (layout None): `d_idx_scores` / `d_idx_blk_max` of the engine.
  DevBuf<__half> sc_def(sess, ch.in_ws ? 0 : std::max(g_score_elems, ch.rows * stride));
  DevBuf<__half> bm_def(sess, ch.in_ws || !blk ? 0 : std::max(g_score_elems / 8, ch.rows * blk_stride));
  if (!olb.ok() || !ocnt.ok() || !topk.ok() || !cand.ok() || !sc_def.ok() || !bm_def.ok()) {
    std::fprintf(stderr, "[FAIL] allocation\n");
    ++g_fail;
    return false;
  }
  if (ch.in_ws && ws_bytes < align256(ch.rows * stride * 2) + (blk ? ch.rows * blk_stride * 2 : 0)) {
    std::fprintf(stderr, "[FAIL] chunk %zu does not fit %zu MiB\n", ch.rows, ws_bytes / kMiB);
    ++g_fail;
    return false;
  }
  __half* sc = ch.in_ws ? reinterpret_cast<__half*>(ws) : sc_def.ptr;
  __half* bm = ch.in_ws ? reinterpret_cast<__half*>(ws + ch.off_blk) : bm_def.ptr;
  *launches = 0;
  for (size_t r0 = 0; r0 < rows_total; r0 += ch.rows) {
    const int rows = static_cast<int>(std::min(ch.rows, rows_total - r0));
    OnecatMlaIndexInt8Desc d{};
    d.q_idx_fp16 = q.ptr + r0 * kHeads * kDim;
    d.k_idx_cache_i8 = keys.ptr;
    d.k_idx_scales_fp32 = ksc.ptr;
    d.q_weights_fp32 = qw.ptr + r0 * kHeads;
    d.block_table = table.ptr;
    d.token_to_seq = t2s.ptr + r0;
    d.positions = pos.ptr + r0;
    d.cand_blocks = nullptr;
    d.out_scores_fp16 = sc;
    d.out_blk_max_fp16 = blk ? bm : nullptr;
    d.out_owned_lb = olb.ptr;
    d.out_owned_counts = ocnt.ptr;
    d.num_seqs = in.num_seqs;
    d.num_rows = rows;
    d.idx_heads = kHeads;
    d.page_size_comp = in.page;
    d.max_blocks_per_seq = in.max_blocks;
    d.max_owned_blocks = in.max_blocks;
    d.ratio = in.ratio;
    d.max_comp_len = in.max_comp;
    d.score_stride = in.stride;
    d.num_cand_blocks = 0;
    d.dcp_size = 1;
    d.dcp_rank = 0;
    d.virtual_dummy_block = in.dummy;
    d.phys_dummy_block = in.dummy;
    d.q_is_ag_layout = r0 > 0 ? 0x10 : 0;  // later chunks reuse the owned blocks of the first (engine rule)
    CHECK_OK(onecat_attn_mla_index_score_int8_dcp(sess, &d, st));

    OnecatMlaTopkLocalDesc t{};
    t.scores_fp16 = sc;
    t.token_to_seq = t2s.ptr + r0;
    t.positions = pos.ptr + r0;
    t.owned_lb = olb.ptr;
    t.owned_counts = ocnt.ptr;
    t.cand_blocks = nullptr;
    t.out_topk_i32 = topk.ptr + r0 * kTopk;
    t.out_pairs_u64 = nullptr;
    t.num_rows = rows;
    t.score_stride = in.stride;
    t.max_owned_blocks = in.max_blocks;
    t.page_size_comp = in.page;
    t.ratio = in.ratio;
    t.elem_group_size = 1;
    t.num_cand_blocks = 0;
    t.topk = kTopk;
    t.flags = ONECAT_MLA_TOPK_FLAG_DETERMINISTIC;
    CHECK_OK(onecat_attn_mla_index_topk_local(&t, st));
    if (blk) {
      OnecatMlaTopkLocalDesc b = t;
      b.scores_fp16 = bm;
      b.out_topk_i32 = cand.ptr + r0 * kCandBlocks;
      b.score_stride = static_cast<int32_t>(blk_stride);
      b.elem_group_size = 8;
      b.topk = kCandBlocks;
      CHECK_OK(onecat_attn_mla_index_topk_local(&b, st));
    }
    ++*launches;
  }
  CHECK_OK(onecat_stream_sync(st));
  if (!download(out.topk, topk.ptr, topk.count, st) || (blk && !download(out.cand, cand.ptr, cand.count, st))) {
    std::fprintf(stderr, "[FAIL] read back\n");
    ++g_fail;
    return false;
  }
  return true;
}

size_t first_diff(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i)
    if (a[i] != b[i]) return i;
  return a.size() == b.size() ? SIZE_MAX : n;
}

bool run_case(OnecatSession sess, OnecatStream st, const Case& c, int rows, uint64_t seed) {
  std::mt19937_64 rng(seed ^ (static_cast<uint64_t>(c.ctx) << 8) ^ (c.ratio << 4) ^ c.seqs);
  Inputs in = make_inputs(c, rows, rng);
  const bool blk = c.ratio == 1;  // layer 20 is the candidate source (ratio 1); layers 2, 8, 14 have ratio 2
  DevBuf<__half> q(sess, in.q.size());
  DevBuf<float> qw(sess, in.qw.size()), ksc(sess, in.kscales.size());
  DevBuf<int8_t> keys(sess, in.keys.size());
  DevBuf<int32_t> table(sess, in.table.size()), t2s(sess, in.t2s.size()), pos(sess, in.pos.size());
  DevBuf<uint8_t> ws160(sess, 160 * kMiB), ws96(sess, 96 * kMiB);
  if (!q.ok() || !qw.ok() || !ksc.ok() || !keys.ok() || !table.ok() || !t2s.ok() || !pos.ok() || !ws160.ok() ||
      !ws96.ok() || !upload(q, in.q, st) || !upload(qw, in.qw, st) || !upload(ksc, in.kscales, st) ||
      !upload(keys, in.keys, st) || !upload(table, in.table, st) || !upload(t2s, in.t2s, st) ||
      !upload(pos, in.pos, st)) {
    std::fprintf(stderr, "[FAIL] inputs ctx %d\n", c.ctx);
    ++g_fail;
    return false;
  }
  const size_t total = static_cast<size_t>(rows), stride = static_cast<size_t>(in.stride);
  const Chunk one{total, false, 0};
  const Chunk c160 = chunk_for(160 * kMiB, total, stride, blk);
  const Chunk c96 = chunk_for(96 * kMiB, total, stride, blk);
  Out o1, o160, o96, oneg;
  int n1 = 0, n160 = 0, n96 = 0, nneg = 0;
  bool ok = run_arm(sess, st, in, q, qw, keys, ksc, table, t2s, pos, one, nullptr, 0, blk, o1, &n1) &&
            run_arm(sess, st, in, q, qw, keys, ksc, table, t2s, pos, c160, ws160.ptr, 160 * kMiB, blk, o160,
                    &n160) &&
            run_arm(sess, st, in, q, qw, keys, ksc, table, t2s, pos, c96, ws96.ptr, 96 * kMiB, blk, o96, &n96);
  if (!ok) return false;
  // Every row must select something real (not a test of empty outputs).
  int valid = 0;
  for (int i = 0; i < kTopk; ++i) valid += o1.topk[i] >= 0;
  const size_t d160 = first_diff(o1.topk, o160.topk), d96 = first_diff(o1.topk, o96.topk);
  const size_t e160 = blk ? first_diff(o1.cand, o160.cand) : SIZE_MAX;
  const size_t e96 = blk ? first_diff(o1.cand, o96.cand) : SIZE_MAX;
  // Negative control: row 0's query negated.
  std::vector<__half> qn = in.q;
  for (int i = 0; i < kHeads * kDim; ++i) qn[i] = __float2half(-__half2float(qn[i]));
  ok = upload(q, qn, st) &&
       run_arm(sess, st, in, q, qw, keys, ksc, table, t2s, pos, one, nullptr, 0, blk, oneg, &nneg);
  if (!ok) return false;
  const bool control = !std::equal(o1.topk.begin(), o1.topk.begin() + kTopk, oneg.topk.begin());
  const bool pass = d160 == SIZE_MAX && d96 == SIZE_MAX && e160 == SIZE_MAX && e96 == SIZE_MAX && control &&
                    valid == kTopk;
  std::printf(
      "%s ctx=%d ratio=%d chats=%d rows=%d comp=%d stride=%d | launches one=%d 160MiB=%d (chunk %zu%s) "
      "96MiB=%d (chunk %zu%s) | topk 160 %s, 96 %s | cand %s | control %s | valid ids row0 %d\n",
      pass ? "PASS" : "FAIL", c.ctx, c.ratio, c.seqs, rows, in.max_comp, in.stride, n1, n160, c160.rows,
      c160.in_ws ? " ws" : "", n96, c96.rows, c96.in_ws ? " ws" : "", d160 == SIZE_MAX ? "equal" : "DIFF",
      d96 == SIZE_MAX ? "equal" : "DIFF",
      !blk ? "n/a" : (e160 == SIZE_MAX && e96 == SIZE_MAX ? "equal" : "DIFF"), control ? "differs" : "BLIND",
      valid);
  if (d96 != SIZE_MAX && d96 < o1.topk.size())
    std::printf("  first topk difference at row %zu slot %zu: %d vs %d\n", d96 / kTopk, d96 % kTopk,
                o1.topk[d96], o96.topk[d96]);
  if (!pass) ++g_fail;
  return pass;
}

std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  for (const char* p = s; *p;) {
    v.push_back(std::atoi(p));
    p = std::strchr(p, ',');
    if (!p) break;
    ++p;
  }
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 2, rows = 512;
  long long max_context = 262144;
  uint64_t seed = 0x96D5;
  std::vector<int> ctx = {87040, 87552, 131072, 196608, 262144};
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    if (k == "--device") device = std::atoi(argv[i + 1]);
    else if (k == "--rows") rows = std::atoi(argv[i + 1]);
    else if (k == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 0);
    else if (k == "--ctx") ctx = parse_list(argv[i + 1]);
    else if (k == "--max-context") max_context = std::atoll(argv[i + 1]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", k.c_str());
      return 2;
    }
  }
  for (int c : ctx)
    if (c > max_context) {
      std::fprintf(stderr, "--ctx %d is above --max-context %lld\n", c, max_context);
      return 2;
    }
  {
    const size_t mc = static_cast<size_t>(std::max<long long>(max_context, 32768));
    const size_t stride = (std::max<size_t>(mc, 2048 * 8) + 63) / 64 * 64;
    g_score_elems = std::max(kScoreElemsMin, stride * 96);
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(device, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] session on device %d: %s\n", device, onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  std::printf("test_idx_ws96 device=%d rows=%d seed=%#llx heads=%d topk=%d max_context=%lld score_elems=%zu\n", device,
              rows, static_cast<unsigned long long>(seed), kHeads, kTopk, max_context, g_score_elems);
  int cases = 0;
  for (int c : ctx)
    for (int ratio : {1, 2})
      for (int seqs : {1, 5}) {
        run_case(sess, st, Case{c, ratio, seqs}, rows, seed);
        ++cases;
      }
  onecat_session_destroy(sess);
  std::printf("%s: %d cases, %d failed\n", g_fail ? "TEST_IDX_WS96 FAIL" : "TEST_IDX_WS96 PASS", cases, g_fail);
  return g_fail ? 1 : 0;
}
