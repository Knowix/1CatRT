# Prompt lookup (`ONECAT_PROMPT_LOOKUP`)

Answers often repeat text that is already in the chat: a file with a few edits, a quoted passage, names and signatures from the prompt. When the last tokens of a chat already stood earlier in the same chat, the tokens that followed there are a free draft. The verify step that MTP and other drafters use checks them in one pass. No draft model and no extra weights are needed.

**Off by default.** Without the switch nothing changes: no graph is captured, and the scheduler makes the same decisions as before (a test compares its full trace with one recorded before this feature existed).

## Switch

| Value | Meaning |
|---|---|
| unset, empty, `0`, `off` | Off (default) |
| `1`, `on` | On with the defaults below |
| `key=value[,key=value...]` | On, with these settings changed |

| Key | Range | Default | Meaning |
|---|---|---|---|
| `draft` | 1..7 | 7 | Most copied tokens per chat and round |
| `match` | 2..32 | 5 | Shortest repeated tail that starts a draft |
| `over` | 2..32 | 12 | The same when a drafter (MTP, DSpark, DFlash2) is loaded: shorter repeats leave the round to it |
| `misses` | 1..16 | 2 | Lookups in a row without an accepted token after which a chat pauses |
| `pause` | 1..256 | 4 | Steps of that pause. It doubles while the chat keeps missing, up to 16 times this value |
| `lag` | 0..1 | 0.01 | How far a chat whose own repeats often mislead may fall behind the usual steps in shared rounds, as a share of its own steps (plus one step). `1` = down to half speed |
| `row_cost` | 0..1 | measured | Fixes the time of one more verify row, as a share of a one-row step. The clock is then not used, so runs are repeatable |

Anything else stops the start with a message. Example: `ONECAT_PROMPT_LOOKUP=match=8,misses=1`.

## What it does

- **One chat's text only.** The index covers the chat's own prompt and answer. A prefix-cache hit brings back the chat's own prompt tokens and never another request's text. The index is dropped with the chat.
- **Every writing chat needs a repeat.** A lookup round replaces the usual step for all writing chats, so it runs only when each of them has a repeat and the round should yield more tokens per second. If one chat has none, all of them get the usual step: the loaded drafter's round, or a plain step. Up to 8 writing chats; with more, decoding is as without the switch.
- **The price is measured.** The engine times its own steps: plain steps, the loaded drafter's rounds, and each lookup shape. A shape that has not run yet is priced from one neutral start value. No model name, GPU count, clock speed or power limit is built in.
- **Nobody pays for the others.** A chat that writes new text next to a copying one keeps its speed, and the copying one gains nothing until it writes alone or beside other copying chats. A chat whose own repeats often mislead may fall behind by no more than `lag` allows.
- **It learns per chat.** Every repeat is scored, also when another step ran instead. Chats whose repeats mislead stop drafting.

### With a loaded drafter

- **DeepSeek-V4.1 with DSpark:** a lookup round replaces the whole DSpark round when it should be faster. The DSpark context stays in step.
- **Qwen3.5/3.8 dense, Qwen4 MoE, Mistral 5, Gemma 4 with MTP, Inkling 2 with DSpark:** these rounds are fused with their drafter. The drafter still runs, and a long repeat replaces that chat's drafts.

## Temperature and seeds

For a fixed draft token `d` and the target distribution `p` (after temperature, top-k, top-p, penalties and grammar), the correct rule is: keep `d` with probability `p(d)`, otherwise draw from `p` without `d`, renormalized. The engine gets this from one draw `y ~ p` per row: keep `d` if `y = d`, else emit `y`. Then `P(y = d) = p(d)`, and `y` given `y != d` follows exactly the renormalized rest. The row after the last draft is a normal draw.

Lookup therefore runs at any temperature, 1.0 with top-p 1.0 included. The draw at output position *i* uses the seed of position *i*, as in plain decoding, so the same seed gives the same text. As with any change of batch shape, floating-point results can differ in the last bits, so a near-tie can fall the other way.

## Support

| Model | Without a drafter | With its drafter |
|---|---|---|
| Llama, Qwen2, Qwen3 and other models of the shared dense/MoE runner | Yes | n/a |
| Gemma 4 | Yes | Yes (MTP) |
| Inkling 2 | Yes | Yes (DSpark) |
| DeepSeek-V4.1 | Yes | Yes (DSpark) |
| Qwen3.5/3.8 dense, Qwen4 MoE, Mistral 5 | No: their recurrent state is only kept per row when MTP or draft weights are loaded. The start stops with a message | Yes |

- GPUs: every tensor-parallel width of one stage (`--tp` 1, 2, 4). Several pipeline stages are refused at start.
- Chats longer than the captured verify graphs decode as without the switch.
- Requests with a LoRA adapter, and grammars that cannot be checked per row, decode as before, and so do the chats that write at the same time.
- DeepSeek-V4.1 verifies at most 8 rows per round: 7 drafts for one chat, 3 each for two, 1 each for four.
- `ONECAT_DSV41_SPEC=ngram` and `ONECAT_DSV41_SPEC_LOOKUP` copy from the same text and are refused together with this switch.

## See whether it runs

- `/metrics`: `onecat_prompt_lookup_{rounds,drafts,draft_tokens,accepted_tokens,cooldowns,declined}_total`. Hit rate = `accepted_tokens / draft_tokens`. The same tokens are part of `onecat_spec_decode_*`.
- `/v1/1cat/status`: `model.prompt_lookup`.
- `onecat bench`: `prompt_lookup={...}` at the end of the `decode` line of each tier.
- Log: `prompt lookup totals` when the last chat is done and every 1,000 rounds. Single rounds: `RUST_LOG=onecat_engine::spec_round=debug`.

## Estimate the gain on your own answers

`scheduler/prompt_lookup_replay_tests.rs` replays saved token ids through the real scheduler on the CPU, with step times you give it. The input format is described in that file.
