#!/usr/bin/env python3
"""mkgoal.py EVALDIR: the W11 goal-harness prompt sets, with the real 1214 tokenizer and Mia's chat template.

Same tokenizer and template path as EVALDIR/mkprompts.py (tokenizer.json of the 1214 checkpoint, Mia's
encoding.py in EVALDIR/vendor, control tokens by id). Writes:

  EVALDIR/goal/speed/   chat prompts of EXACTLY L tokens for L in 512, 2048, 4096, 16384, 65536 (4 variants each)
                        + warmup.ids (256 tokens). Each variant starts with its own nonce line right after the
                        template's first tokens, so no prefix cache can serve a cold sample (the server reports
                        cached tokens and the harness logs them). Body: the haystack of the 65K needle (texts/hay +
                        base texts), a short " ." filler, then "summarise the text above"; exact length by cut + filler.
  EVALDIR/goal/sanity/  16 short reasoning / code / Chinese prompts with a checked answer (manifest "check").
"""
import json
import pathlib
import random
import sys

from tokenizers import Tokenizer

EVAL = pathlib.Path(sys.argv[1]).resolve()
TOKJ = "/srv/models/DeepSeek-V4.1-Flash-1214/ckpt/tokenizer.json"
sys.path.insert(0, str(EVAL / "vendor"))
import encoding as enc  # noqa: E402  (Mia's encoding.py, stdlib only)

raw = json.load(open(TOKJ, encoding="utf-8"))
SPECIAL = {t["content"]: t["id"] for t in raw["added_tokens"]}
plain_j = dict(raw)
plain_j["added_tokens"], plain_j["padding"], plain_j["truncation"] = [], None, None
PLAIN = Tokenizer.from_str(json.dumps(plain_j, ensure_ascii=False)).compile()
FULL = Tokenizer.from_file(TOKJ).compile()


def tokenize_prompt(prompt):
    """encoding.tokenize_prompt() for tokenizers 1.0 (as mkprompts.py)"""
    ids, cur = [], 0
    for s, e in prompt.special_spans:
        if s > cur:
            ids += PLAIN.encode(prompt[cur:s], add_special_tokens=False).ids
        ids.append(SPECIAL[prompt[s:e]])
        cur = e
    if cur < len(prompt):
        ids += PLAIN.encode(prompt[cur:], add_special_tokens=False).ids
    return ids


def chat(user, mode="chat"):
    return tokenize_prompt(enc.encode_messages([{"role": "user", "content": user}], thinking_mode=mode))


def T(path):
    return (EVAL / path).read_text(encoding="utf-8")


HAY = "\n\n".join(T("texts/hay/" + f) for f in ("argparse.py", "GFDL-1.3", "subprocess.py", "LGPL-2.1", "typing.py",
                                                "Artistic", "tarfile.py"))
HAY += "\n\n" + "\n\n".join(T("texts/" + f) for f in ("GPL-3", "MPL-2.0", "Apache-2.0", "textwrap.py", "heapq.py",
                                                      "decoder.py"))
HAY_IDS = PLAIN.encode(HAY, add_special_tokens=False).ids
QUESTION = "\n\n---\nSummarise the text above in detail, section by section."
WORDS = ["amber", "basalt", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp",
         "lumen", "maple", "nectar", "onyx", "pumice", "quartz", "russet", "sable", "tundra", "umber", "violet"]


def exact(L, nonce):
    """chat prompt of exactly L tokens: nonce line + the haystack's first k tokens (as text) + m filler units " ."
    (each adds exactly one token after a newline; tested) + question. The largest k whose prompt is <= L tokens,
    then m = the rest (re-tokenising a cut can jump by 2-3 tokens, so k alone rarely lands exactly)."""
    def build(k, m=0):
        body = FULL.decode(HAY_IDS[:k], skip_special_tokens=False) if k > 0 else ""
        return chat("Reference %s.\n\n%s%s%s" % (nonce, body, ("\n" + " ." * m) if m else "", QUESTION))
    base = len(build(0))
    k = L - base
    assert 0 <= k < len(HAY_IDS) - 64, (L, base, len(HAY_IDS))
    while k > 0 and len(build(k)) > L - 1:
        k -= 1
    for m in range(1, 64):
        ids = build(k, m)
        if len(ids) == L:
            return ids, k, m
        if len(ids) > L:
            break
    raise SystemExit("no haystack cut gives exactly %d tokens (nonce %s)" % (L, nonce))


rng = random.Random(20261219)
out = EVAL / "goal" / "speed"
out.mkdir(parents=True, exist_ok=True)
man = {"tokenizer": TOKJ, "template": "vendor/encoding.py chat mode", "question": QUESTION, "lengths": {}}
used = set()
for L in (256, 512, 2048, 4096, 16384, 65536):
    nv = 1 if L == 256 else 4
    man["lengths"][str(L)] = []
    for v in range(nv):
        while True:
            nonce = "-".join(rng.choice(WORDS) + str(rng.randint(1000, 9999)) for _ in range(3))
            if nonce not in used:
                used.add(nonce)
                break
        ids, k, m = exact(L, nonce)
        fn = ("warmup.ids" if L == 256 else "L%d-v%d.ids" % (L, v))
        (out / fn).write_text(",".join(map(str, ids)) + "\n")
        e = {"file": fn, "tokens": len(ids), "nonce": nonce, "hay_tokens": k, "filler": m}
        if L == 256:
            man["warmup"] = e
            del man["lengths"][str(L)]
        else:
            man["lengths"][str(L)].append(e)
        print("speed: %-12s %6d tokens  nonce %s" % (fn, len(ids), nonce))
json.dump(man, open(out / "manifest.json", "w"), indent=1, ensure_ascii=False)

# sanity set: short questions whose answer is checked automatically. check kinds (goal.py check_answer):
#   number (first number in the answer, or last with "where": "last"), time (first HH:MM), word (first word,
#   case-insensitive), letter (first standalone capital A-D), contains (substring). Thinking-mode prompts are judged
#   on the text after </think>; a thinking answer without </think> is a fail ("truncated").
NUM = "Reply with the number only."
S = [
    ("arith", "chat", 48, "What is 17 x 23? " + NUM, {"kind": "number", "expect": "391"}),
    ("time", "chat", 48, "A train leaves at 09:40 and the journey takes 2 hours 35 minutes. At what time does it "
     "arrive? Reply with the time only, as HH:MM.", {"kind": "time", "expect": "12:15"}),
    ("primes", "chat", 48, "How many prime numbers are there between 1 and 50? " + NUM,
     {"kind": "number", "expect": "15"}),
    ("equation", "chat", 48, "Solve 3x + 7 = 31 for x. Reply with the value of x only.",
     {"kind": "number", "expect": "8"}),
    ("py-sum", "chat", 48, "What does this Python code print?\n\nprint(sum(i * i for i in range(5)))\n\n"
     "Reply with the output only.", {"kind": "number", "expect": "30"}),
    ("py-sort", "chat", 48, "What does this Python code print?\n\nxs = [3, 1, 2]\nxs.sort()\nprint(xs[-1] * 10 + "
     "xs[0])\n\nReply with the output only.", {"kind": "number", "expect": "31"}),
    ("py-set", "chat", 48, "What does this Python code print?\n\nprint(len(set(\"mississippi\")))\n\nReply with the "
     "output only.", {"kind": "number", "expect": "4"}),
    ("c-intdiv", "chat", 48, "In C, with int arithmetic, what is the value of 7 / 2 * 2? " + NUM,
     {"kind": "number", "expect": "6"}),
    ("js-reduce", "chat", 48, "What does this JavaScript print?\n\nconsole.log([1, 2, 3].map(x => x * 2).reduce((a, "
     "b) => a + b, 0));\n\nReply with the output only.", {"kind": "number", "expect": "12"}),
    ("py-bug", "chat", 48, "This Python function should return the largest element of a non-empty list, but it has "
     "a bug:\n\ndef largest(xs):\n    best = 0\n    for x in xs:\n        if x > best:\n            best = x\n    "
     "return best\n\nFor which of these inputs does it return a wrong result? A) [1, 5, 3]  B) [-4, -2, -7]  "
     "C) [0, 2, 2]\nReply with the letter only.", {"kind": "letter", "expect": "B"}),
    ("reverse", "chat", 48, "Write the word \"stressed\" backwards. Reply with the word only.",
     {"kind": "word", "expect": "desserts"}),
    ("weekday", "chat", 48, "If today is Wednesday, what day of the week will it be in 10 days? Reply with the day "
     "only.", {"kind": "word", "expect": "saturday"}),
    ("zh-area", "chat", 48, "一个长方形长8厘米，宽5厘米，它的面积是多少平方厘米？只回答数字。",
     {"kind": "number", "expect": "40"}),
    ("zh-capital", "chat", 48, "中国的首都是哪座城市？只回答城市名。", {"kind": "contains", "expect": "北京"}),
    ("think-pens", "thinking", 1536, "A shop sells pens at 3 for $2. How much do 12 pens cost, in dollars? Give the "
     "final answer as a number on the last line.", {"kind": "number", "expect": "8", "where": "last"}),
    ("think-ages", "thinking", 1536, "Alice is twice as old as Bob. In 5 years the sum of their ages will be 40. How "
     "old is Alice now? Give the final answer as a number on the last line.",
     {"kind": "number", "expect": "20", "where": "last"}),
]
out = EVAL / "goal" / "sanity"
out.mkdir(parents=True, exist_ok=True)
sman = []
for i, (key, mode, gen, user, check) in enumerate(S, 1):
    ids = chat(user, mode)
    fn = "%02d-%s.ids" % (i, key)
    (out / fn).write_text(",".join(map(str, ids)) + "\n")
    sman.append({"key": "%02d-%s" % (i, key), "file": fn, "thinking": mode, "gen": gen, "tokens": len(ids),
                 "user": user, "check": check})
    print("sanity: %-16s %-8s %4d tokens  gen %4d  expect %s" % (fn, mode, len(ids), gen, check["expect"]))
json.dump(sman, open(out / "manifest.json", "w"), indent=1, ensure_ascii=False)
