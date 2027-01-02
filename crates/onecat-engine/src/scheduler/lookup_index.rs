// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — one chat's prompt-lookup state (`ONECAT_PROMPT_LOOKUP`): where its text repeats, and whether that pays.
//
// The index is an LZ77-style hash chain over the chat's own tokens (prompt + answer): `heads[hash]` is the last place
// a gram ended, `prev[end]` the place before it. It lives inside `ActiveSequence` and only ever reads that chat's
// `all_tokens`, so a prefix-cache hit brings no other chat's text along, and it is dropped with the chat. Each token is
// indexed once (a scan of the whole history per step would cost milliseconds at 256K tokens).

use onecat_plan::PromptLookupConfig;

/// Longest repeated tail that is told apart.
const MAX_MATCH: usize = 32;
/// Most earlier places compared per lookup.
const MAX_HOPS: usize = 32;
/// Longest gram behind the index.
const MAX_GRAM: usize = 4;
const MAX_HEADS_LOG2: u32 = 20;
/// Match length from which a repeat counts as medium / long.
const CLASS_BOUNDS: [usize; 2] = [8, 16];
/// Chance that a copied token is right before the chat has shown its own rate (short, medium, long repeats; from
/// replays of saved answers, see docs/features/prompt-lookup.md), and how many tokens that guess weighs.
const CLASS_PRIOR: [f64; 3] = [0.55, 0.75, 0.92];
const PRIOR_WEIGHT: f64 = 4.0;
/// Weight kept by the older outcomes at each new lookup.
const DECAY: f64 = 0.9;
/// The longest pause is this many times the configured one.
const MAX_PAUSE_FACTOR: u32 = 16;

/// An earlier place where the chat's last `len` tokens stood: the draft continues at `src`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Repeat {
    pub(super) src: usize,
    pub(super) len: usize,
}

impl Repeat {
    fn class(self) -> usize {
        CLASS_BOUNDS.iter().filter(|&&b| self.len >= b).count()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ChatLookup {
    gram: usize,
    heads: Vec<u32>,
    prev: Vec<u32>,
    /// Gram ends up to here (inclusive) are in the index.
    indexed: usize,
    /// `(source, text length)` of the last draft: a copy usually goes on from there.
    last: Option<(usize, usize)>,
    /// The repeat behind the round in flight.
    pub(super) drafted: Option<Repeat>,
    /// The last repeat found and the text length then: if another step runs instead, what the chat writes next still
    /// tells whether the copy would have been right.
    watched: Option<(Repeat, usize)>,
    /// `(right, tried)` tokens per class, decayed.
    seen: [(f64, f64); 3],
    /// How many usual steps the lookup rounds put this chat ahead of (or, negative, behind) decoding without them.
    /// The scheduler keeps it above a small bound, so a chat that writes new text next to copying ones, or whose
    /// repeats mislead, loses about `lag` at most.
    pub(super) lead: f64,
    misses: u32,
    pause_left: u32,
    next_pause: u32,
}

impl ChatLookup {
    /// `room`: most tokens the chat can reach (prompt + longest answer), which sizes the table.
    pub(super) fn new(cfg: &PromptLookupConfig, room: usize) -> Self {
        let log2 = room.max(1024).next_power_of_two().ilog2();
        Self {
            gram: cfg.min_match.min(MAX_GRAM),
            heads: vec![0; 1 << log2.min(MAX_HEADS_LOG2)],
            prev: Vec::new(),
            indexed: 0,
            last: None,
            drafted: None,
            watched: None,
            seen: [(0.0, 0.0); 3],
            lead: 0.0,
            misses: 0,
            pause_left: 0,
            next_pause: cfg.pause,
        }
    }

    fn bucket(&self, gram: &[i32]) -> usize {
        let hash = gram.iter().fold(0u64, |h, &t| {
            (h ^ u64::from(t as u32)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        });
        (hash >> (64 - self.heads.len().ilog2())) as usize
    }

    /// Indexes every gram that ends before the end of `text`, at most `budget` of them. True when all are in.
    pub(super) fn extend(&mut self, text: &[i32], budget: &mut usize) -> bool {
        let want = text.len().saturating_sub(1);
        if self.indexed == 0 {
            self.indexed = self.gram - 1;
        }
        let end = want.min(self.indexed.saturating_add(*budget));
        if self.prev.len() <= end {
            self.prev.resize(end + 1, 0);
        }
        for e in self.indexed + 1..=end {
            let b = self.bucket(&text[e - self.gram..e]);
            self.prev[e] = self.heads[b];
            self.heads[b] = e as u32;
        }
        *budget -= end.saturating_sub(self.indexed);
        self.indexed = self.indexed.max(end);
        self.indexed >= want
    }

    /// The longest earlier repeat (`min..=MAX_MATCH` tokens) of the end of `text`; the newest one among equals.
    pub(super) fn find(&self, text: &[i32], min: usize) -> Option<Repeat> {
        let n = text.len();
        if n <= self.gram || self.indexed + 1 < n {
            return None;
        }
        let matched = |end: usize| {
            text[..end]
                .iter()
                .rev()
                .zip(text.iter().rev())
                .take(MAX_MATCH)
                .take_while(|(a, b)| a == b)
                .count()
        };
        let mut best: Option<Repeat> = None;
        let mut offer = |end: usize| {
            let len = matched(end);
            if len >= min && best.is_none_or(|b| len > b.len) {
                best = Some(Repeat { src: end, len });
            }
            len >= MAX_MATCH
        };
        // The place where the last draft went on, first: long copies stay on one source.
        if let Some((src, at)) = self.last
            && offer(src + (n - at))
        {
            return best;
        }
        let mut end = self.heads[self.bucket(&text[n - self.gram..])] as usize;
        for _ in 0..MAX_HOPS {
            if end == 0 || offer(end) {
                break;
            }
            end = self.prev[end] as usize;
        }
        best
    }

    /// The next `k` tokens after `r`; a source that reaches the end of the text repeats (short periods).
    pub(super) fn draft(&mut self, text: &[i32], r: Repeat, k: usize, out: &mut Vec<i32>) {
        let period = text.len() - r.src;
        out.extend((0..k).map(|i| text[r.src + i % period]));
        self.last = Some((r.src, text.len()));
        self.drafted = Some(r);
        self.watched = None;
    }

    /// Scores the repeat watched since the last step against the text written since, then watches `next`.
    pub(super) fn watch(&mut self, text: &[i32], next: Option<Repeat>) {
        if let Some((r, at)) = self.watched
            && text.len() > at
        {
            let new = &text[at..];
            let period = at - r.src;
            let right = (0..new.len())
                .take_while(|&i| text[r.src + i % period] == new[i])
                .count();
            self.score(r, right, new.len());
        }
        self.watched = next.map(|r| (r, text.len()));
    }

    /// `right` of `k` copied tokens were right, up to the first wrong one.
    fn score(&mut self, r: Repeat, right: usize, k: usize) {
        for s in &mut self.seen {
            *s = (s.0 * DECAY, s.1 * DECAY);
        }
        let s = &mut self.seen[r.class()];
        s.0 += right as f64;
        s.1 += (right + usize::from(right < k)) as f64;
    }

    /// Tokens a round with `k` drafts from `r` should yield (1 without an accepted draft).
    pub(super) fn expected(&self, r: Repeat, k: usize) -> f64 {
        let c = r.class();
        let (hit, tried) = self.seen[c];
        let p = (hit + CLASS_PRIOR[c] * PRIOR_WEIGHT) / (tried + PRIOR_WEIGHT);
        (0..k).fold(1.0, |sum, _| 1.0 + p * sum)
    }

    /// True while the chat pauses after misses; each call is one of its decode steps.
    pub(super) fn paused(&mut self) -> bool {
        let paused = self.pause_left > 0;
        self.pause_left = self.pause_left.saturating_sub(1);
        paused
    }

    /// Books a verified draft of `k` tokens; true when the chat starts a pause.
    pub(super) fn observe(&mut self, cfg: &PromptLookupConfig, accepted: usize, k: usize) -> bool {
        let Some(r) = self.drafted.take() else {
            return false;
        };
        self.score(r, accepted, k);
        if accepted > 0 {
            self.misses = 0;
            self.next_pause = cfg.pause;
            return false;
        }
        self.last = None;
        self.misses += 1;
        if self.misses < cfg.misses {
            return false;
        }
        self.misses = 0;
        self.pause_left = self.next_pause;
        self.next_pause = (self.next_pause * 2).min(cfg.pause * MAX_PAUSE_FACTOR);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PromptLookupConfig {
        PromptLookupConfig::default()
    }

    fn indexed(text: &[i32]) -> ChatLookup {
        let mut c = ChatLookup::new(&cfg(), text.len());
        assert!(c.extend(text, &mut usize::MAX.clone()));
        c
    }

    /// The plain definition `find` must agree with.
    fn scan(text: &[i32], min: usize) -> Option<usize> {
        let n = text.len();
        (1..n)
            .map(|e| {
                (0..e.min(MAX_MATCH))
                    .take_while(|&i| text[e - 1 - i] == text[n - 1 - i])
                    .count()
            })
            .max()
            .filter(|&l| l >= min)
    }

    #[test]
    fn finds_the_longest_and_newest_repeat() {
        let text = [1, 2, 3, 4, 5, 6, 90, 9, 2, 3, 4, 5, 6, 91, 9, 2, 3, 4, 5, 6];
        let mut c = indexed(&text);
        let r = c.find(&text, 5).unwrap();
        assert_eq!(r, Repeat { src: 13, len: 6 });
        let mut out = Vec::new();
        c.draft(&text, r, 3, &mut out);
        assert_eq!(out, [91, 9, 2]);
        assert_eq!(c.find(&text, 7), None);
    }

    #[test]
    fn a_short_period_is_continued() {
        let text = [7, 1, 2, 3, 1, 2, 3, 1, 2, 3];
        let mut c = indexed(&text);
        let r = c.find(&text, 5).unwrap();
        let mut out = Vec::new();
        c.draft(&text, r, 7, &mut out);
        assert_eq!(out, [1, 2, 3, 1, 2, 3, 1]);
    }

    #[test]
    fn agrees_with_a_full_scan_while_the_text_grows() {
        let mut state = 11u64;
        let mut text = Vec::new();
        let mut c = ChatLookup::new(&cfg(), 2000);
        for step in 0..2000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            // Copies of random spans between random tokens.
            if step % 40 > 12 && text.len() > 100 {
                let back = 60 + step / 40;
                text.push(text[text.len() - back]);
            } else {
                text.push((state >> 40) as i32 % 50);
            }
            assert!(c.extend(&text, &mut usize::MAX.clone()));
            assert_eq!(
                c.find(&text, 5).map(|r| r.len),
                scan(&text, 5),
                "step {step}"
            );
        }
    }

    #[test]
    fn indexing_is_spread_over_steps() {
        let text: Vec<i32> = (0..100).chain(0..10).collect();
        let mut c = ChatLookup::new(&cfg(), text.len());
        let mut budget = 60;
        assert!(!c.extend(&text, &mut budget));
        assert_eq!(budget, 0);
        assert_eq!(c.find(&text, 5), None);
        assert!(c.extend(&text, &mut 60));
        assert_eq!(c.find(&text, 5), Some(Repeat { src: 10, len: 10 }));
    }

    #[test]
    fn misses_pause_the_chat_longer_each_time() {
        let mut c = ChatLookup::new(&cfg(), 64);
        let r = Repeat { src: 5, len: 5 };
        let lookup = |c: &mut ChatLookup, accepted| {
            c.drafted = Some(r);
            c.observe(&cfg(), accepted, 7)
        };
        let steps = |c: &mut ChatLookup| (0..1000).take_while(|_| c.paused()).count();
        let mut pauses = Vec::new();
        for _ in 0..6 {
            assert!(!lookup(&mut c, 0));
            assert!(lookup(&mut c, 0));
            pauses.push(steps(&mut c));
        }
        assert_eq!(pauses, [4, 8, 16, 32, 64, 64]);
        // One accepted token starts over, and a miss between hits never pauses.
        assert!(!lookup(&mut c, 1));
        assert!(!lookup(&mut c, 0));
        assert!(!lookup(&mut c, 2));
        assert!(!lookup(&mut c, 0));
        assert!(lookup(&mut c, 0));
        assert_eq!(steps(&mut c), 4);
    }

    #[test]
    fn a_repeat_that_was_not_used_is_still_scored() {
        let mut text: Vec<i32> = (0..40).chain(5..25).collect();
        let mut c = indexed(&text);
        let r = c.find(&text, 5).unwrap();
        let before = c.expected(r, 7);
        c.watch(&text, Some(r));
        c.watch(&text, Some(r));
        assert_eq!(c.expected(r, 7), before, "nothing written yet");
        text.extend([25, 26, 27]);
        c.watch(&text, Some(r));
        assert!(c.expected(r, 7) > before);
        text.push(99);
        c.watch(&text, None);
        assert!(c.expected(r, 7) < before);
        let last = c.expected(r, 7);
        text.push(1);
        c.watch(&text, None);
        assert_eq!(c.expected(r, 7), last, "nothing watched");
    }

    #[test]
    fn the_estimate_follows_the_chat() {
        let mut c = ChatLookup::new(&cfg(), 64);
        let (short, long) = (Repeat { src: 1, len: 5 }, Repeat { src: 1, len: 20 });
        assert!(c.expected(long, 7) > c.expected(short, 7));
        let before = c.expected(short, 7);
        c.drafted = Some(short);
        c.observe(&cfg(), 0, 7);
        assert!(c.expected(short, 7) < before);
        for _ in 0..5 {
            c.drafted = Some(short);
            c.observe(&cfg(), 7, 7);
        }
        assert!(c.expected(short, 7) > 5.0, "{}", c.expected(short, 7));
    }
}
