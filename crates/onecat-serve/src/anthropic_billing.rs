// SPDX-License-Identifier: Apache-2.0
//! Optional removal of the client billing line from the Anthropic route's system text.
//!
//! Claude Code puts `x-anthropic-billing-header: cc_version=<version>.<digits>; ...` at the start
//! of its system prompt. The digits depend on the session's first user message, so two sessions
//! with the same system prompt and tools differ from about the 40th prompt token on, and the
//! prefix cache can share nothing between them. The line carries no instruction for the model.
//!
//! With `ONECAT_ANTHROPIC_DROP_BILLING_LINE=1` (read once; any other value or unset = off) the
//! route removes that line where the client puts it: as the first line of a system text block,
//! or of a plain-string system prompt. A block that held only the line is dropped, so the
//! rendered prompt equals the one the client sends with the line switched off on its side
//! (`CLAUDE_CODE_ATTRIBUTION_HEADER=0`). Nothing else changes: the same text later in the
//! system prompt, in user or tool text, or in non-text blocks stays as it is.

use std::sync::OnceLock;

use crate::anthropic_types::{AnthropicContentBlock, AnthropicSystem};

/// Environment switch name.
pub(crate) const DROP_BILLING_LINE_ENV: &str = "ONECAT_ANTHROPIC_DROP_BILLING_LINE";

/// The prefix that marks the line (ASCII, compared exactly, case-sensitive).
pub(crate) const BILLING_LINE_PREFIX: &str = "x-anthropic-billing-header:";

/// `true` only when the switch is exactly `1`. Read once per process.
pub(crate) fn drop_billing_line_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_value_on(std::env::var(DROP_BILLING_LINE_ENV).ok().as_deref()))
}

fn switch_value_on(v: Option<&str>) -> bool {
    v == Some("1")
}

/// Removes a leading billing line from `text`. Returns `None` when `text` does not start with it.
/// The line ends at the first `\n` (included in the removal) or at the end of the text.
fn strip_leading_line(text: &str) -> Option<&str> {
    if !text.starts_with(BILLING_LINE_PREFIX) {
        return None;
    }
    Some(match text.find('\n') {
        Some(i) => &text[i + 1..],
        None => "",
    })
}

/// Applies the rule to a whole system prompt. Pure: no environment access.
pub(crate) fn drop_billing_line(system: Option<AnthropicSystem>) -> Option<AnthropicSystem> {
    match system? {
        AnthropicSystem::Text(s) => match strip_leading_line(&s) {
            Some(rest) => Some(AnthropicSystem::Text(rest.to_string())),
            None => Some(AnthropicSystem::Text(s)),
        },
        AnthropicSystem::Blocks(blocks) => {
            let mut out: Vec<AnthropicContentBlock> = Vec::with_capacity(blocks.len());
            for mut blk in blocks {
                let is_text = matches!(blk.kind.as_str(), "text" | "input_text" | "output_text");
                let rest = if is_text {
                    blk.text
                        .as_ref()
                        .and_then(|v| v.as_str())
                        .and_then(strip_leading_line)
                        .map(str::to_owned)
                } else {
                    None
                };
                match rest {
                    Some(r) if r.is_empty() => {} // the block held only the line: drop it
                    Some(r) => {
                        blk.text = Some(serde_json::Value::String(r));
                        out.push(blk);
                    }
                    None => out.push(blk),
                }
            }
            Some(AnthropicSystem::Blocks(out))
        }
    }
}

/// The route's entry point: the rule when the switch is on, the input unchanged when it is off.
pub(crate) fn maybe_drop_billing_line(system: Option<AnthropicSystem>) -> Option<AnthropicSystem> {
    if drop_billing_line_enabled() {
        drop_billing_line(system)
    } else {
        system
    }
}

#[cfg(test)]
#[path = "anthropic_billing_tests.rs"]
mod tests;
