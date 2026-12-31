// SPDX-License-Identifier: Apache-2.0
//! Optional removal of the client billing line from the Anthropic route's system text.
//!
//! Claude Code puts `x-anthropic-billing-header: cc_version=<version>.<digits>; ...` at the start
//! of its system prompt. The digits depend on the session's first user message, so two sessions
//! with the same system prompt and tools differ from about the 40th prompt token on, and the
//! prefix cache can share nothing between them. The line carries no instruction for the model.
//!
//! `ONECAT_ANTHROPIC_DROP_BILLING_LINE`: unset, empty or `0` = off (default), `1` = on; any other
//! value is refused when the server starts (`check_switch_at_start`, before the port is bound),
//! which also logs the state once. Read once per process.
//!
//! With the switch on, the route removes the line wherever it starts a system text: the first line
//! of **every** system text block that starts with `x-anthropic-billing-header:`, and of a
//! plain-string system prompt. A block that held only the line is dropped, so the rendered prompt
//! equals the one the client sends with the line switched off on its side
//! (`CLAUDE_CODE_ATTRIBUTION_HEADER=0`). Nothing else changes: the same text later in a system
//! block, in user or tool text, or in non-text blocks stays as it is.
//!
//! **One user only.** The line acted as an accidental per-session salt: with it, no two sessions
//! shared more than ~44 prompt tokens. Without it, `cached_tokens` and the time to first token tell
//! a client how far its prompt equals an earlier session's prompt. Use the switch only on a server
//! with a single user, unless the snapshot lookup gets a per-user key (CP-43 W-5).

use std::sync::OnceLock;

use tracing::info;

use crate::anthropic_types::{AnthropicContentBlock, AnthropicSystem};

/// Environment switch name.
pub(crate) const DROP_BILLING_LINE_ENV: &str = "ONECAT_ANTHROPIC_DROP_BILLING_LINE";

/// The prefix that marks the line (ASCII, compared exactly, case-sensitive).
pub(crate) const BILLING_LINE_PREFIX: &str = "x-anthropic-billing-header:";

/// Strict parse: unset, empty or `0` = off, `1` = on, anything else is refused (no spaces, no
/// `true`/`on`). Pure: no environment access.
pub(crate) fn parse_switch(v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{DROP_BILLING_LINE_ENV}={other:?}: expected unset, empty, 0 or 1"
        )),
    }
}

/// The switch's state, read and parsed once per process. A value that is not valid Unicode is
/// refused too.
fn switch_state() -> &'static Result<bool, String> {
    static STATE: OnceLock<Result<bool, String>> = OnceLock::new();
    STATE.get_or_init(|| match std::env::var(DROP_BILLING_LINE_ENV) {
        Ok(v) => parse_switch(Some(&v)),
        Err(std::env::VarError::NotPresent) => parse_switch(None),
        Err(std::env::VarError::NotUnicode(v)) => Err(format!(
            "{DROP_BILLING_LINE_ENV}={v:?}: expected unset, empty, 0 or 1"
        )),
    })
}

/// Server start: refuses a wrong value (the server does not start) and logs the state once.
pub(crate) fn check_switch_at_start() -> anyhow::Result<bool> {
    let on = switch_state().clone().map_err(anyhow::Error::msg)?;
    info!(
        drop_billing_line = on,
        "Anthropic route: client billing line in the system text ({DROP_BILLING_LINE_ENV})"
    );
    Ok(on)
}

/// `true` only when the switch parsed as `1`. A refused value never reaches a request: the server
/// stops at start; anywhere else (tests, routers built without `serve`) it counts as off.
pub(crate) fn drop_billing_line_enabled() -> bool {
    matches!(switch_state(), Ok(true))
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
