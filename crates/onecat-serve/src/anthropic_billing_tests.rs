// SPDX-License-Identifier: Apache-2.0
// Tests for the optional billing-line removal on the Anthropic route (`anthropic_billing.rs`).

use serde_json::{Value, json};

use super::*;
use crate::anthropic::{AnthropicPromptInput, prepare_anthropic_prompt};
use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};
use crate::parsers::ParserFamily;
use crate::status::AnthropicCountTokensRequest;

const LINE_A: &str = "x-anthropic-billing-header: cc_version=9.9.9.179; cc_entrypoint=sdk-cli;";
const LINE_B: &str = "x-anthropic-billing-header: cc_version=9.9.9.774; cc_entrypoint=sdk-cli;";

fn sys(v: Value) -> Option<AnthropicSystem> {
    Some(serde_json::from_value(v).unwrap())
}

fn as_json(s: &Option<AnthropicSystem>) -> Value {
    match s {
        None => Value::Null,
        Some(AnthropicSystem::Text(t)) => json!(t),
        Some(AnthropicSystem::Blocks(b)) => Value::Array(
            b.iter()
                .map(|x| json!({"type": x.kind, "text": x.text}))
                .collect(),
        ),
    }
}

/// Renders a request body the way `/v1/messages` and `/v1/messages/count_tokens` do (DeepSeek-V4.1),
/// with the rule applied (`strip = true`) or not.
fn render(body: &Value, strip: bool) -> String {
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let req: AnthropicCountTokensRequest = serde_json::from_value(body.clone()).unwrap();
    let mut input: AnthropicPromptInput = req.into();
    if strip {
        input.system = drop_billing_line(input.system);
    }
    prepare_anthropic_prompt(&renderer, ParserFamily::DeepSeekV41, input)
        .unwrap()
        .rendered
        .text
}

fn common_prefix_chars(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

#[test]
fn switch_parse_is_strict() {
    assert_eq!(parse_switch(Some("1")), Ok(true));
    for v in [None, Some(""), Some("0")] {
        assert_eq!(parse_switch(v), Ok(false), "{v:?}");
    }
    for v in [
        "true", "on", "yes", "TRUE", " 1", "1 ", "01", "2", "-1", "0 ", "off", "1\n",
    ] {
        let err = parse_switch(Some(v)).expect_err(v);
        assert!(err.starts_with(DROP_BILLING_LINE_ENV), "{err}");
        assert!(err.contains(&format!("{v:?}")), "{err}");
    }
}

/// The start check reads the real environment, so it agrees with the pure parse for whatever the
/// test run sets: unset -> Ok(false), `1` -> Ok(true), a wrong value -> refused. Run the test binary
/// with the variable unset, `1` and e.g. `true` to see all three.
#[test]
fn start_check_follows_the_strict_parse_of_the_environment() {
    let raw = std::env::var(DROP_BILLING_LINE_ENV).ok();
    let expect = parse_switch(raw.as_deref());
    let got = check_switch_at_start().map_err(|e| e.to_string());
    assert_eq!(got, expect);
    assert_eq!(drop_billing_line_enabled(), expect == Ok(true));
}

#[test]
fn line_alone_in_a_block_drops_the_block() {
    let got = drop_billing_line(sys(json!([
        {"type": "text", "text": LINE_A},
        {"type": "text", "text": "You are an agent."},
        {"type": "text", "text": "Rules."}
    ])));
    assert_eq!(
        as_json(&got),
        json!([{"type": "text", "text": "You are an agent."}, {"type": "text", "text": "Rules."}])
    );
}

#[test]
fn line_with_trailing_newline_alone_drops_the_block() {
    let got = drop_billing_line(sys(json!([
        {"type": "text", "text": format!("{LINE_A}\n")},
        {"type": "text", "text": "You are an agent."}
    ])));
    assert_eq!(
        as_json(&got),
        json!([{"type": "text", "text": "You are an agent."}])
    );
}

#[test]
fn line_plus_text_in_one_block_keeps_the_text() {
    let got = drop_billing_line(sys(json!([
        {"type": "text", "text": format!("{LINE_A}\nYou are an agent.\nSecond line.")}
    ])));
    assert_eq!(
        as_json(&got),
        json!([{"type": "text", "text": "You are an agent.\nSecond line."}])
    );
}

#[test]
fn plain_string_system_line_plus_text() {
    let got = drop_billing_line(sys(json!(format!("{LINE_A}\nYou are an agent."))));
    assert_eq!(as_json(&got), json!("You are an agent."));
    let only = drop_billing_line(sys(json!(LINE_A)));
    assert_eq!(as_json(&only), json!(""));
}

#[test]
fn line_not_at_the_start_of_a_block_stays() {
    let text = format!("You are an agent.\n{LINE_A}\nMore.");
    let got = drop_billing_line(sys(json!([{"type": "text", "text": text.clone()}])));
    assert_eq!(
        as_json(&got),
        json!([{"type": "text", "text": text.clone()}])
    );
    let got = drop_billing_line(sys(json!(text.clone())));
    assert_eq!(as_json(&got), json!(text));
    // Not the exact prefix: leading space, other case, no colon.
    for t in [
        format!(" {LINE_A}"),
        LINE_A.replace("x-anthropic", "X-Anthropic"),
        LINE_A.replace("header:", "header"),
    ] {
        let got = drop_billing_line(sys(json!([{"type": "text", "text": t.clone()}])));
        assert_eq!(as_json(&got), json!([{"type": "text", "text": t}]));
    }
}

#[test]
fn no_line_and_no_system_are_unchanged() {
    assert!(drop_billing_line(None).is_none());
    let blocks =
        json!([{"type": "text", "text": "You are an agent."}, {"type": "text", "text": "Rules."}]);
    assert_eq!(as_json(&drop_billing_line(sys(blocks.clone()))), blocks);
    assert_eq!(
        as_json(&drop_billing_line(sys(json!("Plain system.")))),
        json!("Plain system.")
    );
}

#[test]
fn line_in_user_text_stays_in_the_rendered_prompt() {
    let body = json!({
        "model": "m",
        "system": [{"type": "text", "text": LINE_A}, {"type": "text", "text": "You are an agent."}],
        "messages": [
            {"role": "user", "content": format!("{LINE_A}\nplease keep this")},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": format!("before\n{LINE_A}\nafter")}]}
        ]
    });
    let on = render(&body, true);
    assert_eq!(on.matches(BILLING_LINE_PREFIX).count(), 2, "{on}");
    assert!(on.contains(&format!("{LINE_A}\nplease keep this")));
    assert!(on.contains(&format!("before\n{LINE_A}\nafter")));
    if drop_billing_line_enabled() {
        return; // the test run sets the switch: the route itself strips, so there is no off arm
    }
    let off = render(&body, false);
    assert_eq!(off.matches(BILLING_LINE_PREFIX).count(), 3);
}

/// Another harness (dsh-like): string system prompt, no billing line, tools. The rule changes nothing.
#[test]
fn other_harness_is_unchanged() {
    let body = json!({
        "model": "m",
        "system": "You are an AI agent.\n\nCheck the exit code.",
        "tools": [{"name": "bash", "description": "Run a command.", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
        "messages": [{"role": "user", "content": "Run echo hi."}]
    });
    assert_eq!(render(&body, true), render(&body, false));
}

fn claude_code_like(line: Option<&str>, task: &str) -> Value {
    let mut system = vec![];
    if let Some(l) = line {
        system.push(json!({"type": "text", "text": l}));
    }
    system.push(json!({"type": "text", "text": "You are an agent built on an SDK.", "cache_control": {"type": "ephemeral"}}));
    system.push(json!({"type": "text", "text": "\nLong instructions.\n\n# Memory\nPath: /work/proj/memory/", "cache_control": {"type": "ephemeral"}}));
    json!({
        "model": "m",
        "system": system,
        "tools": [
            {"name": "Bash", "description": "Executes a bash command.", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"}}, "required": ["command"]}},
            {"name": "Read", "description": "Reads a file.", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}
        ],
        "thinking": {"type": "adaptive", "display": "omitted"},
        "output_config": {"effort": "high"},
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "<system-reminder>\n# gitStatus\nCurrent branch: main\n</system-reminder>\n"},
                {"type": "text", "text": task}
            ]},
            {"role": "system", "content": [{"type": "text", "text": "# Environment\n - Primary working directory: /work/proj"}]}
        ]
    })
}

/// Two sessions of the same harness and project with different first tasks (synthetic fixture of the
/// shape Claude Code 2.1.345 sends). With the rule each equals the client-side switched-off form, and
/// the two share everything up to the first task's text. Without it they part inside the first line.
#[test]
fn two_sessions_share_system_and_tools_with_the_rule() {
    let a = claude_code_like(Some(LINE_A), "Run echo hi.");
    let b = claude_code_like(Some(LINE_B), "List the files.");
    if drop_billing_line_enabled() {
        // The test run sets the switch: the route strips every render, the off arm cannot be built.
        assert_eq!(render(&a, false), render(&a, true));
        return;
    }
    let (ra, rb) = (render(&a, true), render(&b, true));
    assert_eq!(ra, render(&claude_code_like(None, "Run echo hi."), false));
    assert_eq!(
        rb,
        render(&claude_code_like(None, "List the files."), false)
    );
    let shared = common_prefix_chars(&ra, &rb);
    let task_at = ra.find("Run echo hi.").unwrap();
    assert!(ra.contains("## Tools") && ra.find("## Tools").unwrap() < shared);
    assert_eq!(shared, ra[..task_at].chars().count());
    // Off: the sessions part at the billing digits.
    let (oa, ob) = (render(&a, false), render(&b, false));
    let off_shared = common_prefix_chars(&oa, &ob);
    assert!(
        off_shared < oa.find("You are an agent").unwrap(),
        "{off_shared}"
    );
}

/// The rule is used by `/v1/messages` and `/v1/messages/count_tokens` through one function, so with the
/// switch on both see the same prompt. Here: the switch is off in tests, so the route leaves the line.
#[test]
fn route_entry_point_is_off_without_the_switch() {
    if std::env::var(DROP_BILLING_LINE_ENV).ok().as_deref() == Some("1") {
        return; // the test run itself sets the switch: nothing to check here
    }
    let s = sys(json!([{"type": "text", "text": LINE_A}, {"type": "text", "text": "x"}]));
    assert_eq!(as_json(&maybe_drop_billing_line(s.clone())), as_json(&s));
    let body = claude_code_like(Some(LINE_A), "t");
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let req: AnthropicCountTokensRequest = serde_json::from_value(body).unwrap();
    let text = prepare_anthropic_prompt(&renderer, ParserFamily::DeepSeekV41, req.into())
        .unwrap()
        .rendered
        .text;
    assert!(text.contains(LINE_A));
}

/// Local check on real captured request bodies (not in the repository). Set
/// `ONECAT_W25_BILLING_FIXTURE=<dir>` with `on-a.json`, `on-b.json` (switch on in the client, two
/// sessions) and `off-a.json`, `off-b.json` (`CLAUDE_CODE_ATTRIBUTION_HEADER=0`, same two tasks): each
/// file holds `{"body": <request>}`. The test asserts rule(on-x) == off-x and writes the four rendered
/// prompts to `<dir>/rendered-*.txt` for counting tokens outside.
#[test]
fn captured_sessions_fixture() {
    let Ok(dir) = std::env::var("ONECAT_W25_BILLING_FIXTURE") else {
        return;
    };
    let load = |n: &str| -> Value {
        let v: Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{n}.json")).unwrap())
                .unwrap();
        let mut b = v["body"].clone();
        b.as_object_mut().unwrap().remove("metadata");
        b
    };
    for x in ["a", "b"] {
        let on = load(&format!("on-{x}"));
        let off = load(&format!("off-{x}"));
        let ruled = render(&on, true);
        let plain_off = render(&off, false);
        assert_eq!(
            ruled, plain_off,
            "session {x}: rule(on) differs from client-off"
        );
        std::fs::write(format!("{dir}/rendered-ruled-{x}.txt"), &ruled).unwrap();
        std::fs::write(format!("{dir}/rendered-on-{x}.txt"), render(&on, false)).unwrap();
    }
}
