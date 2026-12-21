// SPDX-License-Identifier: Apache-2.0
//! T2, offline half (W25): when a harness sends a model answer back as history, does the engine's
//! prompt for the next turn begin with exactly the text the model wrote?
//!
//! For each synthetic DeepSeek-V4.1 answer `g` (text after the prompt's `<think>`, up to the end
//! token): parse it as the server does, build the response a client receives (Anthropic blocks for a
//! Claude Code-shaped client, an OpenAI message for a dsh-shaped client; both the complete and the
//! streaming parser), send it back with one tool result, render turn 2 and compare with
//! `turn1 + g + <｜end▁of▁sentence｜>`. Reported per case: full match, match through `</think>`,
//! first differing character. The answer texts are made up here; no user chat is used.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::anthropic::{AnthropicPromptInput, prepare_anthropic_prompt};
use crate::anthropic_stream::build_anthropic_response;
use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};
use crate::openai::openai_prompt::{ChatPromptInput, prepare_chat_prompt};
use crate::openai_types::ChatCompletionRequest;
use crate::parsers::{
    CompletedToolCall, OutputStreamParser, ParsedEvent, ParsedOutput, ParserFamily,
    ToolParamSchemaIndex, parse_complete_with_finish_stop_and_tools,
};
use crate::status::AnthropicCountTokensRequest;
use onecat_engine::FinishReason;

const EOS: &str = "<｜end▁of▁sentence｜>";

fn tools_anthropic() -> Value {
    json!([
        {"name": "Bash", "description": "Run a shell command.", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"}, "timeout": {"type": "number"}}, "required": ["command"]}},
        {"name": "Read", "description": "Read a file.", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["file_path"]}},
        {"name": "Edit", "description": "Replace text in a file.", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}, "required": ["file_path", "old_string", "new_string"]}},
        {"name": "Write", "description": "Write a file.", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"]}},
        {"name": "TodoWrite", "description": "Update the todo list.", "input_schema": {"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object"}}}, "required": ["todos"]}}
    ])
}

fn tools_openai() -> Value {
    Value::Array(
        tools_anthropic()
            .as_array()
            .unwrap()
            .iter()
            .map(|t| json!({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}))
            .collect(),
    )
}

fn renderer() -> ChatTemplateRenderer {
    ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41)
}

fn p(name: &str, string: bool, v: &str) -> String {
    format!("<｜DSML｜ parameter name=\"{name}\" string=\"{string}\">{v}</｜DSML｜ parameter>\n")
}

fn calls(invokes: &[(&str, Vec<String>)]) -> String {
    let mut s = String::from("<｜DSML｜ calls>\n");
    for (name, params) in invokes {
        s.push_str(&format!("<｜DSML｜ invoke name=\"{name}\">\n"));
        for x in params {
            s.push_str(x);
        }
        s.push_str("</｜DSML｜ invoke>\n");
    }
    s.push_str("</｜DSML｜ calls>");
    s
}

/// (name, answer text as the model writes it after `<think>`, without the end token).
fn cases() -> Vec<(&'static str, String)> {
    let think = "The user wants the tests run. I will run them with cargo and look at the output.";
    let bash = calls(&[(
        "Bash",
        vec![
            p("command", true, "cargo test -p demo"),
            p("description", true, "Run the tests"),
        ],
    )]);
    vec![
        ("01 think + one call", format!("{think}</think>\n\n{bash}")),
        (
            "02 think + text + call",
            format!("{think}</think>I will run the tests now.\n\n{bash}"),
        ),
        (
            "03 think ends with newline",
            format!("{think}\n</think>\n\n{bash}"),
        ),
        (
            "04 think starts with newline",
            format!("\n{think}</think>\n\n{bash}"),
        ),
        (
            "05 final answer, no call",
            format!("{think}</think>All 12 tests pass. Nothing else to do."),
        ),
        (
            "06 final answer with markdown",
            format!("{think}</think>## Result\n\n- 12 passed\n- 0 failed\n\n```text\nok\n```"),
        ),
        (
            "07 two calls",
            format!(
                "{think}</think>\n\n{}",
                calls(&[
                    ("Read", vec![p("file_path", true, "/work/src/lib.rs")]),
                    ("Read", vec![p("file_path", true, "/work/src/main.rs")]),
                ])
            ),
        ),
        (
            "08 integer param",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "Read",
                    vec![
                        p("file_path", true, "/work/src/lib.rs"),
                        p("offset", false, "120"),
                        p("limit", false, "40")
                    ]
                )])
            ),
        ),
        (
            "09 float timeout",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "Bash",
                    vec![
                        p("command", true, "sleep 1"),
                        p("timeout", false, "60000.0")
                    ]
                )])
            ),
        ),
        (
            "10 boolean param",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "Edit",
                    vec![
                        p("file_path", true, "/work/a.py"),
                        p("old_string", true, "x = 1"),
                        p("new_string", true, "x = 2"),
                        p("replace_all", false, "true")
                    ]
                )])
            ),
        ),
        (
            "11 array of objects",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "TodoWrite",
                    vec![p(
                        "todos",
                        false,
                        "[{\"content\": \"Run tests\", \"status\": \"in_progress\"}]"
                    )]
                )])
            ),
        ),
        (
            "12 array compact JSON",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "TodoWrite",
                    vec![p(
                        "todos",
                        false,
                        "[{\"content\":\"Run tests\",\"status\":\"in_progress\"}]"
                    )]
                )])
            ),
        ),
        (
            "13 multi-line file content",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "Write",
                    vec![
                        p("file_path", true, "/work/a.py"),
                        p("content", true, "def f(x):\n    return x + 1\n")
                    ]
                )])
            ),
        ),
        (
            "14 edit with quotes and tabs",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "Edit",
                    vec![
                        p("file_path", true, "/work/a.c"),
                        p("old_string", true, "printf(\"%d\\n\", x);"),
                        p("new_string", true, "\tprintf(\"%d %d\\n\", x, y);")
                    ]
                )])
            ),
        ),
        (
            "15 params out of schema order",
            format!(
                "{think}</think>\n\n{}",
                calls(&[(
                    "Bash",
                    vec![
                        p("description", true, "List files"),
                        p("command", true, "ls -la")
                    ]
                )])
            ),
        ),
        (
            "16 value with surrounding spaces",
            format!(
                "{think}</think>\n\n{}",
                calls(&[("Bash", vec![p("command", true, " ls  ")])])
            ),
        ),
        (
            "17 Chinese reasoning",
            format!("用户想运行测试。我会用 cargo 运行。</think>\n\n{bash}"),
        ),
        (
            "18 text after the call",
            format!("{think}</think>\n\n{bash}\nDone."),
        ),
        (
            "19 no blank line before call",
            format!("{think}</think>{bash}"),
        ),
        ("20 empty reasoning", format!("</think>\n\n{bash}")),
    ]
}

/// Builds a [`ParsedOutput`] the way the streaming route does: the parser fed in small pieces.
fn parse_streaming(g: &str, schemas: Option<Arc<ToolParamSchemaIndex>>) -> ParsedOutput {
    let mut sp =
        OutputStreamParser::with_tool_schemas(ParserFamily::DeepSeekV41, true, true, true, schemas);
    let mut evs = Vec::new();
    let chars: Vec<char> = g.chars().collect();
    for chunk in chars.chunks(3) {
        evs.extend(sp.push(&chunk.iter().collect::<String>()));
    }
    evs.extend(sp.finish_with_reason(FinishReason::Stop));
    let mut out = ParsedOutput::default();
    let mut reasoning = String::new();
    let mut seen_reasoning = false;
    let mut calls: Vec<(String, String, String, bool)> = Vec::new();
    for e in evs {
        match e {
            ParsedEvent::Reasoning(r) => {
                seen_reasoning = true;
                reasoning.push_str(&r)
            }
            ParsedEvent::Content(c) => out.content.push_str(&c),
            ParsedEvent::ToolStart { id, name, .. } => calls.push((id, name, String::new(), false)),
            ParsedEvent::ToolArgsDelta { index, delta } => calls[index].2.push_str(&delta),
            ParsedEvent::ToolComplete { index } => calls[index].3 = true,
        }
    }
    if seen_reasoning {
        out.reasoning = Some(reasoning);
    }
    out.tool_calls = calls
        .into_iter()
        .filter(|c| c.3)
        .map(|(id, name, arguments, _)| CompletedToolCall {
            id,
            name,
            arguments,
        })
        .collect();
    out
}

fn turn1_messages() -> Value {
    json!([{"role": "user", "content": "Please run the tests of this crate."}])
}

fn render_anthropic(messages: Value) -> String {
    let body = json!({
        "model": "m", "system": "You are a coding agent.", "tools": tools_anthropic(),
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "messages": messages,
    });
    let req: AnthropicCountTokensRequest = serde_json::from_value(body).unwrap();
    let input: AnthropicPromptInput = req.into();
    prepare_anthropic_prompt(&renderer(), ParserFamily::DeepSeekV41, input)
        .unwrap()
        .rendered
        .text
}

fn render_openai(messages: Value) -> String {
    let mut msgs = vec![json!({"role": "system", "content": "You are a coding agent."})];
    msgs.extend(messages.as_array().unwrap().iter().cloned());
    let req: ChatCompletionRequest =
        serde_json::from_value(json!({"model": "m", "messages": msgs, "tools": tools_openai()}))
            .unwrap();
    prepare_chat_prompt(
        &renderer(),
        ParserFamily::DeepSeekV41,
        ChatPromptInput {
            messages: req.messages,
            tools: req.tools,
            tool_choice: req.tool_choice,
            parallel_tool_calls: req.parallel_tool_calls,
            response_format: req.response_format,
            enable_thinking: req.enable_thinking,
            reasoning_effort: req.reasoning_effort,
            chat_template_kwargs: req.chat_template_kwargs,
            add_generation_prompt: true,
            min_pixels: req.min_pixels,
            max_pixels: req.max_pixels,
        },
    )
    .unwrap()
    .rendered
    .text
}

/// Turn-2 messages a Claude Code-shaped client sends: the response blocks as received, then results.
fn claude_turn2(parsed: ParsedOutput) -> Value {
    let resp = build_anthropic_response("msg".into(), "m".into(), FinishReason::Stop, parsed, 0, 0);
    let blocks = serde_json::to_value(&resp.content).unwrap();
    let mut msgs = turn1_messages().as_array().unwrap().clone();
    msgs.push(json!({"role": "assistant", "content": blocks.clone()}));
    let results: Vec<Value> = blocks
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .map(|b| json!({"type": "tool_result", "tool_use_id": b["id"], "content": "ok"}))
        .collect();
    if results.is_empty() {
        msgs.push(json!({"role": "user", "content": "Thanks."}));
    } else {
        msgs.push(json!({"role": "user", "content": results}));
    }
    Value::Array(msgs)
}

/// Turn-2 messages a dsh-shaped client sends: reasoning_content, content, tool_calls as received.
fn openai_turn2(parsed: ParsedOutput) -> Value {
    let tcs: Vec<Value> = parsed
        .tool_calls
        .iter()
        .map(|t| json!({"id": t.id, "type": "function", "function": {"name": t.name, "arguments": t.arguments}}))
        .collect();
    let mut a = json!({"role": "assistant", "content": if parsed.content.is_empty() { Value::Null } else { json!(parsed.content) }});
    if let Some(r) = &parsed.reasoning {
        a["reasoning_content"] = json!(r);
    }
    if !tcs.is_empty() {
        a["tool_calls"] = Value::Array(tcs.clone());
    }
    let mut msgs = turn1_messages().as_array().unwrap().clone();
    msgs.push(a);
    if tcs.is_empty() {
        msgs.push(json!({"role": "user", "content": "Thanks."}));
    } else {
        for t in &tcs {
            msgs.push(json!({"role": "tool", "tool_call_id": t["id"], "content": "ok"}));
        }
    }
    Value::Array(msgs)
}

/// (full answer reproduced, reproduced through `</think>`, first differing char offset in `g`+EOS).
fn compare(turn1: &str, g: &str, turn2: &str) -> (bool, bool, Option<usize>) {
    let want = format!("{turn1}{g}{EOS}");
    let think_end = g
        .find("</think>")
        .map(|i| turn1.len() + i + "</think>".len());
    let full = turn2.starts_with(&want);
    let diff = if full {
        None
    } else {
        let k = want
            .bytes()
            .zip(turn2.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        Some(k.saturating_sub(turn1.len()))
    };
    let think = match think_end {
        Some(e) => turn2.len() >= e && turn2.as_bytes()[..e] == want.as_bytes()[..e],
        None => false,
    };
    (full, think, diff)
}

#[test]
fn t2_rerender_table() {
    let schemas =
        ToolParamSchemaIndex::from_raw_tools(tools_openai().as_array().map(|v| v.as_slice()));
    let t1_a = render_anthropic(turn1_messages());
    let t1_o = render_openai(turn1_messages());
    assert!(t1_a.ends_with("<｜Assistant｜><think>") && t1_o.ends_with("<｜Assistant｜><think>"));
    let mut rows = Vec::new();
    let (mut n, mut full_n, mut think_n) = (0, 0, 0);
    for (name, g) in cases() {
        for (route, streaming) in [
            ("anthropic", false),
            ("anthropic", true),
            ("openai", false),
            ("openai", true),
        ] {
            let parsed = if streaming {
                parse_streaming(&g, schemas.clone())
            } else {
                parse_complete_with_finish_stop_and_tools(
                    ParserFamily::DeepSeekV41,
                    &g,
                    true,
                    true,
                    true,
                    FinishReason::Stop,
                    None,
                    schemas.clone(),
                )
            };
            let (t1, t2) = if route == "anthropic" {
                (&t1_a, render_anthropic(claude_turn2(parsed)))
            } else {
                (&t1_o, render_openai(openai_turn2(parsed)))
            };
            let (full, think, diff) = compare(t1, &g, &t2);
            n += 1;
            full_n += usize::from(full);
            think_n += usize::from(think);
            let ctx = diff.map(|d| {
                let w = format!("{g}{EOS}");
                let s = w
                    .char_indices()
                    .map(|(i, _)| i)
                    .rfind(|&i| i <= d)
                    .unwrap_or(0);
                let got = &t2[t1.len() + s..];
                format!(
                    " want {:?} got {:?}",
                    w[s..].chars().take(40).collect::<String>(),
                    got.chars().take(40).collect::<String>()
                )
            });
            rows.push(format!(
                "{name:32} {route:9} {:9} full={} think={} first_diff={}{}",
                if streaming { "stream" } else { "complete" },
                u8::from(full),
                u8::from(think),
                diff.map_or("-".into(), |d| d.to_string()),
                ctx.unwrap_or_default()
            ));
        }
    }
    let report = format!(
        "T2 offline: {n} rows; full answer reproduced {full_n}; reproduced through </think> {think_n}\n{}\n",
        rows.join("\n")
    );
    println!("{report}");
    if let Ok(path) = std::env::var("ONECAT_W25_T2_OUT") {
        std::fs::write(path, &report).unwrap();
    }
}
