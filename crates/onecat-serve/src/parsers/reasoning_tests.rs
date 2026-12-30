// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 / V3.2 regression tests: DSML tool calls that begin before `</think>`.

use onecat_engine::FinishReason;

use super::{
    OutputStreamParser, ParsedOutput, ParserFamily, collect_parsed_events, parse_complete,
    parse_complete_with_finish,
};

/// Implicit thinking with drifted `<thinking>...</thinking>` tags and no `</think>`.
const V41_DRIFTED: &str = concat!(
    "<thinking>\nNeed to inspect the repository.\n</thinking>\n",
    "<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"bash\">\n",
    "<｜DSML｜ parameter name=\"command\" string=\"true\">ls -la</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls>",
);
const V41_OMITTED_CLOSE: &str = concat!(
    "Need to inspect the repository.\n",
    "<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"bash\">\n",
    "<｜DSML｜ parameter name=\"command\" string=\"true\">ls -la</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls>",
);
const V32_OMITTED_CLOSE: &str = concat!(
    "Looking up docs.\n",
    "<｜DSML｜function_calls>\n",
    "<｜DSML｜invoke name=\"lookup\">\n",
    "<｜DSML｜parameter name=\"q\" string=\"true\">SM70</｜DSML｜parameter>\n",
    "</｜DSML｜invoke>\n",
    "</｜DSML｜function_calls>",
);

fn stream_chunks<'a>(
    family: ParserFamily,
    chunks: impl IntoIterator<Item = &'a str>,
    implicit: bool,
    parse_tools: bool,
) -> ParsedOutput {
    let mut parser = OutputStreamParser::new(family, implicit, true, parse_tools);
    let mut events = Vec::new();
    for chunk in chunks {
        events.extend(parser.push(chunk));
    }
    events.extend(parser.finish());
    collect_parsed_events(family, events)
}

/// Streams `text` one Unicode char at a time, splitting inside every marker.
fn stream_chars(
    family: ParserFamily,
    text: &str,
    implicit: bool,
    parse_tools: bool,
) -> ParsedOutput {
    stream_chunks(
        family,
        text.split("").filter(|s| !s.is_empty()),
        implicit,
        parse_tools,
    )
}

fn assert_parsed(
    parsed: &ParsedOutput,
    reasoning: Option<&str>,
    content: &str,
    calls: &[(&str, &str)],
) {
    assert_eq!(parsed.reasoning.as_deref(), reasoning);
    assert_eq!(parsed.content, content);
    let got: Vec<_> = parsed
        .tool_calls
        .iter()
        .map(|c| (c.name.as_str(), c.arguments.as_str()))
        .collect();
    assert_eq!(got, calls);
}

/// Asserts the same result non-streamed and streamed one char at a time.
fn assert_both_modes(
    family: ParserFamily,
    text: &str,
    implicit: bool,
    parse_tools: bool,
    reasoning: Option<&str>,
    content: &str,
    calls: &[(&str, &str)],
) {
    let complete = parse_complete(family, text, implicit, true, parse_tools);
    assert_parsed(&complete, reasoning, content, calls);
    let streamed = stream_chars(family, text, implicit, parse_tools);
    assert_parsed(&streamed, reasoning, content, calls);
}

// ---- Implicit close on a DSML block (upstream PR 2448) ----

#[test]
fn dsml_v41_omitted_think_close_non_streaming() {
    let parsed = parse_complete(
        ParserFamily::DeepSeekV41,
        V41_OMITTED_CLOSE,
        true,
        true,
        true,
    );
    assert_parsed(
        &parsed,
        Some("Need to inspect the repository.\n"),
        "",
        &[("bash", "{\"command\":\"ls -la\"}")],
    );
}

#[test]
fn dsml_v41_omitted_think_close_streaming() {
    let parsed = stream_chars(ParserFamily::DeepSeekV41, V41_OMITTED_CLOSE, true, true);
    assert_parsed(
        &parsed,
        Some("Need to inspect the repository.\n"),
        "",
        &[("bash", "{\"command\":\"ls -la\"}")],
    );
}

#[test]
fn dsml_v32_omitted_think_close_non_streaming() {
    let parsed = parse_complete(
        ParserFamily::DeepSeekV32,
        V32_OMITTED_CLOSE,
        true,
        true,
        true,
    );
    assert_parsed(
        &parsed,
        Some("Looking up docs.\n"),
        "",
        &[("lookup", "{\"q\":\"SM70\"}")],
    );
}

#[test]
fn dsml_v32_omitted_think_close_streaming() {
    let parsed = stream_chars(ParserFamily::DeepSeekV32, V32_OMITTED_CLOSE, true, true);
    assert_parsed(
        &parsed,
        Some("Looking up docs.\n"),
        "",
        &[("lookup", "{\"q\":\"SM70\"}")],
    );
}

/// Every V3.2 wrapper spelling closes thinking.
#[test]
fn dsml_v32_every_block_open_closes_thinking() {
    for wrapper in ["function_calls", "tool_calls", "toolcalls", "tool"] {
        let text = V32_OMITTED_CLOSE.replace("function_calls", wrapper);
        assert_both_modes(
            ParserFamily::DeepSeekV32,
            &text,
            true,
            true,
            Some("Looking up docs.\n"),
            "",
            &[("lookup", "{\"q\":\"SM70\"}")],
        );
    }
}

/// A two-chunk split at every char boundary, so each marker is cut at every position.
#[test]
fn dsml_streaming_split_at_every_boundary() {
    for (family, text) in [
        (ParserFamily::DeepSeekV41, V41_OMITTED_CLOSE),
        (ParserFamily::DeepSeekV32, V32_OMITTED_CLOSE),
    ] {
        for (at, _) in text.char_indices() {
            let (head, tail) = text.split_at(at);
            let parsed = stream_chunks(family, [head, tail], true, true);
            let reasoning = parsed.reasoning.as_deref().unwrap_or_default();
            assert!(
                !reasoning.contains("DSML"),
                "{family:?} split at {at}: {reasoning}"
            );
            assert_eq!(parsed.tool_calls.len(), 1, "{family:?} split at {at}");
            assert!(parsed.content.is_empty(), "{family:?} split at {at}");
        }
    }
}

/// Explicit `<think>` left open before parallel calls.
#[test]
fn dsml_v41_explicit_unclosed_think_parallel_calls() {
    let text = concat!(
        "<think>Checking weather and time.\n",
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"get_weather\">\n",
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "<｜DSML｜ invoke name=\"get_time\">\n",
        "<｜DSML｜ parameter name=\"tz\" string=\"true\">Asia/Tokyo</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>",
    );
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        text,
        false,
        true,
        Some("Checking weather and time.\n"),
        "",
        &[
            ("get_weather", "{\"city\":\"Tokyo\"}"),
            ("get_time", "{\"tz\":\"Asia/Tokyo\"}"),
        ],
    );
}

#[test]
fn dsml_v41_block_at_byte_zero_of_implicit_thinking() {
    let text = V41_OMITTED_CLOSE.trim_start_matches("Need to inspect the repository.\n");
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        text,
        true,
        true,
        None,
        "",
        &[("bash", "{\"command\":\"ls -la\"}")],
    );
}

/// A truncated DSML frame never fabricates a call and never reaches reasoning.
#[test]
fn dsml_v41_truncated_frame_after_omitted_close() {
    let text = concat!(
        "Plan.\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n",
        "<｜DSML｜ parameter name=\"command\" string=\"true\">ls",
    );
    let parsed = parse_complete_with_finish(
        ParserFamily::DeepSeekV41,
        text,
        true,
        true,
        true,
        FinishReason::Length,
    );
    assert_parsed(&parsed, Some("Plan.\n"), "", &[]);
}

// ---- Paired `<thinking>` drift and bare invoke (upstream PR 2460) ----

/// Both drifted tags are stripped, so later turns never see nested thinking tags.
#[test]
fn dsml_v41_paired_thinking_drift_then_tool_call() {
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        V41_DRIFTED,
        true,
        true,
        Some("\nNeed to inspect the repository.\n"),
        "",
        &[("bash", "{\"command\":\"ls -la\"}")],
    );
}

#[test]
fn paired_thinking_drift_then_plain_answer() {
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        "<thinking>\nLet me compute 6*7.\n</thinking>\n42",
        true,
        true,
        Some("\nLet me compute 6*7.\n"),
        "42",
        &[],
    );
}

#[test]
fn dsml_v41_unclosed_thinking_drift_then_tool_call() {
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        &V41_DRIFTED.replace("</thinking>\n", ""),
        true,
        true,
        Some("\nNeed to inspect the repository.\n"),
        "",
        &[("bash", "{\"command\":\"ls -la\"}")],
    );
}

/// Both `</think>` and the `<｜DSML｜ calls>` wrapper are missing.
#[test]
fn dsml_v41_bare_invoke_closes_thinking() {
    let text = concat!(
        "Checking disk space.\n",
        "<｜DSML｜ invoke name=\"bash\">\n",
        "<｜DSML｜ parameter name=\"command\" string=\"true\">df -h</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>",
    );
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        text,
        true,
        true,
        Some("Checking disk space.\n"),
        "",
        &[("bash", "{\"command\":\"df -h\"}")],
    );
}

#[test]
fn dsml_v32_bare_invoke_closes_thinking() {
    let text = concat!(
        "Searching.\n",
        "<｜DSML｜invoke name=\"lookup\">\n",
        "<｜DSML｜parameter name=\"q\" string=\"true\">V100</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>",
    );
    assert_both_modes(
        ParserFamily::DeepSeekV32,
        text,
        true,
        true,
        Some("Searching.\n"),
        "",
        &[("lookup", "{\"q\":\"V100\"}")],
    );
}

/// `/v1/responses` streaming yields one reasoning item and one function call.
#[test]
fn responses_stream_paired_thinking_drift_then_tool_call() {
    let mut driver = crate::responses::ResponsesStreamDriver::new(
        "resp_ds_test".to_string(),
        "DeepSeek-V4.1-Flash".to_string(),
        1_700_000_000,
        64,
        OutputStreamParser::new(ParserFamily::DeepSeekV41, true, true, true),
    );
    let mut events = Vec::new();
    let total = V41_DRIFTED.chars().count();
    for (i, ch) in V41_DRIFTED.chars().enumerate() {
        let finish = (i + 1 == total).then_some(FinishReason::Stop);
        events.extend(driver.push_token(ch.encode_utf8(&mut [0u8; 4]), finish, 64, i + 1));
    }
    let completed = events
        .iter()
        .find(|(kind, _)| *kind == "response.completed")
        .expect("response.completed event");
    let body: serde_json::Value = serde_json::from_str(&completed.1).expect("valid json");
    let outputs = body["response"]["output"].as_array().expect("output array");
    assert_eq!(
        outputs.len(),
        2,
        "expected reasoning + function_call: {outputs:?}"
    );
    assert_eq!(outputs[0]["type"], "reasoning");
    assert_eq!(
        outputs[0]["content"][0]["text"],
        "\nNeed to inspect the repository.\n"
    );
    assert_eq!(outputs[1]["type"], "function_call");
    assert_eq!(outputs[1]["name"], "bash");
    assert_eq!(outputs[1]["arguments"], "{\"command\":\"ls -la\"}");
}

// ---- Behavior that must not change ----

/// With tool parsing off, DSML tags quoted in reasoning stay in reasoning.
#[test]
fn unchanged_pure_chat_quoted_dsml_stays_in_reasoning() {
    for (family, tag) in [
        (ParserFamily::DeepSeekV41, "<｜DSML｜ calls>"),
        (ParserFamily::DeepSeekV41, "<｜DSML｜ invoke name=\"f\">"),
        (ParserFamily::DeepSeekV32, "<｜DSML｜function_calls>"),
        (ParserFamily::DeepSeekV32, "<｜DSML｜invoke name=\"f\">"),
    ] {
        let thought = format!("The tag {tag} starts a tool block.");
        let closed = format!("{thought}</think>\nExplained.");
        assert_both_modes(
            family,
            &closed,
            true,
            false,
            Some(&thought),
            "Explained.",
            &[],
        );
        assert_both_modes(family, &thought, true, false, Some(&thought), "", &[]);
    }
}

#[test]
fn unchanged_mid_thought_thinking_tags_do_not_close() {
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        "The XML tag <thinking>foo</thinking> is just an example.</think>\nFinal.",
        true,
        true,
        Some("The XML tag <thinking>foo</thinking> is just an example."),
        "Final.",
        &[],
    );
}

/// A closed `</think>` before the call, and plain replies, parse as before.
#[test]
fn unchanged_closed_think_and_plain_text() {
    assert_both_modes(
        ParserFamily::DeepSeekV41,
        &V41_OMITTED_CLOSE.replace("<｜DSML｜ calls>\n", "</think>\n\n<｜DSML｜ calls>\n"),
        true,
        true,
        Some("Need to inspect the repository.\n"),
        "",
        &[("bash", "{\"command\":\"ls -la\"}")],
    );
    for family in [ParserFamily::DeepSeekV41, ParserFamily::DeepSeekV32] {
        assert_both_modes(
            family,
            "Is 1 < 2? Yes.</think>\n\nYes, 1 < 2.",
            true,
            true,
            Some("Is 1 < 2? Yes."),
            "Yes, 1 < 2.",
            &[],
        );
        // Without implicit thinking, `<thinking>` is ordinary text.
        let literal = "<thinking>x</thinking> is an XML element.";
        assert_both_modes(family, literal, false, true, None, literal, &[]);
        // An incomplete marker at the end of the stream is kept as reasoning.
        let partial = "Unfinished <｜DSML｜";
        assert_both_modes(family, partial, true, true, Some(partial), "", &[]);
    }
}

/// Families that do not speak DSML ignore its markers.
#[test]
fn unchanged_other_families_ignore_dsml() {
    let thought = "Compare <｜DSML｜ calls> with <｜DSML｜function_calls>.";
    let text = format!("{thought}</think>\nDone.");
    for family in [
        ParserFamily::Qwen,
        ParserFamily::Qwen4,
        ParserFamily::Generic,
    ] {
        assert_both_modes(family, &text, true, true, Some(thought), "Done.", &[]);
    }
}
