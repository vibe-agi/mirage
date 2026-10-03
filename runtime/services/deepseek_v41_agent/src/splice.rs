//! Token-exact reuse of assistant turns the model generated itself.
//!
//! Agent CLIs send every assistant turn back in the next request. Rendering
//! and re-tokenizing that turn can differ from the tokens the model actually
//! produced (non-canonical BPE merges, newlines the output parser trims around
//! `</think>`, JSON spacing in tool arguments). Any difference makes the new
//! prompt diverge from the backend's committed history inside the last turn,
//! which forces a rollback; on a backend without in-place truncation that is
//! a full recompute of the conversation.
//!
//! The service records, for every turn it generated and that ended with EOS,
//! the official rendering of the parsed turn (the text the renderer will
//! produce when the client sends it back) and the generated token ids. When a
//! later prompt contains an assistant body with the same rendering, the
//! recorded tokens are spliced in place of tokenizing the text.
//!
//! Modes: `structural` (default) splices whenever the parsed turn matches its
//! canonical form: tool-call arguments with object keys sorted, JSON spacing
//! normalized and arguments equal to the tool schema's `default` dropped
//! ([`crate::prompt::canonical_arguments`]); clients echo calls in forms the
//! model never wrote (Claude Code 2.1.283 adds `"replace_all": false` to every
//! Edit call). `exact` splices only when the rendering is the same and the
//! recorded tokens also decode to exactly the rendered text (tokenization
//! differences only); `off` never splices. Splicing never changes messages,
//! tool calls or reasoning content; in `structural` mode the model sees its
//! own tokens (its whitespace, its argument order, no echoed defaults)
//! instead of the renderer's text.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use deepseek_recipe::stream::{ChunkGenerator, FinishReason, OutputChunk};
use sha2::{Digest, Sha256};

use crate::model_card::ModelCard;
use crate::prompt::ToolDefaults;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpliceMode {
    Off,
    Exact,
    #[default]
    Structural,
}

impl SpliceMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" | "0" | "false" => Some(Self::Off),
            "exact" => Some(Self::Exact),
            "structural" | "on" | "1" | "true" => Some(Self::Structural),
            _ => None,
        }
    }
}

type Key = [u8; 32];

pub struct SpliceStore {
    mode: SpliceMode,
    capacity: usize,
    inner: Mutex<(HashMap<Key, Arc<Vec<u32>>>, VecDeque<Key>)>,
}

impl SpliceStore {
    pub fn new(mode: SpliceMode, capacity: usize) -> Self {
        Self {
            mode,
            capacity: capacity.max(1),
            inner: Mutex::new((HashMap::new(), VecDeque::new())),
        }
    }

    pub fn mode(&self) -> SpliceMode {
        self.mode
    }

    fn key(body: &str) -> Key {
        Sha256::digest(body.as_bytes()).into()
    }

    /// The key of a body: its exact rendering in `exact` mode, its canonical
    /// rendering in `structural` mode.
    fn key_of(&self, body: &str, canonical: &str) -> Option<Key> {
        match self.mode {
            SpliceMode::Off => None,
            SpliceMode::Exact => Some(Self::key(body)),
            SpliceMode::Structural => Some(Self::key(canonical)),
        }
    }

    /// Record a generated turn: its rendering `body`, its canonical rendering
    /// and its tokens. `decoded` is the text of `tokens`; required to equal
    /// `body` in `exact` mode.
    pub fn record(&self, body: &str, canonical: &str, tokens: Vec<u32>, decoded: Option<&str>) -> bool {
        if self.mode == SpliceMode::Exact && decoded != Some(body) {
            return false;
        }
        let Some(key) = self.key_of(body, canonical) else {
            return false;
        };
        let mut inner = self.inner.lock().expect("splice store");
        let (map, order) = &mut *inner;
        if map.insert(key, Arc::new(tokens)).is_none() {
            order.push_back(key);
        }
        while order.len() > self.capacity {
            if let Some(old) = order.pop_front() {
                map.remove(&old);
            }
        }
        true
    }

    pub fn lookup(&self, body: &str, canonical: &str) -> Option<Arc<Vec<u32>>> {
        let key = self.key_of(body, canonical)?;
        let inner = self.inner.lock().expect("splice store");
        inner.0.get(&key).cloned()
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("splice store").0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Parsed content of one generated assistant turn.
#[derive(Clone, Debug, Default)]
pub struct TurnCapture {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<(String, String)>,
    pub finish: Option<FinishReason>,
}

impl TurnCapture {
    /// The body the renderer produces when this turn is sent back.
    fn calls(&self) -> Vec<deepseek_recipe_core::messages::ToolCall> {
        self.tool_calls
            .iter()
            .enumerate()
            .map(|(index, (name, arguments))| deepseek_recipe_core::messages::ToolCall {
                id: format!("{index}"),
                name: name.clone(),
                arguments: if arguments.is_empty() {
                    "{}".into()
                } else {
                    arguments.clone()
                },
            })
            .collect()
    }

    pub fn rendered_body(&self, card: &ModelCard, thinking: bool) -> String {
        card.assistant_body(
            &self.content,
            thinking.then_some(self.reasoning.as_str()),
            &self.calls(),
            thinking,
        )
    }

    /// [`Self::rendered_body`] with canonical tool-call arguments.
    pub fn canonical_body(&self, card: &ModelCard, thinking: bool, defaults: &ToolDefaults) -> String {
        card.canonical_assistant_body(
            &self.content,
            thinking.then_some(self.reasoning.as_str()),
            &self.calls(),
            thinking,
            defaults,
        )
    }

    pub fn splice_eligible(&self) -> bool {
        matches!(
            self.finish,
            Some(FinishReason::Stop | FinishReason::ToolCalls)
        )
    }
}

/// Forwards to the protocol generator and records the parsed turn.
pub struct RecordingGenerator<G> {
    inner: G,
    capture: Arc<Mutex<TurnCapture>>,
}

impl<G> RecordingGenerator<G> {
    pub fn new(inner: G, capture: Arc<Mutex<TurnCapture>>) -> Self {
        Self { inner, capture }
    }
}

impl<G: ChunkGenerator> ChunkGenerator for RecordingGenerator<G> {
    type Chunk = G::Chunk;

    async fn generate(&mut self, chunk: OutputChunk) -> Vec<Self::Chunk> {
        {
            let mut capture = self.capture.lock().expect("turn capture");
            match &chunk {
                OutputChunk::Reasoning { content } => capture.reasoning.push_str(content),
                OutputChunk::Raw { content } => capture.content.push_str(content),
                OutputChunk::ToolCall {
                    tool_name,
                    arguments,
                } => capture
                    .tool_calls
                    .push((tool_name.clone(), arguments.clone())),
                OutputChunk::ToolArgumentsDelta { content } => {
                    if let Some(last) = capture.tool_calls.last_mut() {
                        last.1.push_str(content);
                    }
                }
                OutputChunk::Finish { reason, .. } => capture.finish = Some(*reason),
                OutputChunk::Start { .. } | OutputChunk::ToolCallBegin => {}
            }
        }
        self.inner.generate(chunk).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv4;
    use crate::model_card::{DEEPSEEK_V4_FLASH_0731, DEEPSEEK_V41_FLASH};
    use crate::prompt::{self, canonical_arguments};

    const V4: &ModelCard = &DEEPSEEK_V4_FLASH_0731;

    #[test]
    fn store_is_bounded_and_mode_gated() {
        let store = SpliceStore::new(SpliceMode::Structural, 2);
        assert!(store.record("a", "A", vec![1], None));
        assert!(store.record("b", "B", vec![2], None));
        assert!(store.record("c", "C", vec![3], None));
        assert_eq!(store.len(), 2);
        assert!(store.lookup("a", "A").is_none());
        assert_eq!(store.lookup("c", "C").as_deref(), Some(&vec![3]));
        // Structural mode matches the canonical form, whatever the rendering.
        assert_eq!(store.lookup("other rendering", "C").as_deref(), Some(&vec![3]));

        let exact = SpliceStore::new(SpliceMode::Exact, 4);
        assert!(!exact.record("body", "canonical", vec![1], Some("b0dy")));
        assert!(exact.record("body", "canonical", vec![1], Some("body")));
        // Exact mode matches the rendering only.
        assert!(exact.lookup("other body", "canonical").is_none());
        assert_eq!(exact.lookup("body", "different").as_deref(), Some(&vec![1]));
        let off = SpliceStore::new(SpliceMode::Off, 4);
        assert!(!off.record("body", "body", vec![1], Some("body")));
        assert!(off.lookup("body", "body").is_none());
    }

    #[test]
    fn echoed_defaults_and_key_order_keep_the_canonical_body() {
        // Claude Code 2.1.283 echoes Edit calls with "replace_all": false first.
        let schemas = vec![serde_json::json!({
            "name": "Edit", "description": "",
            "parameters": {"type": "object", "properties": {
                "file_path": {"type": "string"}, "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean", "default": false}}}})];
        let defaults = prompt::tool_defaults(&schemas);
        let generated = TurnCapture {
            reasoning: "fix".into(),
            content: String::new(),
            tool_calls: vec![(
                "Edit".into(),
                r#"{"file_path": "a.py", "old_string": "n - 1", "new_string": "n"}"#.into(),
            )],
            finish: Some(FinishReason::ToolCalls),
        };
        let echoed = deepseek_recipe_core::messages::ToolCall {
            id: "toolu_1".into(),
            name: "Edit".into(),
            arguments: r#"{"replace_all":false,"file_path":"a.py","old_string":"n - 1","new_string":"n"}"#.into(),
        };
        let echoed_body = dsv4::assistant_body("", Some("fix"), std::slice::from_ref(&echoed), true);
        assert_ne!(echoed_body, generated.rendered_body(V4, true), "the renderings differ");
        assert_eq!(
            dsv4::canonical_assistant_body("", Some("fix"), &[echoed.clone()], true, &defaults),
            generated.canonical_body(V4, true, &defaults)
        );
        // A non-default value is part of the call.
        let replace_all = deepseek_recipe_core::messages::ToolCall {
            arguments: r#"{"replace_all":true,"file_path":"a.py","old_string":"n - 1","new_string":"n"}"#.into(),
            ..echoed.clone()
        };
        assert_ne!(
            dsv4::canonical_assistant_body("", Some("fix"), &[replace_all], true, &defaults),
            generated.canonical_body(V4, true, &defaults)
        );
        // Without the schema default the echoed argument is part of the call too.
        assert_ne!(
            dsv4::canonical_assistant_body("", Some("fix"), &[echoed], true, &prompt::ToolDefaults::new()),
            generated.canonical_body(V4, true, &prompt::ToolDefaults::new())
        );
        // Nested keys are sorted; non-object arguments are kept verbatim.
        assert_eq!(
            canonical_arguments("f", r#"{"b": {"y": 1, "x": [ {"d":2,"c":1} ]}, "a": null}"#, &defaults),
            r#"{"a":null,"b":{"x":[{"c":1,"d":2}],"y":1}}"#
        );
        assert_eq!(canonical_arguments("f", "not json", &defaults), "not json");
        let store = SpliceStore::new(SpliceMode::Structural, 4);
        assert!(store.record(
            &generated.rendered_body(V4, true),
            &generated.canonical_body(V4, true, &defaults),
            vec![7, 8, 9],
            None
        ));
        let segments = vec![deepseek_recipe_core::messages::ToolCall {
            id: "x".into(),
            name: "Edit".into(),
            arguments: r#"{"new_string":"n","replace_all":false,"old_string":"n - 1","file_path":"a.py"}"#.into(),
        }];
        let canonical = dsv4::canonical_assistant_body("", Some("fix"), &segments, true, &defaults);
        let body = dsv4::assistant_body("", Some("fix"), &segments, true);
        assert_eq!(store.lookup(&body, &canonical).as_deref(), Some(&vec![7, 8, 9]));
    }

    #[test]
    fn captured_turn_renders_like_the_returned_message() {
        let capture = TurnCapture {
            reasoning: "why".into(),
            content: "ok".into(),
            tool_calls: vec![("f".into(), r#"{"a": 1}"#.into())],
            finish: Some(FinishReason::ToolCalls),
        };
        assert!(capture.splice_eligible());
        let body = capture.rendered_body(V4, true);
        assert!(body.starts_with("why</think>ok\n\n<｜DSML｜tool_calls>"));
        assert!(body.ends_with("</｜DSML｜tool_calls><｜end▁of▁sentence｜>"));
        assert_eq!(capture.rendered_body(V4, false), body.replacen("why</think>", "", 1));
        let v41 = capture.rendered_body(&DEEPSEEK_V41_FLASH, true);
        assert!(v41.starts_with("why</think>ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">"));
        assert!(v41.ends_with("</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"));
    }
}
