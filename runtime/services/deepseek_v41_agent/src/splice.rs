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

use std::collections::{BTreeMap, HashMap};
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

/// Default byte budget of the store (`MIRAGE_SPLICE_STORE_MIB`): 32 MiB.
///
/// A recorded turn costs 4 bytes per token plus [`ENTRY_OVERHEAD`]. A
/// conversation can generate at most its context (1,048,576 positions) of
/// tokens, i.e. 4 MiB of token ids plus the per-turn overhead (2,000 turns:
/// 0.5 MiB); the default therefore holds the complete turn set of six such
/// conversations, and the working set of a live conversation never ages out
/// because every request refreshes all of its turns.
pub const DEFAULT_BUDGET_BYTES: usize = 32 << 20;

/// Bytes charged per entry beyond its token ids: the key (32), the map and
/// recency-index entries with their allocation slack, the `Arc` and `Vec`
/// headers. A conservative bound, so the budget bounds the real footprint.
pub const ENTRY_OVERHEAD: usize = 256;

struct Entry {
    tokens: Arc<Vec<u32>>,
    stamp: u64,
}

#[derive(Default)]
struct Lru {
    map: HashMap<Key, Entry>,
    /// Recency index: stamp -> key, oldest first.
    order: BTreeMap<u64, Key>,
    bytes: usize,
    clock: u64,
}

impl Lru {
    fn charge(tokens: &[u32]) -> usize {
        tokens.len() * std::mem::size_of::<u32>() + ENTRY_OVERHEAD
    }

    fn touch(&mut self, key: &Key) -> Option<Arc<Vec<u32>>> {
        let entry = self.map.get_mut(key)?;
        self.order.remove(&entry.stamp);
        self.clock += 1;
        entry.stamp = self.clock;
        self.order.insert(self.clock, *key);
        Some(entry.tokens.clone())
    }

    fn insert(&mut self, key: Key, tokens: Arc<Vec<u32>>, budget: usize) {
        if let Some(old) = self.map.remove(&key) {
            self.order.remove(&old.stamp);
            self.bytes -= Self::charge(&old.tokens);
        }
        self.clock += 1;
        self.bytes += Self::charge(&tokens);
        self.order.insert(self.clock, key);
        self.map.insert(key, Entry { tokens, stamp: self.clock });
        // Evict least recently used turns; the newest entry always stays.
        while self.bytes > budget && self.map.len() > 1 {
            let (_, oldest) = self.order.pop_first().expect("recency index");
            let entry = self.map.remove(&oldest).expect("indexed entry");
            self.bytes -= Self::charge(&entry.tokens);
        }
    }
}

/// The generated turns, least recently used first out, bounded by bytes.
///
/// Every lookup hit refreshes the turn. A conversation's request looks up all
/// of its assistant turns, so they stay together at the recent end and a long
/// conversation keeps matching its own history however many turns it has; a
/// turn ages out only when the conversation stops sending it. (A count-bounded
/// FIFO of 512 turns, the previous design, re-tokenized the oldest turns of a
/// longer conversation from text: their tokens changed and the prompt diverged
/// from the backend's history deep inside it.)
pub struct SpliceStore {
    mode: SpliceMode,
    budget: usize,
    inner: Mutex<Lru>,
}

impl SpliceStore {
    pub fn new(mode: SpliceMode, budget_bytes: usize) -> Self {
        Self {
            mode,
            budget: budget_bytes.max(1),
            inner: Mutex::new(Lru::default()),
        }
    }

    pub fn mode(&self) -> SpliceMode {
        self.mode
    }

    /// The byte budget.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Bytes charged by the recorded turns (at most the budget, unless one
    /// turn alone exceeds it).
    pub fn bytes(&self) -> usize {
        self.inner.lock().expect("splice store").bytes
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
    pub fn record(&self, body: &str, canonical: &str, mut tokens: Vec<u32>, decoded: Option<&str>) -> bool {
        if self.mode == SpliceMode::Exact && decoded != Some(body) {
            return false;
        }
        let Some(key) = self.key_of(body, canonical) else {
            return false;
        };
        // The charge counts token ids, so the allocation must not hold more.
        tokens.shrink_to_fit();
        self.inner
            .lock()
            .expect("splice store")
            .insert(key, Arc::new(tokens), self.budget);
        true
    }

    /// The recorded tokens of a body; a hit makes the turn the most recently
    /// used.
    pub fn lookup(&self, body: &str, canonical: &str) -> Option<Arc<Vec<u32>>> {
        let key = self.key_of(body, canonical)?;
        self.inner.lock().expect("splice store").touch(&key)
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("splice store").map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Default byte budget of the prompt-text token cache
/// (`MIRAGE_TOKEN_CACHE_MIB`): 64 MiB, about 15 conversations of a full
/// 1,048,576-token context (4 MiB of token ids plus the per-chunk overhead).
pub const DEFAULT_TOKEN_CACHE_BYTES: usize = 64 << 20;

/// The tokens of prompt text chunks, least recently used first out, bounded
/// by bytes.
///
/// The service tokenizes a prompt chunk by chunk: the text between spliced
/// assistant turns and prefix boundaries, each chunk on its own. An agent
/// conversation resends every earlier chunk unchanged, so a chunk's tokens are
/// looked up by the SHA-256 of its text (the splice store's key) instead of
/// being tokenized again; a hit returns exactly the ids `encode` returned for
/// that text. Every request refreshes all of its chunks, so a live
/// conversation's chunks stay together at the recent end.
pub struct TokenCache {
    budget: usize,
    inner: Mutex<Lru>,
}

impl TokenCache {
    /// A cache of `budget_bytes`; 0 disables it.
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget: budget_bytes,
            inner: Mutex::new(Lru::default()),
        }
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    /// The byte budget (0: disabled).
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Bytes charged by the cached chunks.
    pub fn bytes(&self) -> usize {
        self.inner.lock().expect("token cache").bytes
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("token cache").map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The cached tokens of `text`; a hit makes the chunk the most recently
    /// used.
    pub fn lookup(&self, text: &str) -> Option<Arc<Vec<u32>>> {
        if !self.enabled() {
            return None;
        }
        let key = SpliceStore::key(text);
        self.inner.lock().expect("token cache").touch(&key)
    }

    /// Cache the tokens `encode` returned for `text`.
    pub fn insert(&self, text: &str, mut tokens: Vec<u32>) {
        if !self.enabled() {
            return;
        }
        let key = SpliceStore::key(text);
        tokens.shrink_to_fit();
        self.inner
            .lock()
            .expect("token cache")
            .insert(key, Arc::new(tokens), self.budget);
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

    /// The charge of one recorded turn of `tokens` tokens.
    fn turn_bytes(tokens: usize) -> usize {
        4 * tokens + ENTRY_OVERHEAD
    }

    #[test]
    fn store_is_bounded_and_mode_gated() {
        let store = SpliceStore::new(SpliceMode::Structural, 2 * turn_bytes(1));
        assert!(store.record("a", "A", vec![1], None));
        assert!(store.record("b", "B", vec![2], None));
        assert!(store.record("c", "C", vec![3], None));
        assert_eq!(store.len(), 2);
        assert_eq!(store.bytes(), 2 * turn_bytes(1));
        assert!(store.lookup("a", "A").is_none());
        assert_eq!(store.lookup("c", "C").as_deref(), Some(&vec![3]));
        // Structural mode matches the canonical form, whatever the rendering.
        assert_eq!(store.lookup("other rendering", "C").as_deref(), Some(&vec![3]));

        let exact = SpliceStore::new(SpliceMode::Exact, DEFAULT_BUDGET_BYTES);
        assert!(!exact.record("body", "canonical", vec![1], Some("b0dy")));
        assert!(exact.record("body", "canonical", vec![1], Some("body")));
        // Exact mode matches the rendering only.
        assert!(exact.lookup("other body", "canonical").is_none());
        assert_eq!(exact.lookup("body", "different").as_deref(), Some(&vec![1]));
        let off = SpliceStore::new(SpliceMode::Off, DEFAULT_BUDGET_BYTES);
        assert!(!off.record("body", "body", vec![1], Some("body")));
        assert!(off.lookup("body", "body").is_none());
    }

    #[test]
    fn token_cache_is_bounded_refreshed_and_off_at_zero() {
        let cache = TokenCache::new(2 * turn_bytes(2));
        cache.insert("alpha", vec![1, 2]);
        cache.insert("beta", vec![3, 4]);
        assert_eq!(cache.lookup("alpha").as_deref(), Some(&vec![1, 2]));
        // "beta" is now the least recently used chunk.
        cache.insert("gamma", vec![5, 6]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes(), 2 * turn_bytes(2));
        assert!(cache.lookup("beta").is_none());
        assert_eq!(cache.lookup("gamma").as_deref(), Some(&vec![5, 6]));
        assert!(cache.lookup("alph").is_none());

        let off = TokenCache::new(0);
        off.insert("alpha", vec![1]);
        assert!(!off.enabled());
        assert!(off.is_empty());
        assert!(off.lookup("alpha").is_none());
    }

    #[test]
    fn lookups_refresh_turns_and_the_budget_counts_bytes() {
        // Room for three 10-token turns.
        let store = SpliceStore::new(SpliceMode::Structural, 3 * turn_bytes(10));
        for (i, name) in ["a", "b", "c"].iter().enumerate() {
            assert!(store.record(name, name, vec![i as u32; 10], None));
        }
        // "a" is the oldest record but was just used: "b" ages out instead.
        assert!(store.lookup("a", "a").is_some());
        assert!(store.record("d", "d", vec![4; 10], None));
        assert!(store.lookup("a", "a").is_some(), "a refreshed turn stays");
        assert!(store.lookup("b", "b").is_none(), "the least recently used turn goes");
        assert!(store.lookup("c", "c").is_some() && store.lookup("d", "d").is_some());
        // One long turn displaces as many short ones as its bytes need; the
        // count of turns is not the bound. Recency is now a, c, d: a and c go.
        assert!(store.record("long", "long", vec![5; 20], None));
        assert_eq!(store.len(), 2, "20 tokens need the room of two 10-token turns");
        assert!(store.lookup("d", "d").is_some() && store.lookup("long", "long").is_some());
        assert!(store.lookup("a", "a").is_none() && store.lookup("c", "c").is_none());
        assert!(store.bytes() <= store.budget());
        // A turn larger than the whole budget is still kept (alone).
        assert!(store.record("huge", "huge", vec![6; 1000], None));
        assert_eq!(store.len(), 1);
        assert_eq!(store.lookup("huge", "huge").map(|t| t.len()), Some(1000));
        // Re-recording a key replaces its tokens and its charge.
        assert!(store.record("huge", "huge", vec![7; 10], None));
        assert_eq!(store.bytes(), turn_bytes(10));
        assert_eq!(store.lookup("huge", "huge").as_deref(), Some(&vec![7; 10]));
    }

    /// One request of a conversation at `turn`: every earlier assistant turn
    /// must splice, then the request's own turn and `side` turns of other
    /// traffic (harness, titles, other sessions) are recorded.
    fn conversation_turn(store: &SpliceStore, turn: usize, side: &mut usize) {
        let body = |turn: usize| format!("main turn {turn}");
        for earlier in 0..turn {
            assert!(
                store.lookup(&body(earlier), &body(earlier)).is_some(),
                "turn {earlier} re-tokenized at request {turn}"
            );
        }
        assert!(store.record(&body(turn), &body(turn), vec![turn as u32; 300], None));
        for _ in 0..3 {
            let name = format!("side {side}");
            assert!(store.record(&name, &name, vec![1; 300], None));
            *side += 1;
        }
    }

    #[test]
    fn a_600_turn_conversation_keeps_matching_under_other_traffic() {
        // The old store held 512 turns in arrival order: with three side turns
        // per request, turn 0 of the conversation was re-tokenized from text
        // by request 128. The byte-bounded LRU keeps every turn the
        // conversation still sends.
        let store = SpliceStore::new(SpliceMode::Structural, DEFAULT_BUDGET_BYTES);
        let mut side = 0usize;
        for turn in 0..600 {
            conversation_turn(&store, turn, &mut side);
        }
        assert_eq!(store.len(), 600 + side, "2,400 turns of 300 tokens fit the default budget");
        // Under pressure (room for 700 turns) the side traffic ages out and
        // the conversation still matches all of its 600 turns.
        let tight = SpliceStore::new(SpliceMode::Structural, 700 * turn_bytes(300));
        let mut side = 0usize;
        for turn in 0..600 {
            conversation_turn(&tight, turn, &mut side);
        }
        assert!(tight.bytes() <= tight.budget());
        assert!(tight.lookup("side 0", "side 0").is_none(), "old side turns aged out");
    }

    #[test]
    fn the_default_budget_holds_a_full_context_of_generated_turns() {
        // A 1,048,576-position conversation generated entirely by the model,
        // in 2,048 turns of 512 tokens, uses under a fifth of the default.
        let store = SpliceStore::new(SpliceMode::Structural, DEFAULT_BUDGET_BYTES);
        for turn in 0..2048u32 {
            assert!(store.record(&turn.to_string(), &turn.to_string(), vec![turn; 512], None));
        }
        assert_eq!(store.len(), 2048);
        assert!(store.bytes() * 5 < DEFAULT_BUDGET_BYTES, "{} bytes", store.bytes());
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
        let store = SpliceStore::new(SpliceMode::Structural, DEFAULT_BUDGET_BYTES);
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
