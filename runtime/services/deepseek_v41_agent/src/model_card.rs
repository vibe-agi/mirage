//! Model cards: what the service knows about one served checkpoint.
//!
//! The HTTP frontend ([`crate::v4_service`]), the splice store, the mock
//! backend and the tokenizer check are model-independent; a card supplies the
//! identity (backend model id, served names, tokenizer SHA-256, vocabulary,
//! BOS/EOS), the prompt encoder with its DSML tag spelling and reasoning-effort
//! scale, the context window and the sampling defaults. `MIRAGE_FRONTEND`
//! selects the card:
//!
//! | frontend | checkpoint | encoder |
//! |---|---|---|
//! | `deepseek-v4.1` (default) | DeepSeek-V4.1-Flash | [`crate::dsv41`], port of `encoding/encoding.py` |
//! | `deepseek-v4-0731` | DeepSeek-V4-Flash-0731 | [`crate::dsv4`], port of `encoding/encoding_dsv4.py` |

use deepseek_recipe_core::conversation::Conversation;
use deepseek_recipe_core::messages::ToolCall;
use serde_json::Value;

use crate::prompt::{ImagePolicy, Segment, ToolDefaults};
use crate::engine::{BackendInfo, TargetProvenance};
use crate::{dsv4, dsv41};

/// The prompt encoder of a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoder {
    /// DeepSeek-V4 (`<｜DSML｜tool_calls>`, effort low/high/max as prompt text).
    Dsv4,
    /// DeepSeek-V4.1 (`<｜DSML｜ calls>`, numeric effort 1..=100, `<｜System｜>`).
    Dsv41,
}

/// A reasoning effort on the card's own scale: DeepSeek-V4 levels 0 (low, no
/// prefix), 1 (high), 2 (max); DeepSeek-V4.1 budgets 1..=100. Ordered, so a
/// cap is `min`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Effort(pub u8);

/// DSML tag names (`<{DSML}{calls}>`, `<{DSML}{invoke} name=...>`,
/// `<{DSML}{parameter} name=... string=...>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsmlTags {
    pub calls: &'static str,
    pub invoke: &'static str,
    pub parameter: &'static str,
}

#[derive(Debug)]
pub struct ModelCard {
    /// `MIRAGE_FRONTEND` value (also reported by `/healthz`).
    pub frontend: &'static str,
    /// Model id the backend must report in `backend_ready`.
    pub backend_model: &'static str,
    /// Model name clients use; responses echo the requested name.
    pub served_model: &'static str,
    pub aliases: &'static [&'static str],
    pub display_name: &'static str,
    /// Release date for `/v1/models` (Unix seconds, RFC 3339).
    pub created: (u64, &'static str),
    /// SHA-256 of the pinned checkpoint `tokenizer.json`.
    pub tokenizer_sha256: &'static str,
    pub vocab_size: u32,
    pub bos: &'static str,
    pub bos_id: u32,
    pub eos: &'static str,
    pub eos_id: u32,
    pub encoder: Encoder,
    pub dsml: DsmlTags,
    /// The model's trained context window (the served window is the backend's).
    pub context_window: usize,
    /// Sampling defaults for requests that omit them (model card settings).
    pub default_temperature: f32,
    pub default_top_p: f32,
    /// Effort when a thinking request names none.
    pub default_effort: Effort,
    /// Native NVFP4 cards require the verified target provenance in readiness.
    pub requires_nvfp4: bool,
}

pub static DEEPSEEK_V41_FLASH: ModelCard = ModelCard {
    frontend: "deepseek-v4.1",
    backend_model: "deepseek-ai/DeepSeek-V4.1-Flash",
    served_model: "deepseek-v4.1-flash",
    aliases: &["deepseek-ai/DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash", "deepseek-v41-flash"],
    display_name: "DeepSeek-V4.1-Flash (Mirage)",
    // The pinned revision dba1be0a (fetched 2026-09-19).
    created: (1_789_776_000, "2026-09-19T00:00:00Z"),
    tokenizer_sha256: "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    vocab_size: 129_280,
    bos: dsv41::BOS,
    bos_id: 0,
    eos: dsv41::EOS,
    eos_id: 1,
    encoder: Encoder::Dsv41,
    dsml: DsmlTags {
        calls: dsv41::CALLS_TAG,
        invoke: dsv41::INVOKE_TAG,
        parameter: dsv41::PARAMETER_TAG,
    },
    context_window: 1_048_576,
    // README "Recommended sampling parameters" (temperature 1.0, top_p 0.95).
    default_temperature: 1.0,
    default_top_p: 0.95,
    // encoding.py DEFAULT_REASONING_EFFORT = "high" (75).
    default_effort: Effort(75),
    requires_nvfp4: false,
};

pub static DEEPSEEK_V4_FLASH_0731: ModelCard = ModelCard {
    frontend: "deepseek-v4-0731",
    backend_model: "deepseek-ai/DeepSeek-V4-Flash-0731",
    served_model: "deepseek-v4-flash",
    aliases: &["deepseek-ai/DeepSeek-V4-Flash-0731", "deepseek-v4-flash-0731", "DeepSeek-V4-Flash-0731"],
    display_name: "DeepSeek-V4-Flash-0731 (Mirage)",
    created: (1_753_920_000, "2025-07-31T00:00:00Z"),
    tokenizer_sha256: "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    vocab_size: 129_280,
    bos: dsv4::BOS,
    bos_id: 0,
    eos: dsv4::EOS,
    eos_id: 1,
    encoder: Encoder::Dsv4,
    dsml: DsmlTags {
        calls: "tool_calls",
        invoke: "invoke",
        parameter: "parameter",
    },
    context_window: 1_048_576,
    default_temperature: 1.0,
    default_top_p: 0.95,
    // encoding_dsv4.py default: low (no prefix).
    default_effort: Effort(0),
    requires_nvfp4: false,
};

pub static DEEPSEEK_V41_NVFP4: ModelCard = ModelCard {
    frontend: "deepseek-v4.1-nvfp4",
    backend_model: "nvidia/DeepSeek-V4.1-Flash-NVFP4",
    served_model: "deepseek-v4.1-flash",
    aliases: &["deepseek-ai/DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash", "deepseek-v41-flash"],
    display_name: "DeepSeek-V4.1-Flash NVFP4 (Mirage)",
    created: (1_791_004_800, "2026-10-08T00:00:00Z"),
    tokenizer_sha256: "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    vocab_size: 129_280,
    bos: dsv41::BOS, bos_id: 0, eos: dsv41::EOS, eos_id: 1,
    encoder: Encoder::Dsv41,
    dsml: DsmlTags { calls: dsv41::CALLS_TAG, invoke: dsv41::INVOKE_TAG, parameter: dsv41::PARAMETER_TAG },
    context_window: 1_048_576, default_temperature: 1.0, default_top_p: 0.95,
    default_effort: Effort(75), requires_nvfp4: true,
};

pub const CARDS: [&ModelCard; 3] = [&DEEPSEEK_V41_FLASH, &DEEPSEEK_V41_NVFP4, &DEEPSEEK_V4_FLASH_0731];

/// The card for a `MIRAGE_FRONTEND` value.
pub fn by_frontend(name: &str) -> Option<&'static ModelCard> {
    CARDS.into_iter().find(|card| card.frontend == name)
}

/// Special tokens after which a tokenizer flush changes no token (added
/// tokens split first): the positions where generated tokens can be spliced.
pub const SPLICE_ANCHORS: [&str; 4] = [dsv41::THINK_START, dsv41::THINK_END, dsv41::ASSISTANT, dsv41::EOS];

fn dsv4_level(effort: Effort) -> dsv4::Effort {
    match effort.0 {
        0 => dsv4::Effort::Low,
        1 => dsv4::Effort::High,
        _ => dsv4::Effort::Max,
    }
}

fn dsv41_budget(effort: Effort) -> dsv41::Effort {
    dsv41::Effort::new(u32::from(effort.0)).unwrap_or(dsv41::Effort::DEFAULT)
}

impl ModelCard {
    /// Admit only the registered encoder/tokenizer/backend for this profile.
    pub fn validate_target(&self, target: &TargetProvenance) -> Result<(), String> {
        if !target.is_selected() {
            return if self.requires_nvfp4 { Ok(()) } else { Err("legacy target requires NVFP4 card".into()) };
        }
        target.validate_target()?;
        let registered = match target.architecture_profile() {
            Some("deepseek-v41-flash-nvfp4-sm121a-v1") => &DEEPSEEK_V41_NVFP4,
            Some("deepseek-v41-flash-1017-mxfp4-sm121a-v1") => &DEEPSEEK_V41_FLASH,
            _ => return Err("target profile has no compatible model card".into()),
        };
        if self.backend_model != registered.backend_model || self.requires_nvfp4 != registered.requires_nvfp4 ||
            self.encoder != registered.encoder || self.tokenizer_sha256 != registered.tokenizer_sha256 ||
            self.vocab_size != registered.vocab_size {
            return Err("target profile differs from model card".into());
        }
        Ok(())
    }

    pub fn validate_backend(&self, info: &BackendInfo, expected: Option<&TargetProvenance>) -> Result<(), String> {
        if let Some(target) = expected { self.validate_target(target)?; }
        let backend_model = expected.filter(|p| p.is_selected())
            .map_or(self.backend_model, |p| p.model_id());
        if info.model != backend_model || info.vocab_size != self.vocab_size {
            return Err(format!("backend identity differs for {}", self.frontend));
        }
        if self.requires_nvfp4 || expected.is_some() {
            let actual = info.provenance.as_ref().ok_or("backend provenance is missing")?;
            let expected = expected.ok_or("expected provenance is missing")?;
            if actual != expected { return Err("backend provenance differs".into()); }
        }
        Ok(())
    }
    /// An effort from configuration or a client (`MIRAGE_DEFAULT_REASONING_EFFORT`,
    /// `MIRAGE_REASONING_EFFORT_CAP`, Anthropic `output_config.effort`, OpenAI
    /// `reasoning_effort` / `reasoning.effort`). DeepSeek-V4:
    /// `none|minimal|low|medium` = low, `high|xhigh` = high, `max|ultra` = max.
    /// DeepSeek-V4.1: the official `low|high|max` (50/75/100) or an integer
    /// 1..=100, and the client spellings as `deepseek-recipe` maps them
    /// (`minimal` 50, `medium`/`xhigh` 75, `ultra` 100).
    pub fn parse_effort(&self, value: &str) -> Option<Effort> {
        match self.encoder {
            Encoder::Dsv4 => dsv4::Effort::parse(value).map(|effort| {
                Effort(match effort {
                    dsv4::Effort::Low => 0,
                    dsv4::Effort::High => 1,
                    dsv4::Effort::Max => 2,
                })
            }),
            Encoder::Dsv41 => dsv41::Effort::parse_client(value).map(|effort| Effort(effort.budget())),
        }
    }

    /// Human-readable effort for logs.
    pub fn effort_label(&self, effort: Effort) -> String {
        match self.encoder {
            Encoder::Dsv4 => format!("{:?}", dsv4_level(effort)).to_ascii_lowercase(),
            Encoder::Dsv41 => dsv41_budget(effort).budget().to_string(),
        }
    }

    /// The generation prompt for the next assistant turn, as segments.
    pub fn render_prompt_segments(
        &self,
        conversation: &Conversation,
        drop_thinking: bool,
        effort: Effort,
        images: ImagePolicy,
    ) -> Result<Vec<Segment>, String> {
        match self.encoder {
            Encoder::Dsv4 => dsv4::render_prompt_segments(
                conversation,
                &dsv4::RenderOptions {
                    drop_thinking,
                    effort: dsv4_level(effort),
                    images,
                },
            )
            .map_err(|error| error.to_string()),
            Encoder::Dsv41 => dsv41::render_prompt_segments(
                conversation,
                &dsv41::RenderOptions {
                    drop_thinking,
                    effort: dsv41_budget(effort),
                    images,
                },
            )
            .map_err(|error| error.to_string()),
        }
    }

    /// The official message list the encoder renders (debug dumps; V4.1 only,
    /// whose port works on that list).
    pub fn official_messages(&self, conversation: &Conversation, images: ImagePolicy) -> Option<Vec<Value>> {
        match self.encoder {
            Encoder::Dsv4 => None,
            Encoder::Dsv41 => dsv41::messages_from_conversation(conversation, images).ok(),
        }
    }

    /// The span the model generates for an assistant turn: reasoning and
    /// `</think>` (when rendered), content, the DSML tool-call block and EOS.
    pub fn assistant_body(
        &self,
        content: &str,
        reasoning: Option<&str>,
        tool_calls: &[ToolCall],
        include_thinking: bool,
    ) -> String {
        match self.encoder {
            Encoder::Dsv4 => dsv4::assistant_body(content, reasoning, tool_calls, include_thinking),
            Encoder::Dsv41 => dsv41::assistant_body(content, reasoning, tool_calls, include_thinking),
        }
    }

    /// [`Self::assistant_body`] with canonical tool-call arguments.
    pub fn canonical_assistant_body(
        &self,
        content: &str,
        reasoning: Option<&str>,
        tool_calls: &[ToolCall],
        include_thinking: bool,
        defaults: &ToolDefaults,
    ) -> String {
        match self.encoder {
            Encoder::Dsv4 => {
                dsv4::canonical_assistant_body(content, reasoning, tool_calls, include_thinking, defaults)
            }
            Encoder::Dsv41 => {
                dsv41::canonical_assistant_body(content, reasoning, tool_calls, include_thinking, defaults)
            }
        }
    }

    /// The DSML tool-call block as the model writes it (mock replies).
    pub fn render_tool_calls(&self, tool_calls: &[ToolCall]) -> String {
        match self.encoder {
            Encoder::Dsv4 => dsv4::render_tool_calls(tool_calls),
            Encoder::Dsv41 => dsv41::render_tool_calls(tool_calls),
        }
    }
}

/// Load the checkpoint tokenizer of `card`. With `verify`, the file's
/// SHA-256 and vocabulary size must be the card's; BOS and EOS must always be
/// single added tokens with the card's ids.
pub fn load_tokenizer(
    card: &ModelCard,
    path: &std::path::Path,
    verify: bool,
) -> Result<tokenizers::Tokenizer, String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).map_err(|error| format!("cannot read tokenizer: {error}"))?;
    if verify && format!("{:x}", Sha256::digest(&bytes)) != card.tokenizer_sha256 {
        return Err(format!("{} tokenizer SHA-256 differs", card.backend_model));
    }
    let tokenizer = tokenizers::Tokenizer::from_bytes(&bytes)
        .map_err(|error| format!("cannot parse tokenizer: {error}"))?;
    if verify && tokenizer.get_vocab_size(true) != card.vocab_size as usize {
        return Err(format!("{} tokenizer vocabulary differs", card.backend_model));
    }
    for (token, id) in [(card.bos, card.bos_id), (card.eos, card.eos_id)] {
        if tokenizer.token_to_id(token) != Some(id) {
            return Err(format!("tokenizer id of {token} differs from {id}"));
        }
    }
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_target_card_requires_exact_ready_provenance_and_registered_profile() {
        use crate::engine::{native_target_tests::native, Rollback};
        let expected=native();
        let mut ready=BackendInfo { model:expected.model_id().to_string(),vocab_size:DEEPSEEK_V41_FLASH.vocab_size,
            slots:vec![1024],rollback:Rollback::Exact,prefill_chunk:1,sampling:false,rollback_points:false,fork:false,
            provenance:Some(expected.clone()) };
        assert!(DEEPSEEK_V41_FLASH.validate_backend(&ready,Some(&expected)).is_ok());
        assert!(DEEPSEEK_V41_FLASH.validate_backend(&ready,None).is_err());
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&ready,Some(&expected)).is_err());
        assert!(DEEPSEEK_V4_FLASH_0731.validate_backend(&ready,Some(&expected)).is_err());
        ready.provenance=None;
        assert!(DEEPSEEK_V41_FLASH.validate_backend(&ready,Some(&expected)).is_err());
        ready.provenance=Some(expected.clone());
        for field in ["overlay", "revision", "composition", "release"] {
            let TargetProvenance::Pair(actual)=ready.provenance.as_mut().unwrap() else { panic!("pair"); };
            match field {
                "overlay" => actual.overlay_sha256=Some("d".repeat(64)),
                "revision" => actual.source_revision="dba1be0a40aa45a94ad051997016db3960a90277".into(),
                "composition" => actual.composition_sha256=Some("c".repeat(64)),
                _ => actual.release_build_id=Some("c".repeat(64)),
            }
            assert!(DEEPSEEK_V41_FLASH.validate_backend(&ready,Some(&expected)).is_err(),"{field}");
            ready.provenance=Some(expected.clone());
        }
        ready.model=DEEPSEEK_V41_FLASH.backend_model.into();
        assert!(DEEPSEEK_V41_FLASH.validate_backend(&ready,Some(&expected)).is_err(),"September backend hidden behind alias");
        ready.provenance=None;
        assert!(DEEPSEEK_V41_FLASH.validate_backend(&ready,None).is_ok(),"old no-target behavior");
        let mut wrong_card=ModelCard { tokenizer_sha256:"wrong",..DEEPSEEK_V41_FLASH };
        ready.model=expected.model_id().to_string(); ready.provenance=Some(expected.clone());
        assert!(wrong_card.validate_backend(&ready,Some(&expected)).is_err());
        wrong_card.tokenizer_sha256=DEEPSEEK_V41_FLASH.tokenizer_sha256; wrong_card.encoder=Encoder::Dsv4;
        assert!(wrong_card.validate_backend(&ready,Some(&expected)).is_err());
    }

    #[test]
    fn cards_are_selected_by_frontend_and_map_efforts() {
        let v41 = by_frontend("deepseek-v4.1").unwrap();
        assert_eq!(v41.backend_model, "deepseek-ai/DeepSeek-V4.1-Flash");
        assert_eq!(v41.parse_effort("low"), Some(Effort(50)));
        assert_eq!(v41.parse_effort("medium"), Some(Effort(75)));
        assert_eq!(v41.parse_effort("max"), Some(Effort(100)));
        assert_eq!(v41.parse_effort("33"), Some(Effort(33)));
        assert_eq!(v41.parse_effort("0"), None);
        assert_eq!(v41.default_effort, Effort(75));
        let v4 = by_frontend("deepseek-v4-0731").unwrap();
        assert_eq!(v4.parse_effort("medium"), Some(Effort(0)));
        assert_eq!(v4.parse_effort("xhigh"), Some(Effort(1)));
        assert_eq!(v4.parse_effort("33"), None);
        assert_eq!(v4.effort_label(Effort(2)), "max");
        assert!(by_frontend("deepseek-v41").is_none(), "the protocol-v1 frontend is gone");
        // Caps are minima on each scale.
        assert_eq!(Effort(75).min(v41.parse_effort("low").unwrap()), Effort(50));
    }

    #[test]
    fn dsml_spellings_differ_between_the_cards() {
        let call = ToolCall {
            id: "1".into(),
            name: "f".into(),
            arguments: r#"{"a": 1}"#.into(),
        };
        let v41 = DEEPSEEK_V41_FLASH.render_tool_calls(std::slice::from_ref(&call));
        assert!(v41.starts_with("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\""));
        let v4 = DEEPSEEK_V4_FLASH_0731.render_tool_calls(&[call]);
        assert!(v4.starts_with("<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">"));
        for (card, block) in [(&DEEPSEEK_V41_FLASH, &v41), (&DEEPSEEK_V4_FLASH_0731, &v4)] {
            assert!(block.starts_with(&format!("<｜DSML｜{}>", card.dsml.calls)));
            assert!(block.contains(&format!("<｜DSML｜{} name=", card.dsml.invoke)));
            assert!(block.contains(&format!("<｜DSML｜{} name=", card.dsml.parameter)));
        }
    }

    #[test]
    fn composition_card_matches_base_identity_and_full_ready() {
        let expected: TargetProvenance = serde_json::from_value(crate::engine::nvfp4_test_support::schema3()).unwrap();
        let mut ready = BackendInfo { model: expected.model_id().to_string(), vocab_size: DEEPSEEK_V41_NVFP4.vocab_size,
            slots: vec![1_048_576], rollback: crate::engine::Rollback::Exact, prefill_chunk: 1,
            sampling: false, rollback_points: false, fork: false, provenance: Some(expected.clone()) };
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&ready, Some(&expected)).is_ok());
        if let Some(TargetProvenance::Pair(p)) = ready.provenance.as_mut() { p.composition_sha256 = Some("f".repeat(64)); }
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&ready, Some(&expected)).is_err());
        ready.provenance = Some(expected.clone()); ready.model = DEEPSEEK_V41_NVFP4.backend_model.into();
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&ready, Some(&expected)).is_err());
    }

    #[test]
    fn nvfp4_card_keeps_client_alias_and_requires_matching_provenance() {
        use crate::engine::{BackendInfo, Rollback, TargetProvenance};
        assert_eq!(DEEPSEEK_V41_NVFP4.served_model, "deepseek-v4.1-flash");
        assert_eq!(DEEPSEEK_V41_NVFP4.context_window, 1_048_576);
        assert!(by_frontend("deepseek-v4.1-nvfp4").is_some());
        let expected = TargetProvenance::Pair(crate::engine::PairTargetProvenance {
            release_build_id: None,
            schema_version: 1, kind: "mirage.v41.target".into(),
            model_id: DEEPSEEK_V41_NVFP4.backend_model.into(),
            source_revision: "source".into(), overlay_sha256: Some("overlay".into()),
            architecture_profile: None, composition_sha256: None, source_layout_sha256: None,
            kernel_id: "deepseek_v41.nvfp4_routed_expert.v1".into(), target_sm: "sm_121".into(), code_arch: "sm_121a".into(),
            quantization_id: "nvfp4-e2m1-e4m3-group16-w4a4-v1".into(),
            package_sha256: ["rank0".into(), "rank1".into()], build_id: "build".into(), activation_sha256: ["a0".into(), "a1".into()], block_bytes: 19_910_656, workspace_bytes_per_token: 11_149_568, layout_sha256: "layout".into(), served_model: "deepseek-v4.1-flash".into(),
        });
        let missing = BackendInfo {
            model: DEEPSEEK_V41_NVFP4.backend_model.into(), vocab_size: DEEPSEEK_V41_NVFP4.vocab_size,
            slots: vec![1_048_576], rollback: Rollback::Exact, prefill_chunk: 1,
            sampling: false, rollback_points: false, fork: false, provenance: None,
        };
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&missing, Some(&expected)).is_err());
        let mut ready = missing;
        ready.provenance = Some(expected.clone());
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&ready, Some(&expected)).is_ok());
        let mut release = expected.clone();
        if let TargetProvenance::Pair(p) = &mut release { p.schema_version = 2; p.release_build_id = Some("a".repeat(64)); }
        ready.provenance = Some(release.clone());
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&ready, Some(&release)).is_ok());
        if let Some(TargetProvenance::Pair(p)) = ready.provenance.as_mut() { p.release_build_id = Some("b".repeat(64)); }
        assert!(DEEPSEEK_V41_NVFP4.validate_backend(&ready, Some(&release)).is_err());
    }
}
