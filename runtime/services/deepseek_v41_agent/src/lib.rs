//! Mirage model server: the agent-facing HTTP frontend (Anthropic Messages,
//! OpenAI Chat Completions and Responses) over a sessionful token backend
//! (protocol v2, [`session_backend`]) with token-prefix reuse ([`engine`]).
//!
//! A [`model_card`] parameterizes the service for one checkpoint:
//! DeepSeek-V4.1-Flash ([`dsv41`], the default) or DeepSeek-V4-Flash-0731
//! ([`dsv4`]).

pub mod admission;
pub mod cursor_backend;
pub mod cursor_protocol;
pub mod dsv4;
pub mod dsv41;
pub mod engine;
pub mod expert_stats;
pub mod joint_cursor_protocol;
pub mod mock;
pub mod model_card;
pub mod prompt;
pub mod protocol;
pub mod pyjson;
pub mod resident_mailbox;
pub mod resident_scheduler;
pub mod server;
pub mod serving_config;
pub mod session_backend;
pub mod splice;
pub mod testing;
pub mod v4_service;
