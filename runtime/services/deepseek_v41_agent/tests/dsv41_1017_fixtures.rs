//! Authenticated official 1017 text examples; raw bytes and source pins are
//! separate from the frozen September fixtures. No publisher code executes.
mod common;

use deepseek_recipe::openai::ChatCompletionRequest;
use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
use mirage_model_server::{dsv41::{self, Effort, RenderOptions}, prompt::{ImagePolicy, Segment}, testing::byte_level_tokenizer};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::Arc};

#[test]
fn native_target_official_1017_text_examples_are_pinned_and_byte_exact() {
    let dir=Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dsv41_1017");
    let provenance: Value=serde_json::from_slice(&std::fs::read(dir.join("provenance.json")).unwrap()).unwrap();
    assert_eq!(provenance["model_id"],"deepseek-ai/DeepSeek-V4.1-Flash-1017");
    assert_eq!(provenance["revision"],"1bae0e1088993b9b82de08f59de5be5a34e42170");
    assert_eq!(provenance["encoding"]["sha256"],"13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2");
    let pins=[
        ("test_input_1.json","6a5a86694e47169c8f0c9243a7e24cc5db05447be0d3d3a9891034e913c518de"),
        ("test_input_2.json","fd985cda88e8640b8e2404d8e659f7006cad204eb41f73c9e6662b1f218c01aa"),
        ("test_input_3.json","4207613f15c79b95ad92074bdb8b2b81c5ce9cfdf15b7a67f58ded6bb3ec4fa5"),
        ("test_input_4.json","4c3890a7bc042ec6396d98d024a39a73cdcffbe1d0253e852da0c35e65296f3e"),
        ("test_output_1.txt","91f79aa955717b414a82aabfb38bcd83ab5a998bd47db89d2a26338e8d3de550"),
        ("test_output_2.txt","9fa162587b73ab9b315be5c88d433f9e0e681b4b36926952f289099ed9bc1dab"),
        ("test_output_3.txt","cf2b801d0738c88abb691bf4a096000c0e0737faab8a54a4ba5243c5513a3711"),
        ("test_output_4.txt","94433b68370dcc69fa61efc5011b5d0e28685e4716fee1ee77fbbfc0c9935b54"),
    ];
    for (name, sha) in pins {
        let bytes=std::fs::read(dir.join(name)).unwrap();
        assert_eq!(format!("{:x}",Sha256::digest(&bytes)),sha,"{name}");
        let entry=provenance["files"].as_array().unwrap().iter().find(|e|e["path"].as_str().unwrap().ends_with(name)).unwrap();
        assert_eq!(entry["sha256"],sha); assert_eq!(entry["bytes"],bytes.len());
    }
    for i in 1..=4 {
        let input: Value=serde_json::from_slice(&std::fs::read(dir.join(format!("test_input_{i}.json"))).unwrap()).unwrap();
        let mut messages=if input.is_array() { input.as_array().unwrap().clone() } else { input["messages"].as_array().unwrap().clone() };
        if let Some(tools)=input.get("tools") { messages[0]["tools"]=tools.clone(); }
        let thinking=input["thinking_mode"]=="thinking";
        let expected=std::fs::read_to_string(dir.join(format!("test_output_{i}.txt"))).unwrap();
        let actual=dsv41::encode_messages(&messages,thinking,true,Effort::DEFAULT).unwrap();
        assert_eq!(actual,expected,"example {i}");
        let segments=dsv41::render_segments(&messages,thinking,true,Effort::DEFAULT).unwrap();
        assert_eq!(segments.iter().map(Segment::text).collect::<String>(),expected,"segments {i}");
    }
}

#[test]
fn native_target_conversation_tool_choice_none_keeps_current_reasoning() {
    let request: ChatCompletionRequest=serde_json::from_value(json!({
        "model":"deepseek-v4.1-flash","reasoning_effort":"high","tool_choice":"none",
        "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
        "messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},
            {"role":"user","content":"q2"},{"role":"assistant","content":"","reasoning_content":"r2",
            "tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"value"}]
    })).unwrap();
    let converted=request.convert(ConversionOptions::default()).unwrap();
    let messages=dsv41::messages_from_conversation(&converted.conversation,ImagePolicy::Reject).unwrap();
    assert!(messages.iter().all(|m|m.get("tools").is_none()));
    let prompt=dsv41::render_prompt_segments(&converted.conversation,&RenderOptions {
        drop_thinking:true,effort:Effort::DEFAULT,images:ImagePolicy::Reject,
    }).unwrap().iter().map(Segment::text).collect::<String>();
    assert!(!prompt.contains("r1"));
    assert!(prompt.contains("<think>r2</think>"),"{prompt}");
    assert!(prompt.ends_with("<tool_result>value</tool_result><｜Assistant｜><think>"));
}

#[tokio::test]
async fn native_target_valid_spaced_dsml_completion_retains_public_namespace_shape() {
    // Verbatim V41_TOOL_CALL_OUTPUT text from authenticated test_encoding.py
    // (SHA-256 288b79c9ea7d018ae03b0dd3e54a8220cc3a2df1ff97f59907e75ed8112765d6).
    // The second case checks Mirage's deliberate qualified-name representation.
    let official="  reason  </think>summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
    for (text,name) in [(official.to_string(),"lookup"),
        (official.replace("name=\"lookup\"","name=\"tools::lookup\""),"tools::lookup")] {
        let parsed=common::stream_parse(&text,true,Arc::new(byte_level_tokenizer())).await;
        assert_eq!(parsed.reasoning,"  reason  ");
        assert_eq!(parsed.content,"summary");
        assert_eq!(parsed.tool_calls.len(),1);
        assert_eq!(parsed.tool_calls[0].0,name);
        assert_eq!(serde_json::from_str::<Value>(&parsed.tool_calls[0].1).unwrap(),json!({"query":"value","limit":2}));
    }
}
