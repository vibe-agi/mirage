//! Schema4 joint identities and complete-operation framing.
use crate::cursor_protocol::{self, CursorBatch, CursorCapabilities};
use serde::{Deserialize, Serialize};
pub const JOINT_EVENT_COUNT: usize = 65;
pub const JOINT_EVENT_BYTES: usize = JOINT_EVENT_COUNT * cursor_protocol::EVENT_BYTES;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JointCursorAuthority {
    pub revision: u64,
    pub generation: u64,
    pub position: usize,
    pub digest: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointCursorRef {
    pub request_id: String,
    pub expected: JointCursorAuthority,
}
#[derive(Clone, Debug)]
pub struct JointCursorCommand {
    pub rows: Vec<JointCursorRef>,
}
#[derive(Clone, Debug)]
pub struct JointCursorBatch {
    pub rows: Vec<CursorBatch>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Authority {
    revision: u64,
    generation: u64,
    position: usize,
    digest: String,
}
pub(crate) fn parse_authority(value: serde_json::Value) -> Result<JointCursorAuthority, String> {
    let a: Authority =
        serde_json::from_value(value).map_err(|e| format!("joint authority: {e}"))?;
    if a.revision == 0 {
        return Err("joint revision is zero".into());
    }
    Ok(JointCursorAuthority {
        revision: a.revision,
        generation: a.generation,
        position: a.position,
        digest: cursor_protocol::digest(&a.digest)?,
    })
}
impl JointCursorCommand {
    pub(crate) fn validate(&self, caps: &CursorCapabilities) -> Result<(), String> {
        if caps.schema_version != 4
            || self.rows.len() < 2
            || self.rows.len() > caps.joint_max_rows.unwrap_or(0)
        {
            return Err("joint row count/capability differs".into());
        }
        for (i, row) in self.rows.iter().enumerate() {
            if row.request_id.is_empty()
                || row.request_id.len() > 128
                || row.expected.revision == 0
                || row.expected.position >= caps.info.slots[0]
                || self.rows[..i]
                    .iter()
                    .any(|r| r.request_id == row.request_id)
            {
                return Err("joint row identity/authority differs".into());
            }
        }
        Ok(())
    }
}
pub(crate) fn serialize_command(
    command: &JointCursorCommand,
    sequence: u64,
    caps: &CursorCapabilities,
) -> Result<Vec<u8>, String> {
    command.validate(caps)?;
    if sequence == 0 {
        return Err("joint sequence is zero".into());
    }
    #[derive(Serialize)]
    struct Row<'a> {
        request_id: &'a str,
        authority: Authority,
    }
    #[derive(Serialize)]
    struct Command<'a> {
        schema_version: u32,
        op: &'static str,
        sequence: u64,
        rows: Vec<Row<'a>>,
    }
    cursor_protocol::serialize(
        &Command {
            schema_version: 4,
            op: "advance_joint",
            sequence,
            rows: command
                .rows
                .iter()
                .map(|r| Row {
                    request_id: &r.request_id,
                    authority: Authority {
                        revision: r.expected.revision,
                        generation: r.expected.generation,
                        position: r.expected.position,
                        digest: crate::session_backend::digest_hex(r.expected.digest),
                    },
                })
                .collect(),
        },
        caps.command_bytes,
    )
}
pub(crate) fn parse_complete(
    bytes: &[u8],
    sequence: u64,
    command: &JointCursorCommand,
) -> Result<(), String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Complete {
        schema_version: u32,
        event: String,
        sequence: u64,
        request_ids: Vec<String>,
    }
    let c: Complete = cursor_protocol::parse_closed(bytes)?;
    if c.schema_version != 4
        || c.event != "joint_complete"
        || c.sequence != sequence
        || !c
            .request_ids
            .iter()
            .map(String::as_str)
            .eq(command.rows.iter().map(|r| r.request_id.as_str()))
    {
        return Err("joint completion membership/order differs".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_protocol::{BatchParser, Operation, parse_ready};
    fn caps() -> CursorCapabilities {
        parse_ready(br#"{"schema_version":4,"event":"backend_ready","capabilities":{"model":"cpu","vocab_size":100,"slots":[{"max_positions":64},{"max_positions":64}],"rollback":"exact","prefill_chunk":4,"sampling":true,"rollback_points":true,"fork":true,"cursor_protocol":2,"max_active":2,"max_advance_tokens":32768,"command_bytes":16777216,"event_bytes":65536,"event_count":8,"joint_max_rows":2,"joint_inputs_per_row":1,"joint_event_count":65}}"#).unwrap()
    }
    fn command() -> JointCursorCommand {
        JointCursorCommand {
            rows: ["a", "b"]
                .iter()
                .map(|id| JointCursorRef {
                    request_id: (*id).into(),
                    expected: JointCursorAuthority {
                        revision: 2,
                        generation: 1,
                        position: 0,
                        digest: crate::engine::DIGEST_SEED,
                    },
                })
                .collect(),
        }
    }
    #[test]
    fn closed_authority_and_completion_shapes() {
        let command = command();
        let wire: serde_json::Value =
            serde_json::from_slice(&serialize_command(&command, 2, &caps()).unwrap()).unwrap();
        assert!(wire.get("request_id").is_none());
        assert!(wire["rows"][0].get("authority").is_some());
        assert!(wire["rows"][0].get("expected").is_none());
        let good = serde_json::json!({"schema_version":4,"event":"joint_complete","sequence":2,"request_ids":["a","b"]});
        parse_complete(&serde_json::to_vec(&good).unwrap(), 2, &command).unwrap();
        for bad in [
            serde_json::json!({"schema_version":4,"event":"joint_complete","sequence":2,"request_ids":["b","a"]}),
            serde_json::json!({"schema_version":4,"event":"joint_complete","sequence":2,"request_ids":["a","a"]}),
            serde_json::json!({"schema_version":4,"event":"joint_complete","sequence":2,"request_ids":["a"]}),
            serde_json::json!({"schema_version":4,"event":"joint_complete","sequence":2,"request_ids":["a","b"],"extra":0}),
        ] {
            assert!(parse_complete(&serde_json::to_vec(&bad).unwrap(), 2, &command).is_err());
        }
        for text in [
            r#"{"revision":1,"generation":1,"position":0,"digest":"CBF29CE484222325"}"#,
            r#"{"revision":0,"generation":1,"position":0,"digest":"cbf29ce484222325"}"#,
            r#"{"revision":1,"position":0,"digest":"cbf29ce484222325"}"#,
            r#"{"revision":1,"generation":1,"position":0,"digest":"cbf29ce484222325","extra":1}"#,
        ] {
            assert!(parse_authority(serde_json::from_str(text).unwrap()).is_err());
        }
    }
    #[test]
    fn strict_schema4_yield_and_frame_bounds() {
        let caps = caps();
        let good = serde_json::json!({"schema_version":4,"event":"yield","sequence":2,"request_id":"a","slot":0,"position":0,"digest":"cbf29ce484222325","joint_authority":{"revision":2,"generation":1,"position":0,"digest":"cbf29ce484222325"}});
        let mut parser = BatchParser::new("a", 0, 2, Operation::Advance, false, &caps);
        assert!(parser.push(&serde_json::to_vec(&good).unwrap()).unwrap());
        assert!(parser.finish().is_ok());
        for fault in [
            "missing",
            "unknown",
            "wrong_digest",
            "wrong_position",
            "duplicate",
        ] {
            let mut bad = good.clone();
            match fault {
                "missing" => {
                    bad.as_object_mut().unwrap().remove("joint_authority");
                }
                "unknown" => bad["joint_authority"]["extra"] = 1.into(),
                "wrong_digest" => bad["joint_authority"]["digest"] = "0000000000000000".into(),
                "wrong_position" => bad["joint_authority"]["position"] = 1.into(),
                _ => {}
            }
            let mut line = serde_json::to_string(&bad).unwrap();
            if fault == "duplicate" {
                line = line.replacen("\"revision\":2", "\"revision\":2,\"revision\":2", 1);
            }
            let mut parser = BatchParser::new("a", 0, 2, Operation::Advance, false, &caps);
            assert!(parser.push(line.as_bytes()).is_err(), "{fault}");
        }
        assert!(
            BatchParser::new("a", 0, 2, Operation::Advance, false, &caps)
                .finish()
                .is_err()
        );
        let mut parser = BatchParser::new("a", 0, 2, Operation::Advance, false, &caps);
        assert!(
            parser
                .push(&vec![b' '; cursor_protocol::EVENT_BYTES + 1])
                .is_err()
        );
        assert_eq!(JOINT_EVENT_COUNT, 65);
        assert_eq!(JOINT_EVENT_BYTES, 4_259_840);
        let mut too_many = command();
        too_many.rows.push(too_many.rows[0].clone());
        assert!(serialize_command(&too_many, 2, &caps).is_err());
    }
}
