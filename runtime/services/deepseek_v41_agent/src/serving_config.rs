//! Explicit frontend mode and pure environment parsing. Production capacity
//! acceptance belongs here; small CPU fixtures remain valid Engine backends.
use crate::cursor_backend::CursorTransportConfig;
use crate::engine::SessionBackend;
use crate::resident_scheduler::{PrefillScheduling, ResidentConfig};
use std::time::{Duration, Instant};

pub const RESIDENT_MIN_POSITIONS: usize = 524_288;
pub const RESIDENT_TARGET_POSITIONS: usize = 1_048_576;

#[derive(Clone, Debug)]
pub enum CursorModeConfig {
    Serial,
    Resident {
        transport: CursorTransportConfig,
        resident: ResidentConfig,
    },
}
impl CursorModeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse(|name| std::env::var(name).ok())
    }

    /// Accept an injected lookup so tests never mutate process-global settings.
    pub fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let joint_rows = match get("MIRAGE_CURSOR_JOINT_ROWS").as_deref() {
            None | Some("0") => 0,
            Some(v @ ("2" | "3" | "4" | "5" | "6" | "7" | "8")) => v.parse().unwrap(),
            Some(_) => return Err("MIRAGE_CURSOR_JOINT_ROWS must be 0 or 2..8".into()),
        };
        match get("MIRAGE_CURSOR_BACKEND").as_deref() {
            None | Some("") | Some("0") if joint_rows == 0 => {
                if get("MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM").is_some() {
                    return Err("MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM requires resident adaptive mode".into());
                }
                return Ok(Self::Serial);
            }
            None | Some("") | Some("0") => {
                return Err("MIRAGE_CURSOR_JOINT_ROWS requires MIRAGE_CURSOR_BACKEND=1".into());
            }
            Some("1") => {}
            Some(_) => return Err("MIRAGE_CURSOR_BACKEND must be 0 or 1".into()),
        }
        if get("MIRAGE_BACKEND").as_deref() == Some("mock") {
            return Err("MIRAGE_CURSOR_BACKEND=1 requires a cursor executable, not mock".into());
        }
        let positive = |name: &str, default: usize| -> Result<usize, String> {
            let value = match get(name) {
                None => default,
                Some(value) => value
                    .parse()
                    .map_err(|_| format!("{name} must be a positive integer"))?,
            };
            if value == 0 {
                return Err(format!("{name} must be positive"));
            }
            Ok(value)
        };
        let seconds = |name: &str, default: usize| -> Result<Duration, String> {
            let value = u64::try_from(positive(name, default)?)
                .map_err(|_| format!("{name} overflows seconds"))?;
            let duration = Duration::from_secs(value);
            if Instant::now().checked_add(duration).is_none() {
                return Err(format!("{name} exceeds the deadline range"));
            }
            Ok(duration)
        };
        let transport = CursorTransportConfig {
            ready_timeout: seconds("MIRAGE_CURSOR_READY_S", 300)?,
            operation_timeout: seconds("MIRAGE_CURSOR_OPERATION_S", 120)?,
            shutdown_timeout: seconds("MIRAGE_CURSOR_SHUTDOWN_S", 5)?,
        };
        transport.validate()?;
        let resident = ResidentConfig {
            namespace: get("MIRAGE_CURSOR_NAMESPACE").unwrap_or_else(|| "default".into()),
            max_active: get("MIRAGE_CURSOR_MAX_ACTIVE")
                .map(|value| {
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| {
                            "MIRAGE_CURSOR_MAX_ACTIVE must be a positive integer".to_string()
                        })
                })
                .transpose()?,
            joint_rows,
            quantum: positive("MIRAGE_CURSOR_QUANTUM", 256)?,
            prefill_duty_percent: positive("MIRAGE_CURSOR_PREFILL_DUTY_PERCENT", 100)?,
            prefill_scheduling: match get("MIRAGE_CURSOR_PREFILL_SCHEDULING").as_deref() {
                None | Some("fixed") => PrefillScheduling::Fixed,
                Some("adaptive") => PrefillScheduling::Adaptive,
                Some(_) => {
                    return Err("MIRAGE_CURSOR_PREFILL_SCHEDULING must be fixed or adaptive".into());
                }
            },
            prefill_contended_quantum: get("MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM")
                .map(|value| {
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|n| *n > 0 && value.bytes().all(|b| b.is_ascii_digit()))
                        .ok_or_else(|| "MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM must be a positive integer".to_string())
                })
                .transpose()?,
            max_prompt_bytes: positive("MIRAGE_CURSOR_PROMPT_BYTES", 64 << 20)?,
            queue_timeout: seconds("MIRAGE_CURSOR_QUEUE_S", 900)?,
            request_timeout: seconds("MIRAGE_CURSOR_REQUEST_S", 7200)?,
            cancel_timeout: seconds("MIRAGE_CURSOR_CANCEL_S", 150)?,
        };
        if resident.namespace.is_empty() || resident.namespace.len() > 128 {
            return Err("MIRAGE_CURSOR_NAMESPACE must contain 1..128 UTF-8 bytes".into());
        }
        if resident.prefill_duty_percent > 100 {
            return Err("MIRAGE_CURSOR_PREFILL_DUTY_PERCENT must be 1..100".into());
        }
        if resident.quantum > crate::cursor_protocol::MAX_ADVANCE_TOKENS {
            return Err("MIRAGE_CURSOR_QUANTUM exceeds 32768".into());
        }
        resident.validate_prefill_policy()?;
        if resident.request_timeout < resident.queue_timeout {
            return Err("MIRAGE_CURSOR_REQUEST_S must be at least MIRAGE_CURSOR_QUEUE_S".into());
        }
        if resident.cancel_timeout <= transport.operation_timeout {
            return Err("MIRAGE_CURSOR_CANCEL_S must exceed MIRAGE_CURSOR_OPERATION_S".into());
        }
        Ok(Self::Resident {
            transport,
            resident,
        })
    }

    /// Enforce explicit mode and actual per-slot production capacity. Readiness
    /// does not demonstrate a filled million-token history or performance.
    pub fn validate_backend(&self, backend: &dyn SessionBackend) -> Result<(), String> {
        if let Some(crate::engine::TargetProvenance::Pipeline(p)) = &backend.info().provenance {
            p.validate()?;
            let Self::Resident { resident, .. } = self else {
                return Err("pipeline readiness requires resident cursor mode".into());
            };
            validate_pipeline_policy(resident, &p.performance_policy, &backend.info().slots)?;
        }
        match self {
            Self::Serial if backend.cursor_backend().is_some() => {
                Err("serial mode refuses a cursor backend; set MIRAGE_CURSOR_BACKEND=1".into())
            }
            Self::Serial => Ok(()),
            Self::Resident { resident, .. } => {
                let cursor = backend
                    .cursor_backend()
                    .ok_or("resident mode requires negotiated cursor capabilities")?;
                let caps = cursor.capabilities();
                resident.resolve_active_limit(caps.max_active)?;
                resident.validate_joint_limit(caps)?;
                resident.validate_prefill_policy()?;
                if caps.info.slots.is_empty()
                    || caps.info.slots.iter().any(|capacity| {
                        *capacity < RESIDENT_MIN_POSITIONS || *capacity != caps.info.slots[0]
                    })
                    || backend.info().slots != caps.info.slots
                {
                    return Err(format!(
                        "resident serving requires equal actual slots of at least {RESIDENT_MIN_POSITIONS} positions each (target {RESIDENT_TARGET_POSITIONS})"
                    ));
                }
                if resident.quantum > caps.max_advance_tokens {
                    return Err("MIRAGE_CURSOR_QUANTUM exceeds negotiated maximum".into());
                }
                Ok(())
            }
        }
    }
}

fn validate_pipeline_policy(resident: &ResidentConfig, policy: &crate::engine::PipelinePerformancePolicy,
    slots: &[usize]) -> Result<(), String> {
    if resident.quantum != policy.quantum || resident.prefill_duty_percent != policy.duty_percent ||
        resident.prefill_scheduling != PrefillScheduling::Fixed || resident.prefill_contended_quantum.is_some() ||
        resident.joint_rows != 0 || slots != [RESIDENT_TARGET_POSITIONS; 4] {
        return Err(format!("frontend settings conflict with admitted pipeline fixed quantum={}/duty={}/four1M policy",
            policy.quantum, policy.duty_percent));
    }
    Ok(())
}

#[cfg(test)]
mod joint_tests {
    use super::*;
    #[test]
    fn contended_quantum_requires_valid_adaptive_configuration() {
        for value in [None, Some("1"), Some("8192"), Some("32768")] {
            let mode = CursorModeConfig::parse(|name| match name {
                "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
                "MIRAGE_CURSOR_PREFILL_SCHEDULING" => Some("adaptive".into()),
                "MIRAGE_CURSOR_QUANTUM" => Some("32768".into()),
                "MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM" => value.map(str::to_string),
                _ => None,
            })
            .unwrap();
            let CursorModeConfig::Resident { resident, .. } = mode else {
                panic!("resident")
            };
            assert_eq!(
                resident.prefill_contended_quantum,
                value.map(|v| v.parse().unwrap())
            );
        }
        for value in [
            "0", "32769", "-1", "1.0", "true", "", " 1", "1 ", "+1",
            "999999999999999999999999999999",
        ] {
            assert!(
                CursorModeConfig::parse(|name| match name {
                    "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
                    "MIRAGE_CURSOR_PREFILL_SCHEDULING" => Some("adaptive".into()),
                    "MIRAGE_CURSOR_QUANTUM" => Some("32768".into()),
                    "MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM" => Some(value.into()),
                    _ => None,
                })
                .is_err(),
                "accepted {value:?}"
            );
        }
        for backend in ["0", "1"] {
            assert!(
                CursorModeConfig::parse(|name| match name {
                    "MIRAGE_CURSOR_BACKEND" => Some(backend.into()),
                    "MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM" => Some("1".into()),
                    _ => None,
                })
                .is_err()
            );
        }
        assert_eq!(ResidentConfig::default().prefill_contended_quantum, None);
    }
    #[test]
    fn joint_rows_defaults_and_admission_mismatches() {
        for value in ["0", "2", "3", "4", "5", "6", "7", "8"] {
            let mode = CursorModeConfig::parse(|name| match name {
                "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
                "MIRAGE_CURSOR_JOINT_ROWS" => Some(value.into()),
                _ => None,
            })
            .unwrap();
            let CursorModeConfig::Resident { resident, .. } = mode else {
                panic!("resident")
            };
            assert_eq!(resident.joint_rows, value.parse::<usize>().unwrap());
        }
        assert_eq!(ResidentConfig::default().joint_rows, 0);
        assert!(CursorModeConfig::parse(|name| (name == "MIRAGE_CURSOR_JOINT_ROWS").then(|| "2".into())).is_err());
    }
    #[test]
    fn joint_rows_reject_malformed_settings() {
        for value in ["1", "9", "-2", " 2", "2 ", "+2", "", "02"] {
            assert!(
                CursorModeConfig::parse(|name| match name {
                    "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
                    "MIRAGE_CURSOR_JOINT_ROWS" => Some(value.into()),
                    _ => None,
                })
                .is_err(),
                "accepted {value:?}"
            );
        }
    }
}

#[cfg(test)]
mod pipeline_policy_tests {
    use super::*;
    #[test]
    fn pipeline_provenance_policy_rejects_defaults_and_preserves_four_request_slots() {
        for (selected_quantum,selected_duty) in [(16384,75),(32768,100)] {
            let mut value=crate::engine::pipeline_provenance_tests::fixture();
            value["performance_policy"]["quantum"]=selected_quantum.into();
            value["performance_policy"]["duty_percent"]=selected_duty.into();
            let p: crate::engine::TargetProvenance=serde_json::from_value(value).unwrap();
            let crate::engine::TargetProvenance::Pipeline(p)=p else {panic!("pipeline");};
            for (quantum,duty,scheduling) in [(None,None,"fixed"),
                (Some("16384"),Some("75"),"fixed"),(Some("32768"),Some("100"),"fixed"),
                (Some("32768"),Some("75"),"fixed"),(Some("16384"),Some("100"),"fixed"),
                (Some("32768"),Some("100"),"adaptive")] {
                let mode=CursorModeConfig::parse(|key| match key {
                    "MIRAGE_CURSOR_BACKEND"=>Some("1".into()),
                    "MIRAGE_CURSOR_QUANTUM"=>quantum.map(str::to_string),
                    "MIRAGE_CURSOR_PREFILL_DUTY_PERCENT"=>duty.map(str::to_string),
                    "MIRAGE_CURSOR_PREFILL_SCHEDULING"=>Some(scheduling.into()),_=>None,
                }).unwrap();
                let CursorModeConfig::Resident{resident,..}=mode else {panic!("resident");};
                let expected=scheduling=="fixed" && resident.quantum==selected_quantum && resident.prefill_duty_percent==selected_duty;
                assert_eq!(validate_pipeline_policy(&resident,&p.performance_policy,&[RESIDENT_TARGET_POSITIONS;4]).is_ok(),expected);
                assert_eq!(resident.resolve_active_limit(4).unwrap(),4);
            }
        }
    }
}
