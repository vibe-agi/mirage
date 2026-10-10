//! Constant-sized adaptive input budget, trained only on validated prefill work.
use serde::Serialize;
use std::time::Duration;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefillScheduling {
    #[default]
    Fixed,
    Adaptive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct AdaptivePrefillStatus {
    pub min_tokens: usize,
    pub bulk_max_tokens: usize,
    pub contended_max_tokens: usize,
    /// Estimator target; inactive when fixed_contended_tokens is set.
    pub target_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fixed_contended_tokens: Option<usize>,
}

pub(super) struct PrefillBudgeter {
    bounds: AdaptivePrefillStatus,
    cost_ns: u128,
}
impl PrefillBudgeter {
    pub(super) fn new(quantum: usize, fixed_contended_tokens: Option<usize>) -> Result<Self, String> {
        if quantum == 0 {
            return Err("adaptive prefill quantum must be positive".into());
        }
        if fixed_contended_tokens.is_some_and(|tokens| tokens == 0 || tokens > quantum) {
            return Err(
                "contended prefill quantum must be positive and no greater than quantum".into(),
            );
        }
        let bulk = quantum;
        Ok(Self {
            bounds: AdaptivePrefillStatus {
                min_tokens: fixed_contended_tokens.unwrap_or(bulk.min(256)),
                bulk_max_tokens: bulk,
                contended_max_tokens: fixed_contended_tokens.unwrap_or(bulk.min(1024)),
                target_ms: 1500,
                fixed_contended_tokens,
            },
            cost_ns: 3_000_000,
        })
    }
    pub(super) fn status(&self) -> AdaptivePrefillStatus {
        self.bounds
    }
    pub(super) fn budget(&self, contended: bool) -> usize {
        if !contended {
            return self.bounds.bulk_max_tokens;
        }
        if let Some(tokens) = self.bounds.fixed_contended_tokens {
            return tokens;
        }
        if self.bounds.bulk_max_tokens < 256 {
            return self.bounds.bulk_max_tokens;
        }
        let rows = 1_500_000_000u128 / self.cost_ns;
        let rounded = rows / 256 * 256;
        rounded.clamp(
            self.bounds.min_tokens as u128,
            self.bounds.contended_max_tokens as u128,
        ) as usize
    }
    pub(super) fn observe(&mut self, elapsed: Duration, rows: usize) -> Result<(), String> {
        if rows == 0 || rows > self.bounds.contended_max_tokens {
            return Err("adaptive prefill observed rows exceed effective bounds".into());
        }
        let rows = rows as u128;
        let nanos = elapsed.as_nanos();
        let sample = (nanos / rows)
            .checked_add(u128::from(nanos % rows != 0))
            .ok_or("adaptive prefill sample overflow")?
            .max(1);
        let smoothed = self
            .cost_ns
            .checked_mul(7)
            .and_then(|old| old.checked_add(sample))
            .ok_or("adaptive prefill cost overflow")?
            / 8;
        self.cost_ns = sample.max(smoothed);
        Ok(())
    }
}
