//! Expert-store paging statistics of a request (protocol v2, optional
//! `done.stats`): `{"expert_store":{"request":[R0,R1],"total":[T0,T1]}}`,
//! one entry per TP rank. Each entry is an object of integer counter groups
//! (`decode`, `prefill`, `prewarm`, `io`, `limiter`, `churn`) or `null` when
//! the backend could not reach that rank. `request` covers this request only,
//! `total` everything since the backend activated.
//!
//! Pure formatting for the request log line and `/healthz`; malformed or
//! missing parts never panic: an absent counter reads as 0, an absent rank as
//! `-`.

use serde_json::{Value, json};

fn counter(rank: &Value, group: &str, name: &str) -> u64 {
    rank.get(group)
        .and_then(|group| group.get(name))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

fn ranks<'a>(stats: &'a Value, which: &str) -> Option<&'a Vec<Value>> {
    stats.get("expert_store")?.get(which)?.as_array()
}

/// One rank's request summary, fixed keys and integers only:
/// `d:LOOKUPS/HITS/MISSES/MISS_MB/STALL_MS,p:LOOKUPS/HITS/LATE/STREAM_MB/STALL_MS,`
/// `io:BULK_BUSY_MS,lim:PAUSES/THROTTLED_MS`
/// (decode hits include ring hits; prefill hits are LRU hits plus Blocks
/// prefetched in time; LATE = prefetched Blocks the prefill waited for;
/// MB = 10^6 bytes; ms rounded down).
fn summary(rank: &Value) -> String {
    if !rank.is_object() {
        return "-".into();
    }
    let mb = |bytes: u64| bytes / 1_000_000;
    let ms = |ns: u64| ns / 1_000_000;
    format!(
        "d:{}/{}/{}/{}/{},p:{}/{}/{}/{}/{},io:{},lim:{}/{}",
        counter(rank, "decode", "lookups"),
        counter(rank, "decode", "hits").saturating_add(counter(rank, "decode", "ring_hits")),
        counter(rank, "decode", "misses"),
        mb(counter(rank, "decode", "miss_bytes")),
        ms(counter(rank, "decode", "stall_ns")),
        counter(rank, "prefill", "lookups"),
        counter(rank, "prefill", "cache_hits").saturating_add(counter(rank, "prefill", "ready")),
        counter(rank, "prefill", "inflight"),
        mb(counter(rank, "prefill", "bytes")),
        ms(counter(rank, "prefill", "stall_ns")),
        ms(counter(rank, "io", "bulk_busy_ns")),
        counter(rank, "limiter", "pauses"),
        ms(counter(rank, "limiter", "throttled_ns")),
    )
}

/// The request log tokens `xs0=… xs1=…` (one per rank the backend reported),
/// or `None` when `stats` carries no Expert-store request statistics.
pub fn log_tokens(stats: &Value) -> Option<String> {
    let request = ranks(stats, "request")?;
    if request.is_empty() {
        return None;
    }
    Some(
        request
            .iter()
            .enumerate()
            .map(|(rank, value)| format!("xs{rank}={}", summary(value)))
            .collect::<Vec<_>>()
            .join(" "),
    )
}

/// `/healthz` `expert_store`: the latest cumulative totals and the last
/// request's counters, as the backend reported them.
pub fn healthz(stats: &Value) -> Option<Value> {
    let total = ranks(stats, "total")?;
    let request = ranks(stats, "request")?;
    Some(json!({"total": total, "last_request": request}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rank(decode_misses: u64) -> Value {
        json!({
            "decode": {"sets": 40, "lookups": 120, "hits": 110, "ring_hits": 4, "inflight": 0,
                       "misses": decode_misses, "miss_bytes": decode_misses * 18_800_640,
                       "waits": 5, "stall_ns": 12_345_678},
            "prefill": {"lookups": 4480, "cache_hits": 3000, "ready": 1400, "inflight": 60,
                        "on_demand": 20, "waits": 80, "stall_ns": 420_000_000,
                        "prefetched": 3155, "reads": 3175, "bytes": 59_690_032_000_u64},
            "prewarm": {"reads": 0, "bytes": 0},
            "io": {"reads": 3181, "bytes": 59_802_835_840_u64, "failures": 0,
                   "busy_ns": 4_900_000_000_u64, "bulk_busy_ns": 4_890_000_000_u64},
            "limiter": {"pauses": 2, "paused_ns": 3_000_000, "throttled_ns": 2_500_000},
            "churn": {"evictions": 6, "promotions": 4, "ring_recycles": 3000, "ring_steals": 0}
        })
    }

    #[test]
    fn tokens_summarize_both_ranks_with_fixed_keys() {
        let stats = json!({"expert_store": {
            "request": [rank(6), rank(3)],
            "total": [rank(60), rank(30)]
        }});
        assert_eq!(
            log_tokens(&stats).unwrap(),
            "xs0=d:120/114/6/112/12,p:4480/4400/60/59690/420,io:4890,lim:2/2 \
             xs1=d:120/114/3/56/12,p:4480/4400/60/59690/420,io:4890,lim:2/2"
        );
    }

    #[test]
    fn missing_parts_never_panic() {
        // An unreachable rank 1, empty groups, wrong types: zeros and "-".
        let stats = json!({"expert_store": {
            "request": [{"decode": {"lookups": "x"}, "io": 7}, null],
            "total": [{}, null]
        }});
        assert_eq!(
            log_tokens(&stats).unwrap(),
            "xs0=d:0/0/0/0/0,p:0/0/0/0/0,io:0,lim:0/0 xs1=-"
        );
        assert_eq!(log_tokens(&json!({})), None);
        assert_eq!(log_tokens(&json!({"expert_store": {"request": []}})), None);
        assert_eq!(log_tokens(&json!({"expert_store": {"request": 5}})), None);
        assert_eq!(log_tokens(&json!(null)), None);
        // Adversarial counters saturate instead of overflowing.
        let huge = json!({"expert_store": {"request": [{"decode": {"hits": u64::MAX, "ring_hits": 1}}]}});
        assert!(log_tokens(&huge).unwrap().starts_with(&format!("xs0=d:0/{}/", u64::MAX)));
        assert_eq!(healthz(&json!({"expert_store": {"request": [null]}})), None);
    }

    #[test]
    fn healthz_keeps_the_full_objects() {
        let stats = json!({"expert_store": {
            "request": [rank(6), null],
            "total": [rank(60), null]
        }});
        let health = healthz(&stats).unwrap();
        assert_eq!(health["total"][0]["decode"]["misses"], 60);
        assert!(health["total"][1].is_null());
        assert_eq!(health["last_request"][0]["prefill"]["prefetched"], 3155);
    }
}
