"""Validate retained paired gate logs and regenerate comparison.json."""
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "historical_defaults": {"ep2": ["CXE1", "CXE2", "CXE3"], "colsplit": ["CXC1", "CXC2", "CXC3"]},
    "production_settings": {"ep2": ["CXEP"], "colsplit": ["CXCP"]},
    "historical_profile": {"ep2": ["CXEN"], "colsplit": ["CXCN"]},
    "production_profile": {"ep2": ["CXEPN"], "colsplit": ["CXCPN"]},
}
IDENTITY = ("prefix", "length", "mode", "end", "checkpoints", "logits", "state", "ckpt", "steps", "final_state", "tokens")


def main():
    output = {"scope": "synthetic checkpointed 16K gate; first runs separate from in-process repetitions", "groups": {}}
    expected = None
    records = 0
    for group, arms in GROUPS.items():
        result = {}
        for arm, runs in arms.items():
            trials = []
            warm = []
            for run in runs:
                paired = []
                for rank in (0, 1):
                    text = (ROOT / f"run{run}-r{rank}.log").read_text()
                    rows = [dict(re.findall(r"(\w+)=(\S+)", line)) for line in text.splitlines()
                            if line.startswith("v41_prefill_gate ")]
                    assert rows, (run, rank, "missing rows")
                    assert f"v41_prefill_gate_result=PASS runs={len(rows)} mismatches=0" in text
                    assert f"rank {rank} closed: proof=0 successful_steps={2 * len(rows)} failed_steps=0" in text
                    for row in rows:
                        assert row['match'] == 'yes'
                        identity = {key: row[key] for key in IDENTITY}
                        if expected is None:
                            expected = identity
                        assert identity == expected, (run, rank, identity)
                        records += 1
                    paired.append([float(row['prefill_ms']) for row in rows])
                assert len(paired[0]) == len(paired[1])
                maxima = [max(a, b) for a, b in zip(*paired)]
                trials.append({"run": run, "rank0_ms": paired[0], "rank1_ms": paired[1], "max_rank_ms": maxima})
                warm.extend(maxima[1:])
            result[arm] = {"trials": trials, "warm_max_rank_ms": warm,
                           "warm_median_ms": statistics.median(warm) if warm else None}
        if result['ep2']['warm_median_ms'] and result['colsplit']['warm_median_ms']:
            result['colsplit_wall_increase_percent'] = 100 * (
                result['colsplit']['warm_median_ms'] / result['ep2']['warm_median_ms'] - 1)
        output['groups'][group] = result
    output.update(identity=expected, identical_gate_records=records)
    (ROOT / 'comparison.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({"identical_gate_records": records, "groups": {
        key: {k: v for k, v in value.items() if k.endswith('percent')} for key, value in output['groups'].items()}}))


if __name__ == '__main__':
    main()
