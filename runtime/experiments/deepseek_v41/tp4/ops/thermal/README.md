# Mirage thermal governor

Each DGX Spark runs the same `mirage-thermal-governor.service`. Each host sets its GPU
clock from local sensor readings. There is no model or process list. The clock limit
can affect sustained prefill speed. The board temperature goal is 89°C or lower.
Brief spikes between samples remain possible.

| Setting | Default behavior |
|---|---|
| Ceiling / floor | 2418 / 1400 MHz |
| Sampling | Every 5 s when cool. Every second while capped, at 80°C on either sensor, after a board rise of 2°C per reading, or on a missed board reading. |
| Early response | Trim 100 MHz per hot sample down to 2000 MHz at 85.5°C and rising, or at 86°C. At or below 2000 MHz trim another 50 MHz if still rising at or above 86°C. |
| 30 s averages | Targets of 86°C board and 85°C GPU. Trim 50 MHz at the target or 100 MHz at 2°C above it. Raise by 50 MHz when cool by 3°C. |
| Sustained cooling | When both sensors stay at least 6°C below target, raise by 50, 100, 150 then 200 MHz per 10 s. A rebound or a missing sample resets the step. Emergency holds take priority. |
| Emergency | At 88°C board or 90°C GPU, cut at least 200 MHz down to the floor and cap at 2000 MHz. Hold off on raises for 60 s. |
| Sensor failure | After 30 s without either temperature, cap at 2000 MHz. Service exit restores the ceiling. |

## Operate

    systemctl status mirage-thermal-governor        # state
    journalctl -u mirage-thermal-governor -f        # every cap change, with the temperatures that caused it
    sudo cat /run/mirage-thermal-governor.json      # current cap / temperatures (for the monitor)

Settings: `/etc/default/mirage-thermal-governor`, one line `GOVERNOR_ARGS="..."`, then `systemctl restart`.
`--dry-run` decides and logs without touching the clock; `--ceil 2000` holds a fixed lower clock (use this, not a
manual `nvidia-smi -lgc`, for timing comparisons: the journal then shows whether the clock stayed constant).
Remove: `systemctl disable --now mirage-thermal-governor` (the 2418 MHz lock is restored), delete the unit,
`/usr/local/sbin/mirage-thermal-governor.py` and the settings file.

## Earlier measurements with the original governor (2026-11-20)

- Why: node-1 powered itself off after 13 min at 93-95 C board under a sustained 1M-token prefill at 2418 MHz;
  all four ran 90-94 C for 17-37 min in the repeat, with GPU thermal-slowdown flags on every machine.
- Clock sweep on the live FP8 service (cool): 2418 / 2200 / 2000 / 1800 MHz -> decode 46.1 / 45.1 / 44.6 / 43.7 and
  72.8 / 71.9 / 71.0 / 69.7 tok/s (two prompts), 7.6K-token prefill 10.56 / 10.96 / 11.44 / 12.11 s. Decode is
  memory-bound (-5 % at -25 % clock); prefill loses about half the clock cut.
- Live test, governor active, 22.6 min of back-to-back 97K-token prompts: boards <= 89 C on three machines, one 10 s
  sample at 91 C on node-1, no GPU throttling; caps reached 2068 MHz (node-0), 2318 (node-2, node-3), none on
  node-1; throughput 671 -> ~632 tok/s (-6 %); back at 2418 MHz within 4 min of the load ending.
