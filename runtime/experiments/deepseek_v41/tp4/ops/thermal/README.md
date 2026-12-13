# Mirage thermal governor

One service per DGX Spark (`mirage-thermal-governor.service`). It caps the GPU clock from the board and GPU
temperature so a machine never sits at its heat limits, and gives the clock back once it has cooled. The four Sparks
run in lockstep, so a cap on the hottest machine costs only what keeping it safe needs. Outputs never change.

| | |
|---|---|
| Ceiling / floor | 2418 / 1400 MHz |
| Early response | When board temperature is rising at 88.5°C or higher, or reaches 89°C, lower the cap by 100 MHz at most once every 5 s. At 2000 MHz and below the normal controller handles sustained heat. |
| Targets (30 s averages) | board 89 C, GPU 85 C: -50 MHz at the target, -100 MHz at +2 C, +50 MHz when 3 C below |
| Emergency (any reading) | board 93 C or GPU 90 C: straight to <= 2000 MHz, no raise for 60 s |
| Fail-safes | no temperature for 30 s -> 2000 MHz; service stopped or dead -> the 2418 MHz lock is restored |

## Operate

    systemctl status mirage-thermal-governor        # state
    journalctl -u mirage-thermal-governor -f        # every cap change, with the temperatures that caused it
    sudo cat /run/mirage-thermal-governor.json      # current cap / temperatures (for the monitor)

Settings: `/etc/default/mirage-thermal-governor`, one line `GOVERNOR_ARGS="..."`, then `systemctl restart`.
`--dry-run` decides and logs without touching the clock; `--ceil 2000` holds a fixed lower clock (use this, not a
manual `nvidia-smi -lgc`, for timing comparisons: the journal then shows whether the clock stayed constant).
Remove: `systemctl disable --now mirage-thermal-governor` (the 2418 MHz lock is restored), delete the unit,
`/usr/local/sbin/mirage-thermal-governor.py` and the settings file.

## Evidence (2026-11-20)

- Why: node-1 powered itself off after 13 min at 93-95 C board under a sustained 1M-token prefill at 2418 MHz;
  all four ran 90-94 C for 17-37 min in the repeat, with GPU thermal-slowdown flags on every machine.
- Clock sweep on the live FP8 service (cool): 2418 / 2200 / 2000 / 1800 MHz -> decode 46.1 / 45.1 / 44.6 / 43.7 and
  72.8 / 71.9 / 71.0 / 69.7 tok/s (two prompts), 7.6K-token prefill 10.56 / 10.96 / 11.44 / 12.11 s. Decode is
  memory-bound (-5 % at -25 % clock); prefill loses about half the clock cut.
- Live test, governor active, 22.6 min of back-to-back 97K-token prompts: boards <= 89 C on three machines, one 10 s
  sample at 91 C on node-1, no GPU throttling; caps reached 2068 MHz (node-0), 2318 (node-2, node-3), none on
  node-1; throughput 671 -> ~632 tok/s (-6 %); back at 2418 MHz within 4 min of the load ending.
- `test_governor.py`: 12 tests on a thermal model fitted to the cluster.
