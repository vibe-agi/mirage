# Mirage thermal governor

Each Spark uses local sensors to control GPU clocks. The operating goal is to keep
the hottest ACPI zone at or below 89°C. Brief spikes between samples remain possible.
The legacy `board_c` and `--target-board` refer to the maximum of **all** ACPI zones.
The [NVIDIA zone names](https://docs.nvidia.com/dgx/dgx-spark/hardware.html#thermal-management)
come from `device/path`. CPU peak is the maximum of TS0E, TS0P, TS1E and TS1P.
TSOC is the SoC package, TGPU is the GPU hotspot and TUNC covers the uncore.
A CPU peak can coincide with TSOC. The hottest sensor alone cannot identify the heat source.

| Setting | Default behavior |
|---|---|
| Ceiling / floor | 2418 / 1400 MHz |
| Sampling | 5 s when cool, 1 s when warm or capped, 0.5 s within 1°C of emergency. Ordinary cuts have a separate 4.5 s cooldown. |
| Early cuts | Above 2000 MHz, trim up to 100 MHz at 85.5°C and rising, or at 86°C. Below that clock, cut 50 MHz at 86°C and require a further 0.3°C rise for repeated early cuts. Rapid warming near the limit bypasses the cooldown. |
| CPU peaks | Confirm a brief CPU peak on a second sample when both GPU sensors have at least 3°C headroom. If peak and GPU hotspot stay within 0.3°C of the last cut or cool, avoid repeated cuts below 86.5°C. |
| 30 s averages | ACPI target 86°C, GPU target 85°C. Lower the limit for sustained heat, raise 50 MHz if both averages and current readings are cool by 3°C. |
| Trial recovery | In a complete CPU-led window with GPU headroom, peak at most 85°C and no rise over 0.2°C between the first and last thirds, try 50 MHz. If heat forces a cut, wait 60 s and remember the lower ceiling until normal cooling. |
| Sustained cooling | When both readings stay 6°C below target, raise by 50, 100, 150 then 200 MHz per 10 s. |
| Emergency | At 88°C on any ACPI zone or 90°C on the GPU, immediately cut at least 200 MHz down to the floor and cap at 2000 MHz. Hold off on raises for 60 s. |
| Sensor failure | Incomplete readings block recovery. After 30 s cap at 2000 MHz. Failed clock writes are reported and retried. |

## Operate

    systemctl status mirage-thermal-governor        # state
    journalctl -u mirage-thermal-governor -f        # every cap change, with the temperatures that caused it
    sudo cat /run/mirage-thermal-governor.json      # current cap / temperatures (for the monitor)

Settings are read from `/etc/default/mirage-thermal-governor`, with `GOVERNOR_ARGS="..."`. Restart only when idle and cool because the unit restores the ceiling on exit.
Use `--dry-run` to log decisions without controlling the GPU. A simulation writes no state unless given a separate `--state-file`.
Use `--ceil 2000` during fixed-clock comparisons so the journal records any further throttling.
To remove the service, run `systemctl disable --now mirage-thermal-governor` (the 2418 MHz lock is restored), delete the unit,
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
