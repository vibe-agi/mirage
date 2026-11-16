# Mirage monitor

A web dashboard for the cluster's machines and the serving stack, with trend charts from 10-second samples up
to a year back. Three files do the work, plus the bundled chart library (uPlot 1.6.30, MIT, in `static/`, so the
page needs no internet access):

| File | Role |
| --- | --- |
| `probe.py` | One JSON sample per interval from a host: GPU (temperature, power, SM clock, utilization, clock event reasons), every thermal zone, NVMe / NIC / Wi-Fi chip temperatures, CPU load / utilization / clocks, MemAvailable, disks, RDMA port state + data / error / congestion counters, Wi-Fi signal and bitrate, a 1-packet ping to each ring peer, the `mirage-*` containers and user units. Standard library, nothing installed on the host. |
| `collector.py` | Streams `probe.py` from every host over one ssh session each, follows the service journal on rank 0, polls `/healthz`, stores everything in SQLite and serves the dashboard and a JSON API. |
| `index.html` | The dashboard: alerts, service KPIs and cache banks, per-machine cards, service and machine trend charts, recent requests. Light and dark, works on a phone. |

Hosts, ring peers, the unit and the container names all come from the cluster file (`ops/cluster.ours.json`); the
serving backends come from `ops/backends.ours.json` (below).

## Backends

The four machines serve with one stack at a time. Both stacks answer on the cluster's frontend address (rank 0, port
18971), and each needs most of every machine's memory. `ops/backends.ours.json` (`mirage.backends.v1`) names them.
`install.sh` copies it next to the collector as `backends.json`; without it the monitor knows Mirage only.

| id | Stack | Processes | Health | Memory floor |
| --- | --- | --- | --- | --- |
| `mirage` | Mirage TP4, DeepSeek-V4.1-Flash-1017 | containers `mirage-NAME-r0..3` + user unit `mirage-NAME.service` on rank 0 (cluster file) | `/healthz` JSON `"status":"ok"` | 16 GiB (Rule H) |
| `sglang` | SGLang, RED-SNOW 5.3 Flash FP8 + DFlash2 ([fork](https://github.com/xujinzheng/sglang/tree/red-snow-gb10)) | containers `red-snow-fp8-rank0..3` (made by `red-snow-fp8-deploy-v0523/launch-node.sh`) | `/healthz` = SGLang readiness (200; 503 while loading) | 4 GiB |

The active backend is the one whose containers or unit the hosts' `docker ps` / user units show running; "none" and
"conflict" (more than one) are alerts. The memory-floor alerts, the container alerts and the health check follow it.
For SGLang the monitor reads `/metrics` (open, no API key): running and queued requests, KV cache use, speculative
accept length, and the per-model request / prompt / cached / generated counters. Their increases per poll go to the
`token_counts` table and feed the token consumption tables like Mirage's request lines do, counted from when the
monitor first read them. There are no per-request rows (SGLang logs at warning level), so the per-request charts and
the recent-requests table stay Mirage-only.

## Switching

The dashboard's Backend section switches the serving stack: **Switch to …**, then paste the control token. A switch
interrupts the service on every machine. The token is `~/.config/mirage-monitor/control-token` on the hub, created by
`install.sh enable-switch` (mode 600, never printed; `disable-switch` deletes it). Without that file the section is
read-only.
`POST /api/backend/switch` `{"to": ID, "force": false}` with the header `X-Monitor-Token` does the same. The page
sends it from its own origin; the server answers no CORS preflight, so other sites cannot.

One switch at a time, in the collector:

1. **preflight**: every target container exists (Mirage: its unit is installed). Nothing stops otherwise.
2. **stop**: every backend with anything running. Mirage: `systemctl --user stop UNIT`, then `docker stop -t 30` its
   containers (as `tp4.sh stop`). SGLang: `docker stop -t 60` its containers. The containers are kept; restart
   policies don't bring a stopped container back. Then everything must be stopped and port 18971 free.
3. **free**: drop the page cache on every host (`sudo -n`, else a privileged container of the cluster image). Then
   wait until every MemAvailable is above 64 GiB (`--switch-min-free-gib`).
4. **start**. Mirage: `docker update --restart=unless-stopped` + `docker start` r3, r2, r1, then `systemctl --user
   reset-failed` + `start` the unit (OPERATIONS.md Persistence; `autoresearch/redeploy.sh` start_group). SGLang:
   `docker start` all four, with the mounts and arguments they were created with.
5. **wait** for the health check: Mirage up to 20 min, SGLang 15 min (`start_timeout_s`; its start took 477 s on
   2026-11-16). It fails early when the unit failed or a started container stayed exited. A host that does not
   answer a query (ssh down, timeout) is retried and then reported. It never counts as a stopped container, and
   while waiting it does not end the start.

If anything fails after preflight, the target is stopped again and the backend that was serving is started and
waited for. The outcome is `failed; rolled back to ID`, or `failed; rollback failed` (then the machines need a look).
Each switch is logged (dashboard and `backend_events`) with its duration; the page shows the last one as the
expected downtime. The state is saved after every step. If the monitor restarts during a switch, the switch shows
**interrupted** and is not resumed; every step is idempotent, so switching again finishes the job. The switch refuses
while requests are in flight unless forced (the page asks).

`collector.py --cluster C --backends B --plan TO [--plan-from FROM]` prints every per-host command of a switch,
simulated (no host contacted). `--check` runs a switch's read-only queries now, through the same runner a switch uses:
every backend container's state, the unit, the frontend port, MemAvailable, `sudo -n`, and the control token's
presence. Run it on the hub after an install; there the hub's own commands run without ssh.

Clients: the two stacks use **different API keys and model names** (Mirage: `frontend.api_key_file` in the cluster
file, model `deepseek-v4.1-flash`; SGLang: `red-snow-fp8-deploy/api-key`, model `red-snow-5.3-flash-fp8`). A client
must change both after a switch.

After a reboot: SGLang's containers come back by their restart policy if they were running. Mirage's followers come
back too, but its unit is currently disabled, so rank 0 and the frontend stay down until the unit is started (a
switch does that).

## What it records

- **Service** (from the frontend's request log lines — lengths, timings, class, outcome and the served model name
  only; request ids, connection hashes and text are dropped while parsing): per-request decode speed, time to first
  token, queue time, cache hit rate, prefill seconds and positions, generated tokens, failures; speculative tokens
  per verify step; token consumption by model (input, cached, output) for the last 24 hours, 7 days and the
  current month. Requests stored before the model column existed get it once from the journal at start. From `/healthz`: health, active / queued requests, cache bank occupancy, throughput, rank-0 MemAvailable.
  The first start reads the last 14 days of the journal.
- **Machines**: everything `probe.py` reports, plus rates computed from counters (RDMA Gb/s per port, CPU
  utilization, disk MB/s, Wi-Fi Mb/s). The dashboard's fixed 24-hour temperature section plots the CPU (the hottest
  of the four core-cluster zones: ACPI TS0E, TS0P, TS1E, TS1P = thermal zones 1-4; zone 0 is TSOC, 5 TGPU, 6 TUNC)
  and the GPU (nvidia-smi) per machine.
- **Frontend intake and process memory** (rank 0's probe, `--frontend-port`): connections holding request bytes
  the frontend has not read for 30 s or more (`intake/unread`, `intake/oldest_s`), and the anonymous / resident
  memory of the serve, the frontend, journald and dockerd on every host (`proc/NAME/anon_gib`).
- **Alerts**: frontend intake jammed (a request unread for `--intake-stall-s`, default 60 s: a stalled upload holds
  the request-reading turn; `/healthz` stays ok and the engine idle while every client times out); service
  unreachable or unhealthy; a host with no samples; ring port not ACTIVE or a peer not
  answering ping (carrier up with ARP failing shows up here); Wi-Fi down; a rank container not running; a
  `mirage-*` user unit restarting or failed; MemAvailable under the 16 GiB floor (warning under 16.25 GiB); GPU,
  thermal zone and NVMe temperature thresholds (`--gpu-temp-warn` etc.); GPU clock event reasons; RDMA error
  counters increasing; disk under 10 % free.

Storage: raw samples for 2 days, 1-minute avg/min/max for 45 days, 15-minute for 2 years, requests for 1 year
(about 100 MB per two days of raw samples for four hosts).

## Footprint

Measured on spark-2a59: `probe.py` ≈ 27 MB RSS, each `nvidia-smi` call ≈ 21 MB for 20 ms; the collector ≈ 47 MB;
the journal reader peaks ≈ 68 MB while catching up, then follows. Run the collector on a host with headroom
(not rank 0, which sits ≈ 0.4 GiB above its floor); rank 0 then carries only its probe and the journal reader.

## Run

Development, from any machine with ssh to the hosts (data in a scratch file, nothing installed):

    python3 runtime/experiments/deepseek_v41/tp4/monitor/collector.py \
        --cluster runtime/experiments/deepseek_v41/tp4/ops/cluster.ours.json \
        --db /path/to/scratch/monitor.db --listen 127.0.0.1:18980 --local-host none

Production, as a systemd user unit on one hub host (here spark-33bb):

    runtime/experiments/deepseek_v41/tp4/monitor/install.sh install \
        runtime/experiments/deepseek_v41/tp4/ops/cluster.ours.json spark-33bb

`install` copies the files to `~/mirage-monitor` (with `ops/backends.ours.json` as `backends.json`), adds the hub's
ssh key to the other hosts and their host keys to the hub, writes `mirage-monitor.service` (Nice 10, MemoryMax 300M,
data in `/data/mirage/monitor`) and prints the URL: `http://<hub Tailscale address>:18980`. `update` re-copies and
restarts, `status` summarizes, `remove` stops and removes the unit (the database stays), `enable-switch` /
`disable-switch` create / delete the control token (Switching).

## API

`/api/latest` (current state + alerts), `/api/series?names=PATTERN,...&from=&to=` (`*` matches one path segment,
e.g. `*/gpu/temp_c`; `/api/names` lists all series), `/api/requests?from=&to=&step=` (buckets + summary),
`/api/requests/recent?limit=N`, `/api/tokens?since=TS,TS,..&who=user|all` (requests and prompt / cached / generated
token sums by model, one window per start; `user` = sampled client requests, harness and gate runs are greedy).
`/api/backend` (backends, which runs, the current or last switch with its log, recent switches, whether switching is
allowed), `POST /api/backend/switch` (above).
Times are UTC epoch seconds; the page shows them in the browser's time zone. `collector.py --no-collect` serves an
existing database without probing, following the journal or polling (for reviewing a copy; no switching).
