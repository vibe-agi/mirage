# Mirage monitor

A web dashboard for the cluster's machines and the serving stack, with trend charts from 10-second samples up
to a year back. Three files do the work, plus the bundled chart library (uPlot 1.6.30, MIT, in `static/`, so the
page needs no internet access):

| File | Role |
| --- | --- |
| `probe.py` | One JSON sample per interval from a host: GPU (temperature, power, SM clock, utilization, clock event reasons), every thermal zone, NVMe / NIC / Wi-Fi chip temperatures, CPU load / utilization / clocks, MemAvailable, disks, RDMA port state + data / error / congestion counters, Wi-Fi signal and bitrate, a 1-packet ping to each ring peer, the `mirage-*` containers and user units. Standard library, nothing installed on the host. |
| `collector.py` | Streams `probe.py` from every host over one ssh session each, follows the DeepSeek service journal on rank 0, polls the serving model's `/healthz` (and `/metrics`), stores everything in SQLite and serves the dashboard and a JSON API. |
| `index.html` | The dashboard: alerts, service KPIs and cache banks, per-machine cards, service and machine trend charts, recent requests. Light and dark, works on a phone. |

Hosts, ring peers, the unit and the container names all come from the cluster file (`ops/cluster.ours.json`); the
models come from `ops/backends.ours.json` (below).

## Models

The four machines serve one model at a time, and Mirage serves every one of them: DeepSeek on the Mirage TP4
deployment, RED-SNOW on the native Mirage GLM engine. Each answers on the cluster's frontend address (rank 0, port
18971) and needs most of every machine's memory. `ops/backends.ours.json` (`mirage.backends.v1`; the API and the file
call the entries backends) names them. `install.sh` copies it next to the collector as `backends.json`; without it the
monitor knows DeepSeek only.

| id | Model | Kind | Processes | Health | Memory floor |
| --- | --- | --- | --- | --- | --- |
| `mirage` | DeepSeek V4.1 Flash (DeepSeek-V4.1-Flash-1017), Mirage TP4 engine | `mirage` | containers `mirage-NAME-r0..3` + user unit `mirage-NAME.service` on rank 0 (cluster file) | `/healthz` JSON `"status":"ok"` | 16 GiB (Rule H) |
| `mirage-glm` | RED-SNOW 5.3 Flash · FP8: full precision (the checkpoint's FP8 experts) | `containers` | containers `glm-srv-r0..3` (made by `glm_service.sh create fp8`) | `/healthz` readiness (200; 503 while loading) | 4 GiB |
| `mirage-glm-nvfp4` | RED-SNOW 5.3 Flash · NVFP4: faster decode, slightly lower precision (experts requantized to 4-bit NVFP4 at load) | `containers` | containers `glm4-srv-r0..3` (made by `glm_service.sh create nvfp4`) | as FP8 | 4 GiB |
| `mirage-glm-lc` | RED-SNOW 5.3 Flash · 1M context: FP8 with a 1,048,576-token context, one request at a time (long documents) | `containers` | containers `glm-lc-r0..3` (made by `PFX=glm-lc CTX=1048576 SLOTS=1 REL=/home/null/glm-native/release-lc` + the FP8 entry's fast-prefill switches `glm_service.sh create fp8`) | as FP8 | 4 GiB |

`mirage-glm-lc` is the FP8 entry's model, precision, engine (412fcb7b, glm/prefill2 9091452) and settings, its
fast-prefill switches included, with a 1,048,576-token context instead of 131,072 and a release dir of its own
(roadmap #5): its 18.6 GB of position caches per machine leave room for one sequence only, a full window takes
~45 min to prefill (measured 2026-11-20: 43-45 min for 1.04M tokens) and decodes at ~40 tok/s at full depth (measured: 41 greedy, 69 sampled), so it is for long documents, picked deliberately; the other entries keep their context. RED-SNOW's two other entries are one model in two precisions to pick between: NVFP4 decodes faster (2026-11-16, streamed
through the front: 78.3 vs 69.7 tok/s), FP8 keeps the checkpoint's precision (top-1 agreement with the reference
outputs 98.9 % vs 97.6 % for NVFP4). Both run the native GLM engine (`runtime/experiments/glm53_flash/engine`, local
branch `glm/native`) with its DFlash2 drafter, greedy, with the settings `glm_service.sh` gave their containers when
it created them (cutoff 0.35 for FP8, 0.25 for NVFP4; grouped-MoE prefill on FP8 only). A switch only docker-stops
and docker-starts the containers, so a changed setting needs `glm_service.sh create fp8|nvfp4` first.

Kinds: `mirage` = this cluster's Mirage deployment (unit and containers from the cluster file); `containers` = a stack
of rank containers named by a `{rank}` template, with a status-only `/healthz` and Prometheus counters at `/metrics`.
The GLM front (`glm_front.py`) exports those counters under sglang's metric names (`sglang:num_requests_total`, ...),
which the monitor reads; `sglang`, the kind's former name, still loads as `containers`. The GLM stack still needs
sglang's container image: its containers run `red-snow-sglang:v0.5.23-gb10-f07b6da`, and `glm_front.py` imports
sglang's `Tool`, `FunctionCallParser` and `ReasoningParser`. The SGLang server itself (containers
`red-snow-fp8-rank0..3`) is no longer a choice: the monitor neither shows nor stops those containers (they are kept,
stopped, on the hosts).

The active model is the one whose containers or unit the hosts' `docker ps` / user units show running; "none" and
"conflict" (more than one) are alerts. The memory-floor alerts, the container alerts and the health check follow it.
For a `containers` model the monitor reads `/metrics` (open, no API key): running and queued requests, the KV cache
use and speculative accept length where the server exports them (the GLM front does not), and the per-model
request / prompt / cached / generated counters. Their increases per poll go to the `token_counts` table and feed the
token consumption tables like DeepSeek's request lines do, counted from when the monitor first read them. There are no
per-request rows, so the per-request charts and the recent-requests table stay DeepSeek-only.

## Switching

The dashboard's Model section switches the serving model: **Switch to …**, then confirm. A switch interrupts the
service on every machine. The dashboard is for local use (the hub's Tailscale address), so there is no secret; the
collector's `--no-switch` makes it read-only.
`POST /api/backend/switch` `{"to": ID, "force": false}` with `Content-Type: application/json` and the header
`X-Monitor-Switch: 1` does the same. The page sends both from its own origin; the server answers no CORS preflight,
so a page on another site cannot.

One switch at a time, in the collector:

1. **preflight**: every target container exists (Mirage: its unit is installed). Nothing stops otherwise.
2. **stop**: every model with anything running. Mirage (DeepSeek): `systemctl --user stop UNIT`, then `docker stop
   -t 30` its containers (as `tp4.sh stop`). A `containers` model: `docker stop -t 60` its containers. The containers
   are kept; restart policies don't bring a stopped container back. Then everything must be stopped and port 18971
   free.
3. **free**: drop the page cache on every host (`sudo -n`, else a privileged container of the cluster image). Then
   wait until every MemAvailable is above 64 GiB (`--switch-min-free-gib`).
4. **start**. Mirage (DeepSeek): `docker update --restart=unless-stopped` + `docker start` r3, r2, r1, then
   `systemctl --user reset-failed` + `start` the unit (OPERATIONS.md Persistence; `autoresearch/redeploy.sh`
   start_group). A `containers` model: `docker start` all four, with the mounts and arguments they were created with.
5. **wait** for the health check: DeepSeek up to 20 min, RED-SNOW 10 min (`start_timeout_s`; it is healthy about 30 s
   after the start; whole switches took 40-60 s on 2026-11-16 and 17). It fails early when the unit failed or a
   started container stayed exited. A host that does not answer a query (ssh down, timeout) is retried and then
   reported. It never counts as a stopped container, and while waiting it does not end the start.

If anything fails after preflight, the target is stopped again and the model that was serving is started and
waited for. The outcome is `failed; rolled back to ID`, or `failed; rollback failed` (then the machines need a look).
Each switch is logged (dashboard and `backend_events`) with its duration; the page shows the last one as the
expected downtime. The state is saved after every step. If the monitor restarts during a switch, the switch shows
**interrupted** and is not resumed; every step is idempotent, so switching again finishes the job. The switch refuses
while requests are in flight unless forced (the page asks).

`collector.py --cluster C --backends B --plan TO [--plan-from FROM]` prints every per-host command of a switch,
simulated (no host contacted). `--check` runs a switch's read-only queries now, through the same runner a switch uses:
every model's container states, the unit, the frontend port, MemAvailable and `sudo -n`. Run it on the hub after
an install; there the hub's own commands run without ssh.

Clients (`served_model` in the file): DeepSeek and RED-SNOW use **different API keys and model names** (DeepSeek:
`frontend.api_key_file` in the cluster file, model `deepseek-v4.1-flash`; RED-SNOW: `red-snow-fp8-deploy/api-key`,
model `red-snow-5.3-flash-fp8`), so a client changes both after a switch between them. RED-SNOW's FP8 and NVFP4 serve
the same model id with the same key: switching between the two precisions needs no client change (the page's
confirmation says which case applies).

After a reboot: the GLM containers have no restart policy, so RED-SNOW stays down until a switch starts it. Mirage's
followers come back by their restart policy, but its unit is currently disabled, so rank 0 and the frontend stay down
until the unit is started (a switch does that).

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
restarts, `status` summarizes, `remove` stops and removes the unit (the database stays).

## API

`/api/latest` (current state + alerts), `/api/series?names=PATTERN,...&from=&to=` (`*` matches one path segment,
e.g. `*/gpu/temp_c`; `/api/names` lists all series), `/api/requests?from=&to=&step=` (buckets + summary),
`/api/requests/recent?limit=N`, `/api/tokens?since=TS,TS,..&who=user|all` (requests and prompt / cached / generated
token sums by model, one window per start; `user` = sampled client requests, harness and gate runs are greedy).
`/api/backend` (the models as `backends`, which runs, the current or last switch with its log, recent switches,
whether switching is allowed), `POST /api/backend/switch` (above; an unknown id such as the former `sglang` answers
400).
Times are UTC epoch seconds; the page shows them in the browser's time zone. `collector.py --no-collect` serves an
existing database without probing, following the journal or polling (for reviewing a copy; no switching).
