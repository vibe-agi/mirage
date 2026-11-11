# Mirage monitor

A web dashboard for the cluster's machines and the serving stack, with trend charts from 10-second samples up
to a year back. Three files do the work, plus the bundled chart library (uPlot 1.6.30, MIT, in `static/`, so the
page needs no internet access):

| File | Role |
| --- | --- |
| `probe.py` | One JSON sample per interval from a host: GPU (temperature, power, SM clock, utilization, clock event reasons), every thermal zone, NVMe / NIC / Wi-Fi chip temperatures, CPU load / utilization / clocks, MemAvailable, disks, RDMA port state + data / error / congestion counters, Wi-Fi signal and bitrate, a 1-packet ping to each ring peer, the `mirage-*` containers and user units. Standard library, nothing installed on the host. |
| `collector.py` | Streams `probe.py` from every host over one ssh session each, follows the service journal on rank 0, polls `/healthz`, stores everything in SQLite and serves the dashboard and a JSON API. |
| `index.html` | The dashboard: alerts, service KPIs and cache banks, per-machine cards, service and machine trend charts, recent requests. Light and dark, works on a phone. |

Hosts, ring peers, the unit and the container names all come from the cluster file (`ops/cluster.ours.json`).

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

`install` copies the files to `~/mirage-monitor`, adds the hub's ssh key to the other hosts and their host keys to
the hub, writes `mirage-monitor.service` (Nice 10, MemoryMax 300M, data in `/data/mirage/monitor`) and prints the
URL: `http://<hub Tailscale address>:18980`. `update` re-copies and restarts, `status` summarizes, `remove` stops
and removes the unit (the database stays).

## API

`/api/latest` (current state + alerts), `/api/series?names=PATTERN,...&from=&to=` (`*` matches one path segment,
e.g. `*/gpu/temp_c`; `/api/names` lists all series), `/api/requests?from=&to=&step=` (buckets + summary),
`/api/requests/recent?limit=N`, `/api/tokens?since=TS,TS,..&who=user|all` (requests and prompt / cached / generated
token sums by model, one window per start; `user` = sampled client requests, harness and gate runs are greedy).
Times are UTC epoch seconds; the page shows them in the browser's time zone. `collector.py --no-collect` serves an
existing database without probing, following the journal or polling (for reviewing a copy).
