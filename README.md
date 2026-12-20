# GPU-Watchdog

A production-shaped **GPU observability, predictive SRE alerting, and FinOps cost-anomaly platform** built around **NVIDIA DCGM Exporter**, **Prometheus** (with `promtool` unit tests), **Alertmanager**, **auto-provisioned Grafana**, and **Kubernetes manifests** — paired with a local **`.venv` NVML verification harness** (Windows & Linux, no Docker required).

Deliberately injects GPU failure patterns—**compute saturation**, **CPU/data-loading idle waste**, and **gradual VRAM leaks**—to verify alert lifecycles (`INACTIVE -> PENDING -> FIRING -> RESOLVED`), per-PID process attribution, automated incident diagnostic bundles, and Alertmanager routing end-to-end.

## Architecture

```mermaid
flowchart LR
    SIM["GPU Workload Simulator<br/>(PyTorch CUDA / Native CUDA Driver API)"] -->|"CUDA kernels &<br/>VRAM allocations"| GPU["NVIDIA GPU"]
    GPU -->|"NVML / DCGM<br/>telemetry + PIDs"| EXP["DCGM Exporter (:9400 /metrics)<br/>Docker / K8s DaemonSet / NVML Compat"]
    EXP -->|"Scrape every 5-15s"| PROM["Prometheus (:9090)<br/>5 Rules + promtool Unit Tests"]
    PROM -->|"Routing & Inhibit Rules"| AM["Alertmanager (:9093)<br/>Webhook / Slack / PagerDuty"]
    AM -->|"POST /api/v1/webhooks/alertmanager"| INC["Incident Bundles & Triage API<br/>(artifacts/incidents/*.json)"]
    PROM -->|"PromQL"| GRAF["Grafana (:3000) / FastAPI UI (:8085)"]
```

## Repository Structure

```text
gpu-watchdog/
├── docker-compose.yml                        # DCGM, Prometheus, Alertmanager, Grafana, Simulator
├── alertmanager/
│   └── alertmanager.yml                      # Severity/category routing + OOM inhibit rules
├── prometheus/
│   ├── prometheus.yml                        # Scrape & Alertmanager config
│   ├── alerts.yml                            # 5 SRE/FinOps rules (predictive OOM, anti-flap, meta)
│   └── alerts_test.yml                       # Official `promtool test rules` unit tests
├── grafana/
│   ├── provisioning/                         # Auto-provisioned Prometheus datasource & dashboard
│   └── dashboards/gpu-watchdog-overview.json # Pre-built VRAM, SM Util, Thermal & Power dashboard
├── k8s/
│   ├── dcgm-exporter-daemonset.yaml          # Namespace, DaemonSet, Service (nvidia runtimeClass)
│   ├── servicemonitor.yaml                   # Prometheus Operator ServiceMonitor
│   ├── prometheusrule.yaml                   # PrometheusRule CRD (CI-tested for parity w/ alerts.yml)
│   ├── simulator-job.yaml                    # GPU chaos/leak verification Job
│   └── README.md                             # Cluster deployment notes
├── exporter/
│   └── dcgm_compat_exporter.py               # NVML/nvidia-smi DCGM-compatible /metrics + per-PID gauge
├── watchdog/
│   ├── telemetry.py                          # NVML -> nvidia-smi -> mock + per-PID attribution
│   ├── alert_engine.py                       # Local .venv harness evaluating alerts.yml (avg_over_time, predict_linear)
│   ├── incidents.py                          # Automated JSON incident diagnostic bundle capture
│   ├── server.py                             # FastAPI dashboard, APIs & Alertmanager webhook receiver
│   ├── report.py                             # JSONL session recorder & Proof-of-Work PNG generator
│   └── cli.py                                # Unified CLI (`up`, `simulate`, `demo`, `report`)
├── simulator/
│   ├── Dockerfile                            # PyTorch/CUDA container
│   └── stress_scenarios.py                   # PyTorch CUDA + native CUDA Driver API fallback
├── docs/
│   ├── RUNBOOKS.md                           # Actionable on-call triage runbooks for every alert
│   └── screenshots/gpu_watchdog_telemetry.png
├── tests/                                    # Pytest unit/integration & K8s parity suite
├── .github/workflows/ci.yml                  # ruff, pytest, promtool, amtool, K8s YAML, docker build
├── pyproject.toml
└── requirements.txt
```

## SRE & FinOps Alerting Rules (`prometheus/alerts.yml`)

Every rule is mirrored in [k8s/prometheusrule.yaml](k8s/prometheusrule.yaml) (parity-enforced in pytest), linked to [docs/RUNBOOKS.md](docs/RUNBOOKS.md), and unit-tested with `promtool test rules` in [prometheus/alerts_test.yml](prometheus/alerts_test.yml):

| Alert | PromQL Expression | For | Severity | Category |
| :--- | :--- | :--- | :--- | :--- |
| `GPUHighVRAMUsage` | `(DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)) * 100 > 85` | `30s` | `critical` | `oom` |
| `GPUVRAMLeakPredictedOOM` | `predict_linear(DCGM_FI_DEV_FB_USED[5m], 600) > (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE) and deriv(DCGM_FI_DEV_FB_USED[5m]) > 0` | `1m` | `warning` | `oom` |
| `GPUThermalThrottlingRisk` | `DCGM_FI_DEV_GPU_TEMP > 80` | `1m` | `warning` | `thermal` |
| `GPUIdleCostWaste` | `avg_over_time(DCGM_FI_DEV_GPU_UTIL[2m]) < 15 and avg_over_time(DCGM_FI_DEV_FB_USED[2m]) > 500` | `2m` | `warning` | `finops` |
| `DCGMExporterDown` | `up{job="dcgm-exporter"} == 0` | `30s` | `critical` | `availability` |

- **Predictive OOM:** Warns 10 minutes before exhaustion using `predict_linear` + positive `deriv`, and is **inhibited by Alertmanager** once critical `GPUHighVRAMUsage` fires on the same GPU.
- **Anti-flap FinOps detection:** Uses `avg_over_time(...[2m])` so brief desktop/UI spikes do not reset the `for: 2m` timer (a real issue discovered during RTX 5060 testing).

## Quickstart 1: Production Stack (Docker Compose / Kubernetes)

**Docker Compose (Linux / WSL2 + NVIDIA Container Toolkit):**
```bash
docker compose up -d
```
- **DCGM Exporter:** `http://localhost:9400/metrics`
- **Prometheus & Alerts:** `http://localhost:9090/targets` and `http://localhost:9090/alerts`
- **Alertmanager:** `http://localhost:9093` (routes to `POST /api/v1/webhooks/alertmanager`)
- **Auto-Provisioned Grafana:** `http://localhost:3000` (`admin` / `admin`)

**Trigger containerised workload scenarios:**
```bash
docker compose run --rm simulator --mode compute --duration 180
docker compose run --rm simulator --mode bottleneck --duration 180
docker compose run --rm simulator --mode leak --duration 180
```

**Kubernetes (Prometheus Operator / NVIDIA GPU Operator):** see [k8s/README.md](k8s/README.md).

## Quickstart 2: Local `.venv` Verification Harness (Windows & Linux)

> **Design note:** Prometheus + Alertmanager is the production alerting engine. `watchdog/alert_engine.py` is a lightweight local harness for verifying `prometheus/alerts.yml` rules, per-PID NVML attribution, and incident bundle capture in `.venv` without Docker.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# Start DCGM-compatible /metrics (:9400) + Dashboard & Webhook Receiver (:8085)
.venv/Scripts/python.exe -m watchdog up

# Run an end-to-end hardware verification suite & regenerate telemetry PNG
.venv/Scripts/python.exe -m watchdog demo
```

## Testing & CI Validation

```bash
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m pytest -v --cov=watchdog --cov=exporter
```
CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs:
1. `ruff check .` + `pytest` (including `prometheus/alerts.yml` ↔ `k8s/prometheusrule.yaml` parity checks)
2. **`promtool check config`**, **`promtool check rules`**, and **`promtool test rules prometheus/alerts_test.yml`**
3. **`amtool check-config alertmanager/alertmanager.yml`**
4. Grafana JSON, Docker Compose, and Kubernetes YAML manifest validation
5. **`docker build ./simulator`** container build check

## Verified Hardware Run (NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB)

- **Compute saturation (`compute`):** Sustained **100.0% SM util**, **50 W** power draw, and **62 °C** GPU temperature.
- **CPU/I/O bottleneck (`bottleneck`):** Held **1.00 GiB** allocated VRAM at `<15%` SM util (**203.3 s** idle waste, **\$0.0847** at \$1.50/hr); live NVML attribution identified compute process **`pid=19964` (`python.exe`)** via `gpu_watchdog_process_vram_mib`. *(Note: Windows WDDM reports `NVML_VALUE_NOT_AVAILABLE` for per-process byte totals, which the collector safely normalizes to `0.0`; Linux/Tesla/A100 drivers report exact per-PID MiB.)*
- **Gradual VRAM leak (`leak`):** Leaked chunks up to **89.03%** NVML VRAM without crashing, firing **`GPUHighVRAMUsage`** (`INACTIVE -> PENDING -> FIRING -> RESOLVED`) and capturing structured incident JSON bundles.

![GPU-Watchdog Telemetry & Alert Verification](docs/screenshots/gpu_watchdog_telemetry.png)

## Resume-Ready Bullet Points

- Built **GPU-Watchdog**, an end-to-end GPU observability and FinOps alerting stack (DCGM Exporter, Prometheus, Alertmanager, auto-provisioned Grafana, Kubernetes `DaemonSet`/`ServiceMonitor`/`PrometheusRule`) detecting VRAM leaks, thermal throttling, exporter downtime, and idle-GPU cost waste.
- Engineered **predictive `predict_linear` OOM alerting** (10-minute horizon), anti-flap `avg_over_time` idle detection, Alertmanager inhibition/routing rules, and **on-call runbooks**, verified with official **`promtool test rules`** and **`amtool check-config`** in GitHub Actions CI.
- Implemented **per-PID NVML process attribution** (`gpu_watchdog_process_vram_mib`) and automated JSON incident diagnostic bundles, plus a zero-Docker local CUDA/NVML harness tested on an **RTX 5060 Laptop GPU** (100% SM saturation, 89.0% VRAM leak triggering `GPUHighVRAMUsage`, 203s idle-waste detection).
