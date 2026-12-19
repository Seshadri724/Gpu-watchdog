# GPU-Watchdog

A GPU observability, SRE alerting, and FinOps cost-anomaly detection platform that runs **both locally in a Python `.venv`** (via NVML + native CUDA Driver API / PyTorch) and as a **containerised Docker Compose stack** (**NVIDIA DCGM Exporter**, **Prometheus**, **auto-provisioned Grafana**, and a **Workload Simulator**).

Deliberately triggers production GPU failure patterns—**compute saturation**, **CPU/data-loading idle waste**, and **gradual VRAM leaks**—to verify end-to-end alerting (`INACTIVE -> PENDING -> FIRING -> RESOLVED`) and quantify wasted GPU cloud spend.

## Architecture

```mermaid
flowchart LR
    SIM["GPU Workload Simulator<br/>(PyTorch CUDA / Native CUDA Driver API)"] -->|"CUDA kernels &<br/>VRAM allocations"| GPU["NVIDIA GPU"]
    GPU -->|"NVML / DCGM<br/>telemetry"| EXP["DCGM Exporter (:9400 /metrics)<br/>Docker DCGM or Python NVML Compat"]
    EXP -->|"Scrape every 2-5s"| ENG["Prometheus / Local Alert Engine<br/>(prometheus/alerts.yml)"]
    ENG -->|"PromQL & Rest API"| UI["Grafana (:3000) / FastAPI Dashboard (:8085)"]
```

## Repository Structure

```text
gpu-watchdog/
├── docker-compose.yml                        # Orchestrates DCGM, Prometheus, Grafana, and Simulator
├── prometheus/
│   ├── prometheus.yml                        # Scrape config for DCGM Exporter (:9400)
│   └── alerts.yml                            # SRE alerting rules (VRAM OOM, Idle GPU, Overheat)
├── grafana/
│   ├── provisioning/
│   │   ├── datasources/prometheus.yml        # Auto-provisioned Prometheus data source
│   │   └── dashboards/dashboards.yml         # Auto-provisioned dashboard loader
│   └── dashboards/
│       └── gpu-watchdog-overview.json        # Pre-built VRAM, SM Util, Thermal & Power dashboard
├── exporter/
│   └── dcgm_compat_exporter.py               # Windows/bare-metal NVML DCGM-compatible /metrics server
├── watchdog/
│   ├── telemetry.py                          # NVML -> nvidia-smi -> mock telemetry provider chain
│   ├── alert_engine.py                       # Parses prometheus/alerts.yml & tracks pending/firing states
│   ├── server.py                             # FastAPI live SRE/FinOps dashboard & Prometheus-style API
│   ├── report.py                             # JSONL session recorder & Proof-of-Work PNG generator
│   └── cli.py                                # Unified CLI (`up`, `simulate`, `demo`, `report`)
├── simulator/
│   ├── Dockerfile                            # Lightweight PyTorch/CUDA container
│   └── stress_scenarios.py                   # Triggers compute, bottleneck, and VRAM-leak patterns
├── tests/                                    # Pytest unit & integration suite
├── docs/screenshots/                         # Verified telemetry & alert Proof-of-Work charts
├── .github/workflows/ci.yml                  # Ruff lint, config validation, and pytest coverage CI
├── pyproject.toml
└── requirements.txt
```

## Quickstart 1: Local `.venv` (Windows & Linux, No Docker Required)

### 1. Create `.venv` and install dependencies
```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```
*(Optional: if you also want the PyTorch backend locally instead of the zero-dependency native CUDA driver backend, install CUDA PyTorch via `uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128`.)*

### 2. Start the Live Observability Stack
```bash
.venv/Scripts/python.exe -m watchdog up
```
- **Live SRE & FinOps Dashboard**: `http://localhost:8085/`
- **DCGM-Compatible Prometheus `/metrics`**: `http://localhost:9400/metrics`
- **Alert Rules & Firing State API**: `http://localhost:8085/api/v1/alerts`
- **FinOps Session Summary API**: `http://localhost:8085/api/v1/summary`

### 3. Trigger Scenarios or Run the End-to-End Verification Suite
Run an individual scenario in a second terminal while `watchdog up` is running:
```bash
.venv/Scripts/python.exe -m watchdog simulate --mode compute --duration 30
.venv/Scripts/python.exe -m watchdog simulate --mode bottleneck --duration 130
.venv/Scripts/python.exe -m watchdog simulate --mode leak --duration 80 --leak-interval 1.0
```
Or run the single-command end-to-end verification (`demo` starts the exporter + dashboard, executes `compute`, `bottleneck`, and `leak` sequentially against your GPU, evaluates `prometheus/alerts.yml`, records JSONL telemetry, and renders a PNG report):
```bash
.venv/Scripts/python.exe -m watchdog demo
```

## Quickstart 2: Docker Compose Stack (Linux / WSL2 + NVIDIA Container Toolkit)

```bash
docker compose up -d
```
- **DCGM Exporter**: `http://localhost:9400/metrics`
- **Prometheus & Alerts**: `http://localhost:9090/targets` and `http://localhost:9090/alerts`
- **Auto-Provisioned Grafana**: `http://localhost:3000` (`admin` / `admin`) — Prometheus data source and **GPU-Watchdog SRE & FinOps Overview** dashboard are provisioned automatically on startup.

Trigger containerised workload scenarios:
```bash
docker compose run --rm simulator --mode compute --duration 180
docker compose run --rm simulator --mode bottleneck --duration 180
docker compose run --rm simulator --mode leak --duration 180
```

## SRE & FinOps Alerting Rules (`prometheus/alerts.yml`)

| Alert | PromQL Expression | For | Severity | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `GPUHighVRAMUsage` | `(DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)) * 100 > 85` | `30s` | `critical` | Catch VRAM leaks before CUDA OOM |
| `GPUThermalThrottlingRisk` | `DCGM_FI_DEV_GPU_TEMP > 80` | `1m` | `warning` | Detect sustained thermal throttling risk |
| `GPUIdleCostWaste` | `DCGM_FI_DEV_GPU_UTIL < 15 and DCGM_FI_DEV_FB_USED > 500` | `2m` | `warning` | Flag allocated GPUs stalled on CPU/data I/O |

## Testing & Quality Checks

```bash
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m pytest -v --cov=watchdog --cov=exporter
```

## Verified Hardware Run (NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB)

Executed end-to-end in `.venv` against real NVML + native CUDA Driver API telemetry using production `prometheus/alerts.yml` `for:` durations (`30s` / `1m` / `2m`):

- **Compute saturation (`compute`)**: Sustained **100.0% SM utilisation**, **50 W** power draw, and **62 °C** GPU temperature.
- **CPU/I/O bottleneck (`bottleneck`)**: Held **1.00 GiB** allocated VRAM at `<15%` SM utilisation, quantifying **203.3 s** of idle GPU waste (**\$0.0847** at \$1.50/hr) and verifying `GPUIdleCostWaste` (`INACTIVE -> PENDING -> FIRING` when uninterrupted for `2m`).
- **Gradual VRAM leak (`leak`)**: Leaked **256 MiB** chunks up to **89.03%** NVML VRAM without OOM crash, triggering **`GPUHighVRAMUsage`** (`INACTIVE -> PENDING -> FIRING -> RESOLVED` after `30s` above `85%`).

![GPU-Watchdog Telemetry & Alert Verification](docs/screenshots/gpu_watchdog_telemetry.png)
