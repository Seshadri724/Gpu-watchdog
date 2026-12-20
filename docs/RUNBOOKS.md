# GPU-Watchdog On-Call Runbooks

Actionable SRE runbooks referenced by `runbook_url` in `prometheus/alerts.yml` and `k8s/prometheusrule.yaml`.

---

## GPUHighVRAMUsage
- **Severity:** `critical` | **Category:** `oom` | **Threshold:** `>85%` VRAM for `30s`
- **Impact:** Imminent CUDA OOM killing active training or inference pods.
- **Triage Steps:**
  1. Check the captured incident JSON bundle (`artifacts/incidents/` or `GET /api/v1/incidents`) for `top_processes`.
  2. On bare-metal / node shell: `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`.
  3. On Kubernetes: match `exported_pod` / `exported_namespace` labels from DCGM Exporter.
  4. Check for unfreed PyTorch tensors, unbounded KV-cache growth, or co-scheduled workloads.
- **Mitigation:** Drain or gracefully checkpoint/restart the offending job before OOM kills sibling processes.

---

## GPUVRAMLeakPredictedOOM
- **Severity:** `warning` | **Category:** `oom` | **Threshold:** `predict_linear(DCGM_FI_DEV_FB_USED[5m], 600) > total` and `deriv > 0` for `1m`
- **Impact:** Current growth slope projects full VRAM exhaustion within 10 minutes.
- **Triage Steps:**
  1. Confirm monotonic VRAM climb in Grafana (**VRAM Usage % Over Time**).
  2. Compare against batch size changes, recent deploys, or dataloader tensor retention.
  3. Capture a PyTorch CUDA memory snapshot (`torch.cuda.memory_summary()`) if application-level access exists.
- **Mitigation:** Trigger checkpointing, roll back the leaking revision, or schedule a controlled pod restart.

---

## GPUThermalThrottlingRisk
- **Severity:** `warning` | **Category:** `thermal` | **Threshold:** `>80°C` for `1m`
- **Impact:** Clock throttling reduces training throughput and accelerates hardware wear.
- **Triage Steps:**
  1. Inspect temperature, power draw, and SM clock drops: `nvidia-smi -q -d TEMPERATURE,POWER,CLOCK,PERFORMANCE`.
  2. Check host fan speeds, chassis airflow, and ambient rack temperature.
- **Mitigation:** Verify cooling/ducting; temporarily cap power limit (`nvidia-smi -pl <watts>`) or migrate critical jobs off the hot node.

---

## GPUIdleCostWaste
- **Severity:** `warning` | **Category:** `finops` | **Threshold:** `avg_over_time(util[2m]) < 15%` and `avg_over_time(vram_used[2m]) > 500 MiB` for `2m`
- **Impact:** Expensive GPU capacity is reserved and billed while performing minimal compute.
- **Triage Steps:**
  1. Identify the owning PID/pod via `top_processes` in `/api/v1/incidents` or `gpu_watchdog_process_vram_mib`.
  2. Distinguish between:
     - **CPU / Data-loader bottleneck** (`num_workers`, slow storage I/O, unpinned memory)
     - **Distributed deadlock** (NCCL hang across ranks)
     - **Abandoned interactive session** (idle Jupyter/VS Code kernel holding VRAM)
- **Mitigation:** Increase dataloader parallelism / prefetching, abort deadlocked jobs, or terminate idle notebooks.

---

## DCGMExporterDown
- **Severity:** `critical` | **Category:** `availability` | **Threshold:** `up{job="dcgm-exporter"} == 0` for `30s`
- **Impact:** Blind spot in GPU observability; OOM, thermal, and FinOps alerts will not fire.
- **Triage Steps:**
  1. Check container/pod status: `docker ps -a | grep dcgm` or `kubectl -n gpu-observability get pods -l app.kubernetes.io/name=dcgm-exporter`.
  2. Verify driver health (`nvidia-smi`) and container runtime (`SYS_ADMIN` capability / NVIDIA Container Toolkit).
  3. Test scrape endpoint directly: `curl -sf http://<host>:9400/metrics | head`.
- **Mitigation:** Restart the exporter pod/container and verify target returns to `UP` in Prometheus `/targets`.
