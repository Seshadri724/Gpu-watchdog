"""Automated SRE incident diagnostic bundle capture with per-PID attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from watchdog.telemetry import GPUMetricsSnapshot

_RUNBOOK_ACTIONS = {
    "GPUHighVRAMUsage": (
        "Inspect top GPU PIDs below, check for unfreed tensors/KV-cache growth, "
        "and consider draining or restarting the offending workload before CUDA OOM."
    ),
    "GPUVRAMLeakPredictedOOM": (
        "Positive VRAM slope projects OOM within 10 minutes. Capture a memory snapshot "
        "(torch.cuda.memory_summary / profiler) and inspect the top allocating PID."
    ),
    "GPUThermalThrottlingRisk": (
        "Sustained temperature >80°C. Verify cooling/airflow, fan curve, power limit "
        "(`nvidia-smi -pl`), and whether multiple heavy jobs share the GPU."
    ),
    "GPUIdleCostWaste": (
        "GPU holds >500 MiB VRAM with <15% average SM util over 2m. Inspect the top PID "
        "for CPU/data-loader stalls, deadlocked DDP ranks, or abandoned notebooks."
    ),
    "DCGMExporterDown": (
        "DCGM Exporter scrape target is unreachable. Check pod/container logs, NVIDIA "
        "Container Toolkit runtime, and port :9400 connectivity."
    ),
}


class IncidentBundleWriter:
    """Writes structured JSON incident bundles when alerts transition to firing."""

    def __init__(self, output_dir: str | Path = "artifacts/incidents") -> None:
        self.output_dir = Path(output_dir)
        self.recent: list[dict[str, Any]] = []

    def capture(
        self,
        *,
        alert_name: str,
        severity: str,
        value: float,
        summary: str,
        description: str,
        runbook_url: str,
        snapshot: GPUMetricsSnapshot,
        recent_history: list[dict[str, Any]],
        timestamp: float,
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "alert_name": alert_name,
            "severity": severity,
            "timestamp": timestamp,
            "gpu_index": snapshot.gpu_index,
            "gpu_name": snapshot.name,
            "hostname": snapshot.hostname,
            "value": round(value, 2),
            "summary": summary,
            "description": description,
            "runbook_url": runbook_url,
            "recommended_action": _RUNBOOK_ACTIONS.get(
                alert_name, "Inspect GPU telemetry and top consuming PIDs."
            ),
            "top_processes": snapshot.top_processes(limit=5),
            "telemetry_snapshot": snapshot.to_dict(),
            "recent_history_tail": recent_history[-10:],
        }
        filename = f"{alert_name}_gpu{snapshot.gpu_index}_{int(timestamp)}.json"
        out_path = self.output_dir / filename
        out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        self.recent.append({"file": str(out_path), **bundle})
        if len(self.recent) > 50:
            self.recent = self.recent[-50:]
        return out_path
