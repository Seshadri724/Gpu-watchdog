"""Session telemetry recorder and Proof-of-Work PNG report generator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


@dataclass
class SessionRecorder:
    """Appends GPU telemetry snapshots and alert events to a JSONL file."""

    output_path: Path

    def __post_init__(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def record_snapshot(self, snapshot: dict[str, Any], phase: str = "") -> None:
        self._append({"kind": "telemetry", "phase": phase, "data": snapshot})

    def record_event(self, event: dict[str, Any]) -> None:
        self._append({"kind": "alert_event", "data": event})

    def record_marker(self, label: str, timestamp: float) -> None:
        self._append({"kind": "marker", "label": label, "timestamp": timestamp})

    def _append(self, payload: dict[str, Any]) -> None:
        with self.output_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")


def load_session(jsonl_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load recorded telemetry, alert events, and phase markers from JSONL."""
    telemetry: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []

    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        kind = item.get("kind")
        if kind == "telemetry":
            row = dict(item["data"])
            row["phase"] = item.get("phase", "")
            telemetry.append(row)
        elif kind == "alert_event":
            events.append(item["data"])
        elif kind == "marker":
            markers.append(item)

    return {"telemetry": telemetry, "events": events, "markers": markers}


def generate_telemetry_chart(
    jsonl_path: str | Path,
    output_png: str | Path,
    title: str = "GPU-Watchdog Telemetry & Alert Verification",
) -> Path:
    """Render a multi-panel SRE/FinOps Proof-of-Work PNG from a recorded session."""
    from datetime import datetime

    session = load_session(jsonl_path)
    telemetry = session["telemetry"]
    events = session["events"]
    markers = session["markers"]

    if not telemetry:
        raise ValueError(f"No telemetry samples found in {jsonl_path}")

    times = [datetime.fromtimestamp(row["timestamp"]) for row in telemetry]
    vram_pct = [row["vram_used_pct"] for row in telemetry]
    gpu_util = [row["gpu_util_pct"] for row in telemetry]
    temp_c = [row["gpu_temp_c"] for row in telemetry]
    power_w = [row["power_usage_w"] for row in telemetry]
    gpu_name = telemetry[0].get("name", "NVIDIA GPU")
    total_mib = telemetry[0].get("fb_total_mib", 0.0)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True)
    fig.patch.set_facecolor("#0d1117")

    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.grid(True, linestyle="--", alpha=0.22, color="#8b949e")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#30363d")
        ax.spines["bottom"].set_color("#30363d")

    # Panel 1: VRAM Utilisation %
    axes[0].plot(times, vram_pct, color="#58a6ff", linewidth=2.2, label="VRAM Used %")
    axes[0].fill_between(times, vram_pct, color="#58a6ff", alpha=0.14)
    axes[0].axhline(85.0, color="#f85149", linestyle="--", linewidth=1.4, label="GPUHighVRAMUsage (>85%)")
    axes[0].set_ylabel("VRAM (%)", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 2: Compute SM Utilisation %
    axes[1].plot(times, gpu_util, color="#3fb950", linewidth=2.2, label="GPU SM Util %")
    axes[1].fill_between(times, gpu_util, color="#3fb950", alpha=0.14)
    axes[1].axhline(15.0, color="#d29922", linestyle="--", linewidth=1.4, label="Idle Threshold (<15% w/ VRAM>500MiB)")
    axes[1].set_ylabel("SM Util (%)", fontsize=10, fontweight="bold")
    axes[1].set_ylim(-2, 108)
    axes[1].legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 3: Temperature & Power
    ax_temp = axes[2]
    ax_pwr = ax_temp.twinx()
    l1 = ax_temp.plot(times, temp_c, color="#ff7b72", linewidth=2.0, label="GPU Temp (°C)")
    l2 = ax_pwr.plot(times, power_w, color="#d2a8ff", linewidth=1.8, linestyle="-.", label="Power Draw (W)")
    l3 = ax_temp.axhline(80.0, color="#f85149", linestyle=":", linewidth=1.3, label="Thermal Risk (>80°C)")
    ax_temp.set_ylabel("Temp (°C)", fontsize=10, fontweight="bold", color="#ff7b72")
    ax_pwr.set_ylabel("Power (W)", fontsize=10, fontweight="bold", color="#d2a8ff")
    ax_pwr.spines["top"].set_visible(False)
    ax_pwr.spines["left"].set_visible(False)
    ax_pwr.spines["right"].set_color("#30363d")
    lines = l1 + l2 + [l3]
    labels = [line.get_label() for line in lines]
    ax_temp.legend(lines, labels, loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Annotate phase markers and firing events across panels
    last_marker_ts: float | None = None
    for idx, m in enumerate(markers):
        mt = datetime.fromtimestamp(m["timestamp"])
        for ax in axes:
            ax.axvline(mt, color="#8b949e", linestyle=":", alpha=0.65, linewidth=1.1)
        y_pos = 114 if (last_marker_ts is not None and (m["timestamp"] - last_marker_ts) < 18.0 and idx % 2 == 1) else 107
        last_marker_ts = m["timestamp"]
        axes[0].text(
            mt,
            y_pos,
            f" {m['label']}",
            color="#c9d1d9",
            fontsize=8.5,
            fontweight="bold",
            verticalalignment="bottom",
            clip_on=False,
        )

    for ev in events:
        if ev.get("new_state") == "firing":
            et = datetime.fromtimestamp(ev["timestamp"])
            name = ev["alert_name"]
            color = "#f85149" if ev.get("severity") == "critical" else "#d29922"
            target_ax = axes[0] if "VRAM" in name else (axes[1] if "Idle" in name else axes[2])
            target_ax.axvline(et, color=color, linestyle="-", linewidth=1.8, alpha=0.85)
            target_ax.text(
                et,
                target_ax.get_ylim()[1] * 0.72,
                f" FIRING: {name}",
                color=color,
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=color, alpha=0.88),
            )

    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    axes[2].set_xlabel("Timestamp (Local Time)", fontsize=10, fontweight="bold")
    fig.suptitle(
        f"{title}\nDevice: {gpu_name} ({total_mib:.0f} MiB VRAM)",
        fontsize=13,
        fontweight="bold",
        color="#f0f6fc",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94])

    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
