"""Tests for Prometheus alerts.yml parsing, PromQL expression evaluation, and alert state transitions."""

from pathlib import Path

import pytest

from watchdog.alert_engine import (
    AlertEngine,
    evaluate_promql_expr,
    load_alert_rules,
    parse_duration_seconds,
    render_annotation,
)
from watchdog.telemetry import GPUMetricsSnapshot

ALERTS_FILE = Path(__file__).resolve().parent.parent / "prometheus" / "alerts.yml"


def _snap(
    *,
    fb_used: float = 200.0,
    fb_total: float = 8192.0,
    gpu_util: float = 5.0,
    temp_c: float = 45.0,
    ts: float = 1000.0,
) -> GPUMetricsSnapshot:
    fb_free = max(0.0, fb_total - fb_used)
    return GPUMetricsSnapshot(
        gpu_index=0,
        uuid="GPU-TEST-0",
        name="NVIDIA GeForce RTX 5060 Laptop GPU",
        hostname="test-host",
        fb_used_mib=fb_used,
        fb_free_mib=fb_free,
        fb_total_mib=fb_total,
        vram_used_pct=(fb_used / fb_total) * 100.0,
        gpu_util_pct=gpu_util,
        mem_copy_util_pct=5.0,
        gpu_temp_c=temp_c,
        power_usage_w=25.0,
        power_limit_w=50.0,
        sm_clock_mhz=1800.0,
        mem_clock_mhz=7000.0,
        timestamp=ts,
    )


def test_parse_duration_seconds() -> None:
    assert parse_duration_seconds("30s") == 30.0
    assert parse_duration_seconds("1m") == 60.0
    assert parse_duration_seconds("2m") == 120.0
    assert parse_duration_seconds("1h") == 3600.0
    assert parse_duration_seconds("500ms") == 0.5
    with pytest.raises(ValueError):
        parse_duration_seconds("10x")


def test_load_real_alerts_yml() -> None:
    rules = load_alert_rules(ALERTS_FILE)
    names = {r.name: r for r in rules}
    assert set(names.keys()) == {
        "GPUHighVRAMUsage",
        "GPUThermalThrottlingRisk",
        "GPUIdleCostWaste",
    }
    assert names["GPUHighVRAMUsage"].for_seconds == 30.0
    assert names["GPUThermalThrottlingRisk"].for_seconds == 60.0
    assert names["GPUIdleCostWaste"].for_seconds == 120.0


def test_evaluate_promql_expr() -> None:
    vars_high_vram = {"DCGM_FI_DEV_FB_USED": 7200.0, "DCGM_FI_DEV_FB_FREE": 992.0}
    active, val = evaluate_promql_expr(
        "(DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)) * 100 > 85",
        vars_high_vram,
    )
    assert active is True
    assert val == pytest.approx(87.89, abs=0.05)

    active_idle, val_idle = evaluate_promql_expr(
        "DCGM_FI_DEV_GPU_UTIL < 15 and DCGM_FI_DEV_FB_USED > 500",
        {"DCGM_FI_DEV_GPU_UTIL": 4.0, "DCGM_FI_DEV_FB_USED": 1024.0},
    )
    assert active_idle is True
    assert val_idle == 4.0


def test_render_annotation() -> None:
    out = render_annotation(
        'GPU {{ $labels.gpu }} ({{ $labels.modelName }}) VRAM usage is {{ printf "%.1f" $value }}%.',
        {"gpu": "0", "modelName": "RTX 5060"},
        88.46,
    )
    assert out == "GPU 0 (RTX 5060) VRAM usage is 88.5%."


def test_alert_state_machine_pending_firing_resolved() -> None:
    engine = AlertEngine.from_file(ALERTS_FILE)

    # t=0: High VRAM (>85%) starts pending
    events = engine.evaluate([_snap(fb_used=7300.0, fb_total=8192.0, gpu_util=50.0)], now=1000.0)
    assert len(events) == 1
    assert events[0].alert_name == "GPUHighVRAMUsage"
    assert events[0].new_state == "pending"

    # t=29s: still pending
    events = engine.evaluate([_snap(fb_used=7300.0, fb_total=8192.0, gpu_util=50.0)], now=1029.0)
    assert events == []

    # t=30s: transitions to firing
    events = engine.evaluate([_snap(fb_used=7300.0, fb_total=8192.0, gpu_util=50.0)], now=1030.0)
    assert len(events) == 1
    assert events[0].new_state == "firing"
    assert len(engine.get_firing_alerts(now=1030.0)) == 1

    # t=40s: VRAM freed -> resolved
    events = engine.evaluate([_snap(fb_used=300.0, fb_total=8192.0, gpu_util=50.0)], now=1040.0)
    assert len(events) == 1
    assert events[0].new_state == "resolved"
    assert engine.get_firing_alerts(now=1040.0) == []


def test_pending_resets_before_for_duration() -> None:
    engine = AlertEngine.from_file(ALERTS_FILE)
    # Trigger GPUIdleCostWaste (for: 2m = 120s)
    events = engine.evaluate([_snap(fb_used=1024.0, gpu_util=3.0)], now=100.0)
    assert events[0].alert_name == "GPUIdleCostWaste"
    assert events[0].new_state == "pending"

    # At t=180s (80s < 120s), compute util spikes to 60% -> resets to inactive without firing
    events = engine.evaluate([_snap(fb_used=1024.0, gpu_util=60.0)], now=180.0)
    assert any(e.alert_name == "GPUIdleCostWaste" and e.new_state == "inactive" for e in events)
    assert engine.get_firing_alerts(now=180.0) == []

    # At t=305s (120s after re-entering idle at t=185s), fires properly
    engine.evaluate([_snap(fb_used=1024.0, gpu_util=2.0)], now=185.0)
    events = engine.evaluate([_snap(fb_used=1024.0, gpu_util=2.0)], now=305.0)
    assert any(e.alert_name == "GPUIdleCostWaste" and e.new_state == "firing" for e in events)
