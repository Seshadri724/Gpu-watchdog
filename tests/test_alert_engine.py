"""Tests for Prometheus alerts.yml parsing, PromQL evaluation (incl. avg_over_time/predict_linear), and K8s parity."""

from pathlib import Path

import pytest
import yaml

from watchdog.alert_engine import (
    AlertEngine,
    evaluate_promql_expr,
    load_alert_rules,
    parse_duration_seconds,
    render_annotation,
)
from watchdog.telemetry import GPUMetricsSnapshot, GPUProcessInfo

ROOT = Path(__file__).resolve().parent.parent
ALERTS_FILE = ROOT / "prometheus" / "alerts.yml"
K8S_RULE_FILE = ROOT / "k8s" / "prometheusrule.yaml"


def _snap(
    *,
    fb_used: float = 200.0,
    fb_total: float = 8192.0,
    gpu_util: float = 5.0,
    temp_c: float = 45.0,
    ts: float = 1000.0,
    processes: tuple[GPUProcessInfo, ...] = (),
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
        processes=processes,
    )


def test_parse_duration_seconds() -> None:
    assert parse_duration_seconds("30s") == 30.0
    assert parse_duration_seconds("1m") == 60.0
    assert parse_duration_seconds("2m") == 120.0
    assert parse_duration_seconds("1h") == 3600.0
    assert parse_duration_seconds("500ms") == 0.5
    with pytest.raises(ValueError):
        parse_duration_seconds("10x")


def test_load_real_alerts_yml_and_k8s_parity() -> None:
    rules = load_alert_rules(ALERTS_FILE)
    names = {r.name: r for r in rules}
    assert set(names.keys()) == {
        "GPUHighVRAMUsage",
        "GPUVRAMLeakPredictedOOM",
        "GPUThermalThrottlingRisk",
        "GPUIdleCostWaste",
        "DCGMExporterDown",
    }
    assert names["GPUHighVRAMUsage"].for_seconds == 30.0
    assert names["GPUVRAMLeakPredictedOOM"].for_seconds == 60.0
    assert names["GPUThermalThrottlingRisk"].for_seconds == 60.0
    assert names["GPUIdleCostWaste"].for_seconds == 120.0
    assert names["DCGMExporterDown"].for_seconds == 30.0

    # Ensure K8s PrometheusRule stays strictly in sync with prometheus/alerts.yml (no drift).
    k8s_doc = yaml.safe_load(K8S_RULE_FILE.read_text(encoding="utf-8"))
    k8s_rules = {r["alert"]: r for r in k8s_doc["spec"]["groups"][0]["rules"]}
    assert set(k8s_rules.keys()) == set(names.keys())
    for name, rule in names.items():
        assert k8s_rules[name]["expr"] == rule.expr
        assert k8s_rules[name]["for"] == rule.for_raw
        assert k8s_rules[name]["labels"] == rule.labels


def test_evaluate_promql_expr_and_label_selectors() -> None:
    vars_high_vram = {"DCGM_FI_DEV_FB_USED": 7200.0, "DCGM_FI_DEV_FB_FREE": 992.0, "up": 1.0}
    active, val = evaluate_promql_expr(
        "(DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)) * 100 > 85",
        vars_high_vram,
    )
    assert active is True
    assert val == pytest.approx(87.89, abs=0.05)

    down_active, _ = evaluate_promql_expr('up{job="dcgm-exporter"} == 0', {"up": 0.0})
    assert down_active is True
    up_active, _ = evaluate_promql_expr('up{job="dcgm-exporter"} == 0', {"up": 1.0})
    assert up_active is False


def test_render_annotation() -> None:
    out = render_annotation(
        'GPU {{ $labels.gpu }} ({{ $labels.modelName }}) VRAM usage is {{ printf "%.1f" $value }}%.',
        {"gpu": "0", "modelName": "RTX 5060"},
        88.46,
    )
    assert out == "GPU 0 (RTX 5060) VRAM usage is 88.5%."


def test_alert_state_machine_pending_firing_resolved() -> None:
    engine = AlertEngine.from_file(ALERTS_FILE)
    proc = (GPUProcessInfo(pid=9999, name="train.py", used_vram_mib=7000.0),)

    events = engine.evaluate([_snap(fb_used=7300.0, gpu_util=50.0, processes=proc)], now=1000.0)
    assert any(e.alert_name == "GPUHighVRAMUsage" and e.new_state == "pending" for e in events)

    # t=29s: still pending
    events = engine.evaluate([_snap(fb_used=7300.0, gpu_util=50.0, processes=proc)], now=1029.0)
    assert not any(e.alert_name == "GPUHighVRAMUsage" for e in events)

    # t=30s: transitions to firing with PID attribution
    events = engine.evaluate([_snap(fb_used=7300.0, gpu_util=50.0, processes=proc)], now=1030.0)
    fired = [e for e in events if e.alert_name == "GPUHighVRAMUsage" and e.new_state == "firing"]
    assert len(fired) == 1
    assert fired[0].top_processes[0]["pid"] == 9999
    assert len(engine.get_firing_alerts(now=1030.0)) == 1

    # t=40s: VRAM freed -> resolved
    events = engine.evaluate([_snap(fb_used=300.0, gpu_util=50.0)], now=1040.0)
    assert any(e.alert_name == "GPUHighVRAMUsage" and e.new_state == "resolved" for e in events)
    assert engine.get_firing_alerts(now=1040.0) == []


def test_idle_cost_waste_avg_over_time_ignores_brief_spike() -> None:
    engine = AlertEngine.from_file(ALERTS_FILE)
    # 15s intervals holding 1024 MiB VRAM; a single 69% spike occurs at sample 6 (90s)
    # 2m rolling average stays < 15%, so GPUIdleCostWaste must NOT flap back to inactive.
    utils = [0, 0, 0, 0, 0, 0, 69, 0, 0, 0, 0]
    fired = []
    for i, u in enumerate(utils):
        evs = engine.evaluate([_snap(fb_used=1024.0, gpu_util=float(u))], now=float(i * 15))
        fired.extend([e for e in evs if e.alert_name == "GPUIdleCostWaste"])

    assert fired[0].new_state == "pending"
    assert not any(e.new_state == "inactive" for e in fired)
    assert any(e.new_state == "firing" for e in fired)


def test_predictive_vram_leak_fires_before_85pct() -> None:
    engine = AlertEngine.from_file(ALERTS_FILE)
    # Linear ramp +100 MiB every 15s (400 MiB/min) from 1000 MiB -> 4600 MiB (only 56% used!)
    # predict_linear(5m, 600s) exceeds 8192 MiB at ~8m and fires after 1m pending.
    all_events = []
    for step in range(38):
        used = 1000.0 + step * 100.0
        assert (used / 8192.0) * 100.0 < 60.0  # Still well below 85% threshold!
        evs = engine.evaluate([_snap(fb_used=used, gpu_util=50.0)], now=float(step * 15))
        all_events.extend(evs)

    assert any(
        e.alert_name == "GPUVRAMLeakPredictedOOM" and e.new_state == "firing"
        for e in all_events
    )
    assert not any(e.alert_name == "GPUHighVRAMUsage" for e in all_events)
