"""Tests for FastAPI dashboard/API endpoints, session recording, PNG report, and simulator CLI."""

from pathlib import Path

from fastapi.testclient import TestClient

from exporter.dcgm_compat_exporter import DCGMCompatCollector
from simulator.stress_scenarios import parse_args as parse_sim_args
from watchdog.alert_engine import AlertEngine
from watchdog.report import SessionRecorder, generate_telemetry_chart, load_session
from watchdog.server import WatchdogState, create_app
from watchdog.telemetry import MockTelemetryProvider

ALERTS_FILE = Path(__file__).resolve().parent.parent / "prometheus" / "alerts.yml"


def test_fastapi_endpoints_and_dashboard(tmp_path: Path) -> None:
    provider = MockTelemetryProvider()
    provider.set_scenario("bottleneck")
    collector = DCGMCompatCollector(provider=provider, hourly_rate_usd=1.50)
    engine = AlertEngine.from_file(ALERTS_FILE, for_scale=0.05)
    recorder = SessionRecorder(tmp_path / "session.jsonl")
    state = WatchdogState(
        provider=provider,
        collector=collector,
        engine=engine,
        recorder=recorder,
    )
    state.step()

    app = create_app(state=state, run_background_poller=False)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    html = client.get("/").text
    assert "GPU-Watchdog" in html

    metrics_text = client.get("/metrics").text
    assert "DCGM_FI_DEV_FB_USED" in metrics_text

    tel = client.get("/api/v1/telemetry").json()
    assert tel["status"] == "success"
    assert len(tel["latest"]) == 1

    alerts = client.get("/api/v1/alerts").json()
    assert alerts["status"] == "success"
    assert len(alerts["data"]["alerts"]) == 3

    rules = client.get("/api/v1/rules").json()
    assert rules["data"]["groups"][0]["name"] == "gpu_sre_alerts"

    summary = client.get("/api/v1/summary").json()
    assert summary["backend"] == "mock"


def test_session_recorder_and_png_report(tmp_path: Path) -> None:
    provider = MockTelemetryProvider()
    collector = DCGMCompatCollector(provider=provider)
    engine = AlertEngine.from_file(ALERTS_FILE)
    jsonl = tmp_path / "run.jsonl"
    recorder = SessionRecorder(jsonl)
    state = WatchdogState(provider=provider, collector=collector, engine=engine, recorder=recorder)

    for scenario in ["idle", "compute", "bottleneck", "leak"]:
        provider.set_scenario(scenario)
        state.current_phase = scenario
        recorder.record_marker(scenario, 1700000000.0)
        state.step()

    loaded = load_session(jsonl)
    assert len(loaded["telemetry"]) == 4
    assert len(loaded["markers"]) == 4

    out_png = tmp_path / "chart.png"
    generate_telemetry_chart(jsonl, out_png)
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000


def test_simulator_arg_parser(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["stress_scenarios.py", "--mode", "leak", "--duration", "45", "--target-vram-pct", "88"],
    )
    args = parse_sim_args()
    assert args.mode == "leak"
    assert args.duration == 45
    assert args.target_vram_pct == 88.0
