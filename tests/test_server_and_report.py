"""Tests for FastAPI dashboard/API, Alertmanager webhook, incident bundles, PNG report, and CLI."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from exporter.dcgm_compat_exporter import DCGMCompatCollector
from simulator.stress_scenarios import parse_args as parse_sim_args
from watchdog.alert_engine import AlertEngine
from watchdog.cli import build_parser
from watchdog.cli import main as cli_main
from watchdog.incidents import IncidentBundleWriter
from watchdog.report import SessionRecorder, generate_telemetry_chart, load_session
from watchdog.server import WatchdogState, create_app
from watchdog.telemetry import MockTelemetryProvider

ALERTS_FILE = Path(__file__).resolve().parent.parent / "prometheus" / "alerts.yml"


def test_fastapi_endpoints_incidents_and_alertmanager_webhook(tmp_path: Path) -> None:
    provider = MockTelemetryProvider()
    provider.set_scenario("bottleneck")
    collector = DCGMCompatCollector(provider=provider, hourly_rate_usd=1.50)
    engine = AlertEngine.from_file(ALERTS_FILE, for_scale=0.05)
    recorder = SessionRecorder(tmp_path / "session.jsonl")
    writer = IncidentBundleWriter(output_dir=tmp_path / "incidents")
    state = WatchdogState(
        provider=provider,
        collector=collector,
        engine=engine,
        recorder=recorder,
        incident_writer=writer,
    )
    state.step()

    app = create_app(state=state, run_background_poller=False)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    html = client.get("/").text
    assert "GPU-Watchdog" in html
    assert "Per-PID Attribution" in html

    metrics_text = client.get("/metrics").text
    assert "DCGM_FI_DEV_FB_USED" in metrics_text
    assert "gpu_watchdog_process_vram_mib" in metrics_text

    tel = client.get("/api/v1/telemetry").json()
    assert tel["status"] == "success"
    assert len(tel["latest"]) == 1

    alerts = client.get("/api/v1/alerts").json()
    assert alerts["status"] == "success"
    assert len(alerts["data"]["alerts"]) == 5

    rules = client.get("/api/v1/rules").json()
    assert rules["data"]["groups"][0]["name"] == "gpu_sre_alerts"

    # Exercise Alertmanager webhook ingestion
    wh = client.post(
        "/api/v1/webhooks/alertmanager",
        json={"status": "firing", "alerts": [{"labels": {"alertname": "GPUHighVRAMUsage"}}]},
    )
    assert wh.status_code == 200
    assert wh.json()["alerts_processed"] == 1

    inc = client.get("/api/v1/incidents").json()
    assert inc["status"] == "success"
    assert len(inc["webhooks"]) == 1


def test_incident_bundle_writer_creates_structured_json(tmp_path: Path) -> None:
    provider = MockTelemetryProvider()
    provider.set_scenario("leak")
    snap = provider.collect()[0]
    writer = IncidentBundleWriter(output_dir=tmp_path / "incidents")
    out = writer.capture(
        alert_name="GPUHighVRAMUsage",
        severity="critical",
        value=89.1,
        summary="GPU VRAM nearing OOM (>85%)",
        description="GPU 0 VRAM usage is 89.1%.",
        runbook_url="https://example.com/runbook",
        snapshot=snap,
        recent_history=[snap.to_dict()],
        timestamp=1700000000.0,
    )
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["alert_name"] == "GPUHighVRAMUsage"
    assert data["top_processes"][0]["pid"] == 6600
    assert "CUDA OOM" in data["recommended_action"]


def test_session_recorder_png_report_and_cli_report(tmp_path: Path) -> None:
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

    out_cli_png = tmp_path / "cli_chart.png"
    assert cli_main(["report", "--input", str(jsonl), "--output", str(out_cli_png)]) == 0
    assert out_cli_png.exists()


def test_cli_parser_and_simulator_arg_parser(monkeypatch) -> None:
    parser = build_parser()
    args_up = parser.parse_args(["up", "--port", "8085", "--mock"])
    assert args_up.command == "up"
    assert args_up.port == 8085
    assert args_up.mock is True

    monkeypatch.setattr(
        "sys.argv",
        ["stress_scenarios.py", "--mode", "leak", "--duration", "45", "--target-vram-pct", "88"],
    )
    args = parse_sim_args()
    assert args.mode == "leak"
    assert args.duration == 45
    assert args.target_vram_pct == 88.0
