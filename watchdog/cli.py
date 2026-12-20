"""Unified CLI for GPU-Watchdog local .venv execution, simulation, and reporting."""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

import uvicorn

from exporter.dcgm_compat_exporter import DCGMCompatCollector, ExporterHTTPServer
from watchdog.alert_engine import AlertEngine
from watchdog.report import SessionRecorder, generate_telemetry_chart
from watchdog.server import WatchdogState, create_app, default_alerts_path
from watchdog.telemetry import MockTelemetryProvider, create_telemetry_provider


def _cmd_up(args: argparse.Namespace) -> int:
    provider = create_telemetry_provider(prefer_mock=args.mock)
    collector = DCGMCompatCollector(provider=provider, hourly_rate_usd=args.hourly_rate)
    engine = AlertEngine.from_file(
        args.alerts_file,
        for_scale=args.for_scale,
        webhook_url=args.webhook_url,
    )
    recorder = SessionRecorder(Path(args.record_file)) if args.record_file else None
    state = WatchdogState(
        provider=provider,
        collector=collector,
        engine=engine,
        poll_interval=args.interval,
        recorder=recorder,
    )
    state.step()

    exporter_server = None
    if args.exporter_port > 0:
        exporter_server = ExporterHTTPServer(
            collector=collector,
            host=args.host,
            port=args.exporter_port,
        )
        exporter_server.start()
        print(
            f"[watchdog] DCGM-compatible /metrics listening on http://localhost:{args.exporter_port}/metrics",
            flush=True,
        )

    print(
        f"[watchdog] SRE & FinOps Dashboard listening on http://localhost:{args.port}/ "
        f"(backend={provider.backend_name}, rules={len(engine.rules)})",
        flush=True,
    )

    app = create_app(state=state, run_background_poller=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        if exporter_server is not None:
            exporter_server.stop()
        provider.close()
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    script_path = Path(__file__).resolve().parent.parent / "simulator" / "stress_scenarios.py"
    cmd = [
        sys.executable,
        str(script_path),
        "--mode",
        args.mode,
        "--duration",
        str(args.duration),
        "--device",
        args.device,
        "--matrix-size",
        str(args.matrix_size),
        "--alloc-gb",
        str(args.alloc_gb),
        "--sleep-sec",
        str(args.sleep_sec),
        "--target-vram-pct",
        str(args.target_vram_pct),
        "--chunk-mb",
        str(args.chunk_mb),
        "--leak-interval",
        str(args.leak_interval),
    ]
    return subprocess.run(cmd, check=False).returncode


def _run_poller_until(
    state: WatchdogState,
    stop_event: threading.Event,
    interval: float,
) -> None:
    while not stop_event.is_set():
        state.step()
        stop_event.wait(interval)


def _cmd_demo(args: argparse.Namespace) -> int:
    session_path = Path(args.session_file)
    if session_path.exists():
        session_path.unlink()

    provider = create_telemetry_provider(prefer_mock=args.mock)
    collector = DCGMCompatCollector(provider=provider, hourly_rate_usd=args.hourly_rate)
    engine = AlertEngine.from_file(args.alerts_file, for_scale=args.for_scale)
    recorder = SessionRecorder(session_path)
    state = WatchdogState(
        provider=provider,
        collector=collector,
        engine=engine,
        poll_interval=args.interval,
        recorder=recorder,
    )

    exporter_server = ExporterHTTPServer(collector=collector, host="127.0.0.1", port=args.exporter_port)
    exporter_server.start()

    app = create_app(state=state, run_background_poller=False)
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="error")
    uv_server = uvicorn.Server(uv_config)
    uv_thread = threading.Thread(target=uv_server.run, daemon=True)
    uv_thread.start()

    stop_poller = threading.Event()
    poller_thread = threading.Thread(
        target=_run_poller_until,
        args=(state, stop_poller, args.interval),
        daemon=True,
    )
    poller_thread.start()

    print(
        f"[demo] Started DCGM exporter (:9400 -> :{args.exporter_port}) & Dashboard (:{args.port}) "
        f"[backend={provider.backend_name}, for_scale={args.for_scale}]",
        flush=True,
    )

    script_path = Path(__file__).resolve().parent.parent / "simulator" / "stress_scenarios.py"
    scenarios = [
        ("compute", ["--mode", "compute", "--duration", str(args.compute_duration)]),
        (
            "bottleneck",
            [
                "--mode",
                "bottleneck",
                "--duration",
                str(args.bottleneck_duration),
                "--alloc-gb",
                "1.0",
                "--sleep-sec",
                "2.0",
            ],
        ),
        (
            "leak",
            [
                "--mode",
                "leak",
                "--duration",
                str(args.leak_duration),
                "--target-vram-pct",
                "96.0",
                "--chunk-mb",
                "256",
                "--leak-interval",
                str(args.leak_interval),
            ],
        ),
    ]

    try:
        # Warmup baseline samples
        state.current_phase = "baseline"
        recorder.record_marker("baseline", time.time())
        time.sleep(args.interval * 2)

        for phase_name, sim_args in scenarios:
            state.current_phase = phase_name
            recorder.record_marker(phase_name, time.time())
            print(f"\n[demo] === Running scenario: {phase_name} ===", flush=True)
            if isinstance(provider, MockTelemetryProvider):
                provider.set_scenario(phase_name)
                dur = int(sim_args[sim_args.index("--duration") + 1])
                time.sleep(dur)
            else:
                proc = subprocess.run([sys.executable, str(script_path), *sim_args], check=False)
                if proc.returncode != 0:
                    print(f"[demo] Scenario {phase_name} exited with {proc.returncode}", file=sys.stderr)
            if isinstance(provider, MockTelemetryProvider):
                provider.set_scenario("idle")
            state.current_phase = "cooldown"
            time.sleep(4)
    finally:
        stop_poller.set()
        poller_thread.join(timeout=5)
        uv_server.should_exit = True
        uv_thread.join(timeout=5)
        exporter_server.stop()
        provider.close()

    chart_path = generate_telemetry_chart(session_path, args.chart_out)
    summary = state.summary()
    print("\n[demo] === End-to-End Verification Summary ===", flush=True)
    print(f"  Backend:             {summary['backend']}")
    print(f"  Peak VRAM Used:      {summary['peak_vram_pct']}%")
    print(f"  Peak SM Util:        {summary['peak_util_pct']}%")
    print(f"  Peak GPU Temp:       {summary['peak_temp_c']} C")
    print(f"  Idle Waste Duration: {summary['idle_waste_seconds']}s (${summary['idle_waste_usd']:.6f})")
    print(f"  Alert Transitions:   {summary['total_events']}")
    print(f"  Incident Bundles:    {summary['incidents_captured']}")
    for ev in engine.events:
        print(
            f"    - {ev.alert_name}: {ev.previous_state} -> {ev.new_state} "
            f"(value={ev.value:.1f}, severity={ev.severity})"
        )
    for inc in state.incident_writer.recent:
        top = inc["top_processes"][0] if inc["top_processes"] else None
        top_str = f"PID {top['pid']} ({top['name']}, {top['used_vram_mib']:.0f} MiB)" if top else "no PID reported"
        print(f"    * Incident bundle: {inc['file']} -> {top_str}")
    print(f"  Session JSONL:       {session_path}")
    print(f"  Proof-of-Work PNG:   {chart_path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    out = generate_telemetry_chart(args.input, args.output, title=args.title)
    print(f"[report] Generated Proof-of-Work chart at {out}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpu-watchdog", description="GPU-Watchdog CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Start local DCGM-compatible exporter and SRE dashboard")
    p_up.add_argument("--host", default="0.0.0.0")
    p_up.add_argument("--port", type=int, default=8085)
    p_up.add_argument("--exporter-port", type=int, default=9400)
    p_up.add_argument("--interval", type=float, default=2.0)
    p_up.add_argument("--hourly-rate", type=float, default=1.50)
    p_up.add_argument("--for-scale", type=float, default=1.0)
    p_up.add_argument("--alerts-file", default=str(default_alerts_path()))
    p_up.add_argument("--webhook-url", default=None)
    p_up.add_argument("--record-file", default=None)
    p_up.add_argument("--mock", action="store_true")
    p_up.set_defaults(func=_cmd_up)

    p_sim = sub.add_parser("simulate", help="Run a GPU stress scenario")
    p_sim.add_argument("--mode", choices=["compute", "bottleneck", "leak"], required=True)
    p_sim.add_argument("--duration", type=int, default=60)
    p_sim.add_argument("--device", default="cuda:0")
    p_sim.add_argument("--matrix-size", type=int, default=8192)
    p_sim.add_argument("--alloc-gb", type=float, default=1.0)
    p_sim.add_argument("--sleep-sec", type=float, default=2.0)
    p_sim.add_argument("--target-vram-pct", type=float, default=90.0)
    p_sim.add_argument("--chunk-mb", type=int, default=256)
    p_sim.add_argument("--leak-interval", type=float, default=2.0)
    p_sim.set_defaults(func=_cmd_simulate)

    p_demo = sub.add_parser("demo", help="Run end-to-end verification suite and generate Proof-of-Work PNG")
    p_demo.add_argument("--port", type=int, default=8085)
    p_demo.add_argument("--exporter-port", type=int, default=9400)
    p_demo.add_argument("--interval", type=float, default=2.0)
    p_demo.add_argument("--hourly-rate", type=float, default=1.50)
    p_demo.add_argument("--for-scale", type=float, default=1.0)
    p_demo.add_argument("--alerts-file", default=str(default_alerts_path()))
    p_demo.add_argument("--compute-duration", type=int, default=20)
    p_demo.add_argument("--bottleneck-duration", type=int, default=130)
    p_demo.add_argument("--leak-duration", type=int, default=75)
    p_demo.add_argument("--leak-interval", type=float, default=1.0)
    p_demo.add_argument("--session-file", default="artifacts/demo_session.jsonl")
    p_demo.add_argument("--chart-out", default="docs/screenshots/gpu_watchdog_telemetry.png")
    p_demo.add_argument("--mock", action="store_true")
    p_demo.set_defaults(func=_cmd_demo)

    p_rep = sub.add_parser("report", help="Render Proof-of-Work PNG from recorded session JSONL")
    p_rep.add_argument("--input", required=True)
    p_rep.add_argument("--output", default="docs/screenshots/gpu_watchdog_telemetry.png")
    p_rep.add_argument("--title", default="GPU-Watchdog Telemetry & Alert Verification")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
