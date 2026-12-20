"""FastAPI live GPU observability, SRE alert state, and FinOps dashboard server."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, PlainTextResponse

from exporter.dcgm_compat_exporter import DCGMCompatCollector
from watchdog.alert_engine import AlertEngine
from watchdog.incidents import IncidentBundleWriter
from watchdog.report import SessionRecorder
from watchdog.telemetry import GPUMetricsSnapshot, TelemetryProvider


class WatchdogState:
    """In-memory state store shared between the background poller and FastAPI routes."""

    def __init__(
        self,
        provider: TelemetryProvider,
        collector: DCGMCompatCollector,
        engine: AlertEngine,
        poll_interval: float = 2.0,
        history_limit: int = 180,
        recorder: SessionRecorder | None = None,
        incident_writer: IncidentBundleWriter | None = None,
    ) -> None:
        self.provider = provider
        self.collector = collector
        self.engine = engine
        self.poll_interval = poll_interval
        self.recorder = recorder
        self.incident_writer = incident_writer or IncidentBundleWriter()
        self.webhook_deliveries: deque[dict[str, Any]] = deque(maxlen=50)
        self.history: deque[dict[str, Any]] = deque(maxlen=history_limit)
        self.latest: list[GPUMetricsSnapshot] = []
        self.started_at = time.time()
        self.idle_waste_seconds = 0.0
        self.idle_waste_usd = 0.0
        self.peak_vram_pct = 0.0
        self.peak_temp_c = 0.0
        self.peak_util_pct = 0.0
        self._last_poll_ts: float | None = None
        self.current_phase = "monitoring"

    def step(self) -> list[GPUMetricsSnapshot]:
        """Collect telemetry, update Prometheus metrics, evaluate alert rules, and record history."""
        snapshots = self.collector.update()
        now = time.time()
        dt = (now - self._last_poll_ts) if self._last_poll_ts is not None else 0.0
        self._last_poll_ts = now

        events = self.engine.evaluate(snapshots, now=now)
        self.latest = snapshots

        for snap in snapshots:
            self.peak_vram_pct = max(self.peak_vram_pct, snap.vram_used_pct)
            self.peak_temp_c = max(self.peak_temp_c, snap.gpu_temp_c)
            self.peak_util_pct = max(self.peak_util_pct, snap.gpu_util_pct)

            if dt > 0 and snap.gpu_util_pct < 15.0 and snap.fb_used_mib > 500.0:
                self.idle_waste_seconds += dt
                self.idle_waste_usd += (dt / 3600.0) * self.collector.hourly_rate_usd

            snap_dict = snap.to_dict()
            self.history.append(snap_dict)
            if self.recorder is not None:
                self.recorder.record_snapshot(snap_dict, phase=self.current_phase)

        if self.recorder is not None:
            for ev in events:
                self.recorder.record_event(ev.to_dict())

        snap_by_gpu = {s.gpu_index: s for s in snapshots}
        for ev in events:
            if ev.new_state == "firing" and ev.gpu_index in snap_by_gpu:
                self.incident_writer.capture(
                    alert_name=ev.alert_name,
                    severity=ev.severity,
                    value=ev.value,
                    summary=ev.summary,
                    description=ev.description,
                    runbook_url=ev.runbook_url,
                    snapshot=snap_by_gpu[ev.gpu_index],
                    recent_history=list(self.history),
                    timestamp=ev.timestamp,
                )

        return snapshots

    def summary(self) -> dict[str, Any]:
        alerts = self.engine.get_alerts()
        firing = [a for a in alerts if a["state"] == "firing"]
        pending = [a for a in alerts if a["state"] == "pending"]
        gpu = self.latest[0].to_dict() if self.latest else {}
        return {
            "backend": self.provider.backend_name,
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "hourly_rate_usd": self.collector.hourly_rate_usd,
            "idle_waste_seconds": round(self.idle_waste_seconds, 1),
            "idle_waste_usd": round(self.idle_waste_usd, 6),
            "projected_monthly_waste_usd": round(
                (self.idle_waste_usd / max(1.0, time.time() - self.started_at)) * 86400 * 30, 2
            ),
            "peak_vram_pct": round(self.peak_vram_pct, 2),
            "peak_temp_c": round(self.peak_temp_c, 2),
            "peak_util_pct": round(self.peak_util_pct, 2),
            "firing_count": len(firing),
            "pending_count": len(pending),
            "total_events": len(self.engine.events),
            "incidents_captured": len(self.incident_writer.recent),
            "current_gpu": gpu,
        }


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GPU-Watchdog | SRE & FinOps Observability</title>
  <style>
    :root {
      --bg: #0d1117;
      --card: #161b22;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --blue: #58a6ff;
      --green: #3fb950;
      --yellow: #d29922;
      --red: #f85149;
      --purple: #d2a8ff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 24px; background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .container { max-width: 1280px; margin: 0 auto; }
    header {
      display: flex; justify-content: space-between; align-items: center;
      flex-wrap: wrap; gap: 12px; margin-bottom: 20px; padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }
    .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
    .pill {
      display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px;
      border-radius: 999px; background: var(--card); border: 1px solid var(--border);
      font-size: 0.85rem; color: var(--text); text-decoration: none;
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); }
    .kpis {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 14px; margin-bottom: 20px;
    }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 10px; padding: 16px;
    }
    .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-value { font-size: 1.75rem; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }
    .charts {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 16px; margin-bottom: 20px;
    }
    .chart-title { font-size: 0.95rem; font-weight: 600; margin-bottom: 10px; display: flex; justify-content: space-between; }
    svg.spark { width: 100%; height: 160px; display: block; background: #0f141b; border-radius: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }
    .badge {
      display: inline-block; padding: 3px 9px; border-radius: 999px;
      font-size: 0.75rem; font-weight: 700; text-transform: uppercase;
    }
    .state-inactive { background: rgba(63,185,80,0.15); color: var(--green); }
    .state-pending { background: rgba(210,153,34,0.18); color: var(--yellow); }
    .state-firing { background: rgba(248,81,73,0.2); color: var(--red); }
    .state-resolved { background: rgba(88,166,255,0.18); color: var(--blue); }
    .grid-2 { display: grid; grid-template-columns: 1.3fr 1fr; gap: 16px; }
    @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
    code { background: #0f141b; padding: 2px 6px; border-radius: 4px; font-size: 0.82rem; color: var(--blue); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>GPU-Watchdog</h1>
        <div class="subtitle" id="gpu-meta">Loading GPU telemetry...</div>
      </div>
      <div style="display:flex; gap:10px; flex-wrap:wrap;">
        <span class="pill"><span class="dot"></span><span id="backend-badge">Live Poller</span></span>
        <a class="pill" href="/metrics" target="_blank">/metrics (Prometheus)</a>
        <a class="pill" href="/api/v1/alerts" target="_blank">/api/v1/alerts</a>
      </div>
    </header>

    <section class="kpis">
      <div class="card">
        <div class="kpi-label">VRAM Utilisation</div>
        <div class="kpi-value" id="kpi-vram" style="color:var(--blue)">--%</div>
        <div class="kpi-sub" id="kpi-vram-sub">-- / -- MiB</div>
      </div>
      <div class="card">
        <div class="kpi-label">SM Compute Util</div>
        <div class="kpi-value" id="kpi-util" style="color:var(--green)">--%</div>
        <div class="kpi-sub" id="kpi-clock">SM Clock: -- MHz</div>
      </div>
      <div class="card">
        <div class="kpi-label">GPU Temp & Power</div>
        <div class="kpi-value" id="kpi-temp" style="color:var(--yellow)">-- °C</div>
        <div class="kpi-sub" id="kpi-power">Power: -- W</div>
      </div>
      <div class="card">
        <div class="kpi-label">FinOps Idle Waste</div>
        <div class="kpi-value" id="kpi-waste" style="color:var(--purple)">$0.0000</div>
        <div class="kpi-sub" id="kpi-waste-sub">0s idle w/ VRAM allocated</div>
      </div>
    </section>

    <section class="charts">
      <div class="card">
        <div class="chart-title"><span>VRAM Usage (%)</span><span style="color:var(--red);font-size:0.8rem;">Alert > 85%</span></div>
        <svg id="chart-vram" class="spark" viewBox="0 0 400 160" preserveAspectRatio="none"></svg>
      </div>
      <div class="card">
        <div class="chart-title"><span>SM Compute Util (%)</span><span style="color:var(--yellow);font-size:0.8rem;">Idle Waste &lt; 15%</span></div>
        <svg id="chart-util" class="spark" viewBox="0 0 400 160" preserveAspectRatio="none"></svg>
      </div>
      <div class="card">
        <div class="chart-title"><span>Temperature (°C)</span><span style="color:var(--red);font-size:0.8rem;">Throttle Risk > 80°C</span></div>
        <svg id="chart-temp" class="spark" viewBox="0 0 400 160" preserveAspectRatio="none"></svg>
      </div>
    </section>

    <section class="grid-2">
      <div class="card">
        <div class="chart-title"><span>SRE & FinOps Alert Rules (prometheus/alerts.yml)</span></div>
        <table>
          <thead><tr><th>Alert</th><th>State</th><th>Value</th><th>Pending / For</th></tr></thead>
          <tbody id="alerts-body"></tbody>
        </table>
      </div>
      <div class="card">
        <div class="chart-title"><span>Recent State Transitions</span></div>
        <table>
          <thead><tr><th>Time</th><th>Alert</th><th>Transition</th></tr></thead>
          <tbody id="events-body"><tr><td colspan="3" style="color:var(--muted)">No transitions yet.</td></tr></tbody>
        </table>
      </div>
    </section>

    <section class="grid-2" style="margin-top:16px;">
      <div class="card">
        <div class="chart-title"><span>Active GPU Processes (Per-PID Attribution)</span></div>
        <table>
          <thead><tr><th>PID</th><th>Process</th><th>Type</th><th>VRAM (MiB)</th></tr></thead>
          <tbody id="procs-body"><tr><td colspan="4" style="color:var(--muted)">No active GPU processes reported.</td></tr></tbody>
        </table>
      </div>
      <div class="card">
        <div class="chart-title"><span>Captured Incident Bundles</span><a class="pill" href="/api/v1/incidents" target="_blank" style="padding:2px 8px;font-size:0.75rem;">JSON</a></div>
        <table>
          <thead><tr><th>Time</th><th>Alert</th><th>Top PID</th></tr></thead>
          <tbody id="incidents-body"><tr><td colspan="3" style="color:var(--muted)">No firing incident bundles yet.</td></tr></tbody>
        </table>
      </div>
    </section>
  </div>

  <script>
    function drawChart(svgId, values, maxVal, color, threshold) {
      const svg = document.getElementById(svgId);
      const w = 400, h = 160, pad = 8;
      if (!values.length) { svg.innerHTML = ''; return; }
      const pts = values.map((v, i) => {
        const x = values.length === 1 ? w / 2 : (i / (values.length - 1)) * w;
        const clamped = Math.max(0, Math.min(maxVal, v));
        const y = h - pad - (clamped / maxVal) * (h - 2 * pad);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(' ');
      const ty = h - pad - (threshold / maxVal) * (h - 2 * pad);
      const area = `0,${h} ${pts} ${w},${h}`;
      svg.innerHTML = `
        <line x1="0" y1="${ty.toFixed(1)}" x2="${w}" y2="${ty.toFixed(1)}" stroke="#f85149" stroke-dasharray="4 4" stroke-opacity="0.7" />
        <polygon points="${area}" fill="${color}" fill-opacity="0.16" />
        <polyline fill="none" stroke="${color}" stroke-width="2.4" points="${pts}" />
      `;
    }

    async function refresh() {
      try {
        const [telRes, alertRes, sumRes, incRes] = await Promise.all([
          fetch('/api/v1/telemetry'),
          fetch('/api/v1/alerts'),
          fetch('/api/v1/summary'),
          fetch('/api/v1/incidents')
        ]);
        const tel = await telRes.json();
        const alertsData = await alertRes.json();
        const summary = await sumRes.json();
        const incData = await incRes.json();

        const g = summary.current_gpu || {};
        document.getElementById('gpu-meta').textContent =
          `${g.name || 'No GPU'} | Host: ${g.hostname || '-'} | Total VRAM: ${(g.fb_total_mib || 0).toFixed(0)} MiB`;
        document.getElementById('backend-badge').textContent = `Backend: ${summary.backend}`;

        document.getElementById('kpi-vram').textContent = `${(g.vram_used_pct || 0).toFixed(1)}%`;
        document.getElementById('kpi-vram-sub').textContent = `${(g.fb_used_mib || 0).toFixed(0)} / ${(g.fb_total_mib || 0).toFixed(0)} MiB`;
        document.getElementById('kpi-util').textContent = `${(g.gpu_util_pct || 0).toFixed(1)}%`;
        document.getElementById('kpi-clock').textContent = `SM Clock: ${(g.sm_clock_mhz || 0).toFixed(0)} MHz`;
        document.getElementById('kpi-temp').textContent = `${(g.gpu_temp_c || 0).toFixed(0)} °C`;
        document.getElementById('kpi-power').textContent = `Power: ${(g.power_usage_w || 0).toFixed(1)} / ${(g.power_limit_w || 0).toFixed(0)} W`;
        document.getElementById('kpi-waste').textContent = `$${(summary.idle_waste_usd || 0).toFixed(4)}`;
        document.getElementById('kpi-waste-sub').textContent = `${(summary.idle_waste_seconds || 0).toFixed(0)}s idle @ $${summary.hourly_rate_usd}/hr`;

        const hist = tel.history || [];
        drawChart('chart-vram', hist.map(x => x.vram_used_pct), 100, '#58a6ff', 85);
        drawChart('chart-util', hist.map(x => x.gpu_util_pct), 100, '#3fb950', 15);
        drawChart('chart-temp', hist.map(x => x.gpu_temp_c), 100, '#ff7b72', 80);

        const alertsBody = document.getElementById('alerts-body');
        alertsBody.innerHTML = (alertsData.data.alerts || []).map(a => `
          <tr>
            <td><strong>${a.name}</strong><br><span style="color:var(--muted);font-size:0.78rem">${a.annotations.summary}</span></td>
            <td><span class="badge state-${a.state}">${a.state}</span></td>
            <td>${a.value}</td>
            <td>${a.pending_elapsed_seconds}s / ${a.for_raw}</td>
          </tr>
        `).join('');

        const events = (alertsData.data.events || []).slice(-8).reverse();
        const eventsBody = document.getElementById('events-body');
        if (events.length) {
          eventsBody.innerHTML = events.map(ev => {
            const t = new Date(ev.timestamp * 1000).toLocaleTimeString();
            return `<tr><td>${t}</td><td>${ev.alert_name}</td><td><span class="badge state-${ev.new_state}">${ev.previous_state} → ${ev.new_state}</span></td></tr>`;
          }).join('');
        }

        const procs = g.processes || [];
        const procsBody = document.getElementById('procs-body');
        procsBody.innerHTML = procs.length
          ? procs.slice(0, 8).map(p => `<tr><td><code>${p.pid}</code></td><td>${p.name}</td><td>${p.kind || 'compute'}</td><td>${(p.used_vram_mib || 0).toFixed(1)}</td></tr>`).join('')
          : '<tr><td colspan="4" style="color:var(--muted)">No active GPU processes reported.</td></tr>';

        const incidents = (incData.incidents || []).slice(-6).reverse();
        const incBody = document.getElementById('incidents-body');
        incBody.innerHTML = incidents.length
          ? incidents.map(inc => {
              const t = new Date(inc.timestamp * 1000).toLocaleTimeString();
              const top = (inc.top_processes && inc.top_processes[0]) ? `${inc.top_processes[0].name} (${inc.top_processes[0].pid})` : 'n/a';
              return `<tr><td>${t}</td><td>${inc.alert_name}</td><td>${top}</td></tr>`;
            }).join('')
          : '<tr><td colspan="3" style="color:var(--muted)">No firing incident bundles yet.</td></tr>';
      } catch (err) {
        console.error(err);
      }
    }
    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>
"""


def create_app(
    state: WatchdogState,
    run_background_poller: bool = True,
) -> FastAPI:
    """Create the FastAPI observability & alerting application."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = None
        if run_background_poller:
            async def _poll_loop() -> None:
                while True:
                    state.step()
                    await asyncio.sleep(state.poll_interval)

            task = asyncio.create_task(_poll_loop())
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(title="GPU-Watchdog", version="0.1.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        return _DASHBOARD_HTML

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "backend": state.provider.backend_name}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            state.collector.render_prometheus_text().decode("utf-8"),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/api/v1/telemetry")
    async def telemetry() -> dict[str, Any]:
        return {
            "status": "success",
            "latest": [s.to_dict() for s in state.latest],
            "history": list(state.history),
        }

    @app.get("/api/v1/alerts")
    async def alerts() -> dict[str, Any]:
        return {
            "status": "success",
            "data": {
                "alerts": state.engine.get_alerts(),
                "events": [e.to_dict() for e in state.engine.events[-50:]],
            },
        }

    @app.get("/api/v1/rules")
    async def rules() -> dict[str, Any]:
        return {
            "status": "success",
            "data": {
                "groups": state.engine.get_rules_summary(),
            },
        }

    @app.get("/api/v1/summary")
    async def summary() -> dict[str, Any]:
        return state.summary()

    @app.get("/api/v1/incidents")
    async def incidents() -> dict[str, Any]:
        return {
            "status": "success",
            "incidents": list(state.incident_writer.recent),
            "webhooks": list(state.webhook_deliveries),
        }

    @app.post("/api/v1/webhooks/alertmanager")
    async def alertmanager_webhook(request: Request) -> dict[str, Any]:
        payload = await request.json()
        received_at = time.time()
        alerts_list = payload.get("alerts") if isinstance(payload, dict) else []
        state.webhook_deliveries.append(
            {
                "received_at": received_at,
                "status": payload.get("status", "unknown") if isinstance(payload, dict) else "unknown",
                "alert_count": len(alerts_list or []),
                "payload": payload,
            }
        )
        return {
            "status": "accepted",
            "received_at": received_at,
            "alerts_processed": len(alerts_list or []),
        }

    return app


def default_alerts_path() -> Path:
    return Path(__file__).resolve().parent.parent / "prometheus" / "alerts.yml"
