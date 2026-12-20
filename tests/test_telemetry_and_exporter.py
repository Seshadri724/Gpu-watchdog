"""Tests for telemetry providers, per-PID attribution, and DCGM-compatible Prometheus exporter."""

import pytest

from exporter.dcgm_compat_exporter import DCGMCompatCollector
from watchdog.telemetry import (
    GPUMetricsSnapshot,
    GPUProcessInfo,
    MockTelemetryProvider,
    NvidiaSmiTelemetryProvider,
    _normalize_nvml_mem_mib,
)


def test_normalize_nvml_mem_mib_handles_wddm_sentinels() -> None:
    assert _normalize_nvml_mem_mib(None) == 0.0
    assert _normalize_nvml_mem_mib(0) == 0.0
    assert _normalize_nvml_mem_mib(0xFFFFFFFFFFFFFFFF) == 0.0
    assert _normalize_nvml_mem_mib(512 * 1024**2) == 512.0


def test_nvidia_smi_csv_parsing_with_na_and_processes() -> None:
    sample_csv = (
        "0, GPU-1234-ABCD, NVIDIA GeForce RTX 5060 Laptop GPU, "
        "1024, 7127, 8151, 92, 41, 68, 46.25, 50.00, 2400, [N/A]\n"
    )
    apps_csv = "GPU-1234-ABCD, 4242, C:\\Python\\python.exe, 980\n"
    proc_map = NvidiaSmiTelemetryProvider.parse_processes_csv(apps_csv)
    snaps = NvidiaSmiTelemetryProvider.parse_csv(
        sample_csv, hostname="win-dev", timestamp=1234.0, processes_by_uuid=proc_map
    )
    assert len(snaps) == 1
    s = snaps[0]
    assert s.gpu_index == 0
    assert s.name == "NVIDIA GeForce RTX 5060 Laptop GPU"
    assert s.fb_used_mib == 1024.0
    assert s.fb_total_mib == 8151.0
    assert s.vram_used_pct == pytest.approx(12.56, abs=0.05)
    assert s.gpu_util_pct == 92.0
    assert s.gpu_temp_c == 68.0
    assert s.power_usage_w == 46.25
    assert s.mem_clock_mhz == 0.0
    assert len(s.processes) == 1
    assert s.processes[0].pid == 4242
    assert s.processes[0].name == "python.exe"
    assert s.processes[0].used_vram_mib == 980.0


def test_mock_provider_scenarios_include_processes() -> None:
    provider = MockTelemetryProvider()
    idle = provider.collect()[0]
    assert idle.gpu_util_pct < 15.0

    provider.set_scenario("compute")
    comp = provider.collect()[0]
    assert comp.gpu_util_pct > 80.0
    assert comp.processes[0].name == "stress_scenarios.py"

    provider.set_scenario("bottleneck")
    bn = provider.collect()[0]
    assert bn.fb_used_mib > 500.0
    assert bn.gpu_util_pct < 15.0
    assert bn.processes[0].pid == 5150


class _StaticSequenceProvider:
    backend_name = "test-seq"

    def __init__(self, batches: list[list[GPUMetricsSnapshot]]) -> None:
        self._batches = list(batches)

    def collect(self) -> list[GPUMetricsSnapshot]:
        return self._batches.pop(0)

    def close(self) -> None:
        pass


def test_dcgm_compat_collector_metrics_pids_and_idle_waste_counter() -> None:
    def make_snap(ts: float, util: float, used: float, procs: tuple[GPUProcessInfo, ...] = ()) -> GPUMetricsSnapshot:
        return GPUMetricsSnapshot(
            gpu_index=0,
            uuid="GPU-XYZ",
            name="RTX 5060",
            hostname="node-1",
            fb_used_mib=used,
            fb_free_mib=8192.0 - used,
            fb_total_mib=8192.0,
            vram_used_pct=(used / 8192.0) * 100.0,
            gpu_util_pct=util,
            mem_copy_util_pct=5.0,
            gpu_temp_c=50.0,
            power_usage_w=20.0,
            power_limit_w=50.0,
            sm_clock_mhz=1200.0,
            mem_clock_mhz=7000.0,
            timestamp=ts,
            processes=procs,
        )

    proc = (GPUProcessInfo(pid=7777, name="train.py", used_vram_mib=950.0),)
    provider = _StaticSequenceProvider(
        [
            [make_snap(0.0, util=5.0, used=1024.0, procs=proc)],
            [make_snap(3600.0, util=5.0, used=1024.0, procs=())],
        ]
    )
    collector = DCGMCompatCollector(provider=provider, hourly_rate_usd=2.0)
    collector.update()
    text_with_pid = collector.render_prometheus_text().decode("utf-8")
    assert 'gpu_watchdog_process_vram_mib{' in text_with_pid
    assert 'pid="7777"' in text_with_pid
    assert 'process_name="train.py"' in text_with_pid

    collector.update()
    text = collector.render_prometheus_text().decode("utf-8")
    assert "DCGM_FI_DEV_FB_USED{" in text
    assert "DCGM_FI_DEV_GPU_UTIL{" in text
    assert "DCGM_FI_DEV_GPU_TEMP{" in text
    assert 'modelName="RTX 5060"' in text
    assert "gpu_watchdog_idle_waste_usd_total{" in text
    assert "2.0" in text
    # Exited PID 7777 should be cleared on the next update.
    assert 'pid="7777"' not in text
