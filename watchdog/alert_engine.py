"""Prometheus alerts.yml parser and stateful PromQL-subset alert evaluation engine."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import requests
import yaml

from watchdog.telemetry import GPUMetricsSnapshot

AlertState = Literal["inactive", "pending", "firing"]

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)?\s*$")
_TOKEN_RE = re.compile(
    r"\s*(>=|<=|==|!=|>|<|\+|-|\*|/|\(|\)|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?)\s*"
)


def parse_duration_seconds(raw: str | int | float | None) -> float:
    """Parse Prometheus duration strings like '30s', '1m', '2m', '1h' into seconds."""
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    match = _DURATION_RE.match(str(raw))
    if not match:
        raise ValueError(f"Invalid Prometheus duration: {raw!r}")
    value = float(match.group(1))
    unit = match.group(2) or "s"
    multipliers = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
    return value * multipliers[unit]


class _ExprParser:
    """Safe recursive-descent parser/evaluator for PromQL scalar/metric expressions."""

    def __init__(self, tokens: list[str], variables: dict[str, float]) -> None:
        self.tokens = tokens
        self.vars = variables
        self.pos = 0

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> tuple[bool, float]:
        result = self._parse_or()
        if self.pos != len(self.tokens):
            raise ValueError(f"Unexpected token {self._peek()!r} in PromQL expression")
        return result

    def _parse_or(self) -> tuple[bool, float]:
        active, val = self._parse_and()
        while (tok := self._peek()) is not None and tok.lower() == "or":
            self._consume()
            r_active, r_val = self._parse_and()
            if not active and r_active:
                active, val = True, r_val
        return active, val

    def _parse_and(self) -> tuple[bool, float]:
        active, val = self._parse_comparison()
        while (tok := self._peek()) is not None and tok.lower() == "and":
            self._consume()
            r_active, _ = self._parse_comparison()
            active = active and r_active
        return active, val

    def _parse_comparison(self) -> tuple[bool, float]:
        lhs = self._parse_additive()
        op = self._peek()
        if op in {">", ">=", "<", "<=", "==", "!="}:
            self._consume()
            rhs = self._parse_additive()
            if op == ">":
                return lhs > rhs, lhs
            if op == ">=":
                return lhs >= rhs, lhs
            if op == "<":
                return lhs < rhs, lhs
            if op == "<=":
                return lhs <= rhs, lhs
            if op == "==":
                return lhs == rhs, lhs
            return lhs != rhs, lhs
        return bool(lhs), lhs

    def _parse_additive(self) -> float:
        val = self._parse_multiplicative()
        while (op := self._peek()) in {"+", "-"}:
            self._consume()
            rhs = self._parse_multiplicative()
            val = val + rhs if op == "+" else val - rhs
        return val

    def _parse_multiplicative(self) -> float:
        val = self._parse_unary()
        while (op := self._peek()) in {"*", "/"}:
            self._consume()
            rhs = self._parse_unary()
            if op == "*":
                val = val * rhs
            else:
                val = val / rhs if rhs != 0 else 0.0
        return val

    def _parse_unary(self) -> float:
        if self._peek() == "-":
            self._consume()
            return -self._parse_primary()
        if self._peek() == "+":
            self._consume()
            return self._parse_primary()
        return self._parse_primary()

    def _parse_primary(self) -> float:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of PromQL expression")
        if tok == "(":
            self._consume()
            val = self._parse_additive()
            if self._peek() != ")":
                raise ValueError("Missing closing parenthesis in PromQL expression")
            self._consume()
            return val
        self._consume()
        if tok[0].isdigit():
            return float(tok)
        if tok in self.vars:
            return float(self.vars[tok])
        raise ValueError(f"Unknown metric identifier {tok!r} in PromQL expression")


def evaluate_promql_expr(expr: str, variables: dict[str, float]) -> tuple[bool, float]:
    """Evaluate a PromQL alerting expression against current metric values."""
    tokens: list[str] = []
    idx = 0
    while idx < len(expr):
        if expr[idx].isspace():
            idx += 1
            continue
        match = _TOKEN_RE.match(expr, idx)
        if not match:
            raise ValueError(f"Invalid syntax near {expr[idx:idx + 16]!r} in expression {expr!r}")
        tokens.append(match.group(1))
        idx = match.end()
    return _ExprParser(tokens, variables).parse()


def render_annotation(template: str, labels: dict[str, str], value: float) -> str:
    """Render Prometheus Go-style annotation templates such as `{{ $labels.gpu }}`."""
    rendered = template
    rendered = re.sub(
        r'\{\{\s*printf\s+"([^"]+)"\s+\$value\s*\}\}',
        lambda m: (m.group(1) % value),
        rendered,
    )
    rendered = re.sub(r"\{\{\s*\$value\s*\}\}", f"{value:.2f}".rstrip("0").rstrip("."), rendered)
    rendered = re.sub(
        r"\{\{\s*\$labels\.([A-Za-z0-9_]+)\s*\}\}",
        lambda m: labels.get(m.group(1), ""),
        rendered,
    )
    return rendered


@dataclass(frozen=True)
class AlertRule:
    """A single Prometheus alerting rule loaded from alerts.yml."""

    name: str
    group: str
    expr: str
    for_seconds: float
    for_raw: str
    labels: dict[str, str]
    annotations: dict[str, str]


@dataclass
class AlertInstance:
    """Live stateful status of an AlertRule for a specific GPU."""

    rule: AlertRule
    gpu_index: int
    state: AlertState = "inactive"
    value: float = 0.0
    labels: dict[str, str] = field(default_factory=dict)
    active_at: float | None = None
    fired_at: float | None = None
    last_evaluated: float = 0.0
    summary: str = ""
    description: str = ""

    def pending_elapsed(self, now: float | None = None) -> float:
        if self.active_at is None:
            return 0.0
        ref = now if now is not None else self.last_evaluated
        return max(0.0, ref - self.active_at)

    def to_api_dict(self, now: float | None = None) -> dict[str, Any]:
        ref = now if now is not None else time.time()
        return {
            "name": self.rule.name,
            "group": self.rule.group,
            "gpu_index": self.gpu_index,
            "state": self.state,
            "severity": self.rule.labels.get("severity", "warning"),
            "expr": self.rule.expr,
            "for_seconds": self.rule.for_seconds,
            "for_raw": self.rule.for_raw,
            "pending_elapsed_seconds": round(self.pending_elapsed(ref), 1),
            "value": round(self.value, 2),
            "labels": {**self.labels, **self.rule.labels},
            "annotations": {
                "summary": self.summary or self.rule.annotations.get("summary", ""),
                "description": self.description or self.rule.annotations.get("description", ""),
            },
            "activeAt": self.active_at,
            "firedAt": self.fired_at,
        }


@dataclass(frozen=True)
class AlertEvent:
    """Recorded state transition event (e.g. pending -> firing, firing -> resolved)."""

    timestamp: float
    alert_name: str
    gpu_index: int
    previous_state: str
    new_state: str
    severity: str
    value: float
    summary: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "alert_name": self.alert_name,
            "gpu_index": self.gpu_index,
            "previous_state": self.previous_state,
            "new_state": self.new_state,
            "severity": self.severity,
            "value": round(self.value, 2),
            "summary": self.summary,
            "description": self.description,
        }


def load_alert_rules(alerts_path: str | Path) -> list[AlertRule]:
    """Load Prometheus alerting rules from `prometheus/alerts.yml`."""
    path = Path(alerts_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules: list[AlertRule] = []
    for group in data.get("groups", []):
        group_name = str(group.get("name", "default"))
        for item in group.get("rules", []):
            if "alert" not in item:
                continue
            for_raw = str(item.get("for", "0s"))
            rules.append(
                AlertRule(
                    name=str(item["alert"]),
                    group=group_name,
                    expr=str(item["expr"]),
                    for_seconds=parse_duration_seconds(for_raw),
                    for_raw=for_raw,
                    labels={str(k): str(v) for k, v in (item.get("labels") or {}).items()},
                    annotations={str(k): str(v) for k, v in (item.get("annotations") or {}).items()},
                )
            )
    return rules


class AlertEngine:
    """Stateful alert evaluator tracking INACTIVE -> PENDING -> FIRING transitions."""

    def __init__(
        self,
        rules: list[AlertRule],
        for_scale: float = 1.0,
        webhook_url: str | None = None,
    ) -> None:
        self.rules = rules
        self.for_scale = max(0.01, for_scale)
        self.webhook_url = webhook_url
        self._instances: dict[tuple[str, int], AlertInstance] = {}
        self.events: list[AlertEvent] = []

    @classmethod
    def from_file(
        cls,
        alerts_path: str | Path,
        for_scale: float = 1.0,
        webhook_url: str | None = None,
    ) -> AlertEngine:
        return cls(load_alert_rules(alerts_path), for_scale=for_scale, webhook_url=webhook_url)

    def evaluate(
        self,
        snapshots: list[GPUMetricsSnapshot],
        now: float | None = None,
    ) -> list[AlertEvent]:
        """Evaluate all rules against the latest GPU snapshots and return new transitions."""
        ts = now if now is not None else time.time()
        new_events: list[AlertEvent] = []

        for snap in snapshots:
            variables = snap.to_dcgm_variables()
            labels = snap.to_labels()

            for rule in self.rules:
                key = (rule.name, snap.gpu_index)
                inst = self._instances.get(key)
                if inst is None:
                    inst = AlertInstance(rule=rule, gpu_index=snap.gpu_index, labels=labels)
                    self._instances[key] = inst

                condition_met, value = evaluate_promql_expr(rule.expr, variables)
                prev_state = inst.state
                inst.value = value
                inst.labels = labels
                inst.last_evaluated = ts

                summary = render_annotation(rule.annotations.get("summary", rule.name), labels, value)
                description = render_annotation(rule.annotations.get("description", ""), labels, value)
                inst.summary = summary
                inst.description = description

                required_for = rule.for_seconds * self.for_scale

                if condition_met:
                    if inst.active_at is None:
                        inst.active_at = ts
                    elapsed = ts - inst.active_at
                    if elapsed >= required_for:
                        inst.state = "firing"
                        if inst.fired_at is None:
                            inst.fired_at = ts
                    else:
                        inst.state = "pending"
                else:
                    inst.state = "inactive"
                    inst.active_at = None
                    inst.fired_at = None

                if inst.state != prev_state:
                    label_new = "resolved" if (prev_state == "firing" and inst.state == "inactive") else inst.state
                    event = AlertEvent(
                        timestamp=ts,
                        alert_name=rule.name,
                        gpu_index=snap.gpu_index,
                        previous_state=prev_state,
                        new_state=label_new,
                        severity=rule.labels.get("severity", "warning"),
                        value=value,
                        summary=summary,
                        description=description,
                    )
                    self.events.append(event)
                    new_events.append(event)
                    if label_new in {"firing", "resolved"} and self.webhook_url:
                        self._send_webhook(event)

        return new_events

    def _send_webhook(self, event: AlertEvent) -> None:
        if not self.webhook_url:
            return
        payload = {
            "status": event.new_state,
            "alertname": event.alert_name,
            "severity": event.severity,
            "gpu": event.gpu_index,
            "value": round(event.value, 2),
            "summary": event.summary,
            "description": event.description,
            "timestamp": event.timestamp,
        }
        try:
            requests.post(self.webhook_url, json=payload, timeout=3)
        except Exception:
            pass

    def get_alerts(self, now: float | None = None) -> list[dict[str, Any]]:
        return [inst.to_api_dict(now=now) for inst in self._instances.values()]

    def get_firing_alerts(self, now: float | None = None) -> list[dict[str, Any]]:
        return [
            inst.to_api_dict(now=now)
            for inst in self._instances.values()
            if inst.state == "firing"
        ]

    def get_rules_summary(self, now: float | None = None) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        alerts_by_name: dict[str, list[dict[str, Any]]] = {}
        for inst in self._instances.values():
            alerts_by_name.setdefault(inst.rule.name, []).append(inst.to_api_dict(now=now))

        for rule in self.rules:
            grouped.setdefault(rule.group, []).append(
                {
                    "name": rule.name,
                    "query": rule.expr,
                    "duration": rule.for_seconds,
                    "labels": rule.labels,
                    "annotations": rule.annotations,
                    "alerts": alerts_by_name.get(rule.name, []),
                }
            )
        return [{"name": g, "rules": rlist} for g, rlist in grouped.items()]
