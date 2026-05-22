"""Gateway runtime-metadata footer.

Renders a compact footer showing runtime state (model/provider, context usage,
cwd) and appends it to the FINAL message of an agent turn when enabled.  Off by
default to keep replies minimal.

Config (``~/.hermes/config.yaml``)::

    display:
      runtime_footer:
        enabled: true                       # off by default
        fields: [runtime, context_meter]    # order shown; drop any to hide

Per-platform overrides live under ``display.platforms.<platform>.runtime_footer``.
Users can toggle the global setting with ``/footer on|off`` from both the CLI
and any gateway platform.

The footer is appended to the final response text in ``gateway/run.py`` right
before returning the response to the adapter send path — so it only lands on
the final message a user sees, not on tool-progress updates or streaming
partials.  When streaming is on and the final text has already been delivered
piecemeal, the footer is sent as a separate trailing message via
``send_trailing_footer()``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Optional

from agent.account_usage import AccountUsageSnapshot, _format_reset

_DEFAULT_FIELDS: tuple[str, ...] = ("model", "context_pct", "cwd")
_SEP = " · "


def _compact_tokens(value: int) -> str:
    """Compact token counts for human-readable footer display."""
    try:
        n = int(value)
    except Exception:
        return ""
    if n < 0:
        return ""
    if n >= 1_000_000:
        s = f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}M"
    if n >= 1_000:
        s = f"{n / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}K"
    return str(n)


def _home_relative_cwd(cwd: str) -> str:
    """Return *cwd* with ``$HOME`` collapsed to ``~``.  Empty string if unset."""
    if not cwd:
        return ""
    try:
        home = os.path.expanduser("~")
        p = os.path.abspath(cwd)
        if home and (p == home or p.startswith(home + os.sep)):
            return "~" + p[len(home):]
        return p
    except Exception:
        return cwd


def _model_short(model: Optional[str]) -> str:
    """Drop ``vendor/`` prefix for readability (``openai/gpt-5.4`` → ``gpt-5.4``)."""
    if not model:
        return ""
    return model.rsplit("/", 1)[-1]


def _provider_short(provider: Optional[str]) -> str:
    """Normalize provider name for footer readability."""
    if not provider:
        return ""
    return str(provider).strip()


def _runtime_label(model: Optional[str], provider: Optional[str]) -> str:
    """Render a compact runtime label like ``claude-sonnet-4.6 via kieai``."""
    m = _model_short(model)
    p = _provider_short(provider)
    if m and p:
        return f"{m} via {p}"
    return m or p


def resolve_footer_config(
    user_config: dict[str, Any] | None,
    platform_key: str | None = None,
) -> dict[str, Any]:
    """Resolve effective runtime-footer config for *platform_key*.

    Merge order (later wins):
        1. Built-in defaults (enabled=False)
        2. ``display.runtime_footer``
        3. ``display.platforms.<platform_key>.runtime_footer``
    """
    resolved = {"enabled": False, "fields": list(_DEFAULT_FIELDS)}
    cfg = (user_config or {}).get("display") or {}

    global_cfg = cfg.get("runtime_footer")
    if isinstance(global_cfg, dict):
        if "enabled" in global_cfg:
            resolved["enabled"] = bool(global_cfg.get("enabled"))
        if isinstance(global_cfg.get("fields"), list) and global_cfg["fields"]:
            resolved["fields"] = [str(f) for f in global_cfg["fields"]]

    if platform_key:
        platforms = cfg.get("platforms") or {}
        plat_cfg = platforms.get(platform_key)
        if isinstance(plat_cfg, dict):
            plat_footer = plat_cfg.get("runtime_footer")
            if isinstance(plat_footer, dict):
                if "enabled" in plat_footer:
                    resolved["enabled"] = bool(plat_footer.get("enabled"))
                if isinstance(plat_footer.get("fields"), list) and plat_footer["fields"]:
                    resolved["fields"] = [str(f) for f in plat_footer["fields"]]

    return resolved


def _first_nonempty(*values: Any) -> Any:
    """Return the first value that is not None/empty-string."""
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def resolve_footer_runtime(
    *,
    agent_result: dict[str, Any] | None = None,
    session_override: dict[str, Any] | None = None,
    user_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the runtime whose metadata/footer should be displayed.

    The footer must describe the runtime that actually handled the current
    turn.  Gateway ``/model`` switches are session-scoped by default and do not
    necessarily update ``config.yaml``, so config is only a last fallback.  This
    also lets turn-scoped fallback metadata win when ``agent_result`` reports a
    fallback provider/model.
    """
    agent_result = agent_result or {}
    session_override = session_override or {}
    model_cfg = ((user_config or {}).get("model") or {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}

    return {
        "model": _first_nonempty(
            agent_result.get("model"),
            session_override.get("model"),
            model_cfg.get("default"),
        ),
        "provider": _first_nonempty(
            agent_result.get("provider"),
            session_override.get("provider"),
            model_cfg.get("provider"),
        ),
        "base_url": _first_nonempty(
            agent_result.get("base_url"),
            session_override.get("base_url"),
            model_cfg.get("base_url"),
        ),
        "api_key": _first_nonempty(
            agent_result.get("api_key"),
            session_override.get("api_key"),
        ),
    }


def _format_account_usage_footer(snapshot: Optional[AccountUsageSnapshot]) -> str:
    """Render the most relevant account-usage window as a compact footer line."""
    if not snapshot:
        return ""
    for window in snapshot.windows:
        if window.used_percent is None:
            continue
        remaining = max(0, round(100 - float(window.used_percent)))
        used = max(0, round(float(window.used_percent)))
        line = f"{window.label}: {remaining}% remaining ({used}% used)"
        if window.reset_at:
            line += f" • resets {_format_reset(window.reset_at)}"
        elif window.detail:
            line += f" • {window.detail}"
        return line
    return ""


def format_runtime_footer(
    *,
    model: Optional[str],
    provider: Optional[str] = None,
    context_tokens: int,
    context_length: Optional[int],
    cwd: Optional[str] = None,
    compression_threshold: Optional[float] = None,
    fields: Iterable[str] = _DEFAULT_FIELDS,
    account_usage: Optional[AccountUsageSnapshot] = None,
) -> str:
    """Render the footer line, or return "" if no fields have data.

    Fields are skipped silently when their underlying data is missing — a
    partially-populated footer is better than a line with ``?%`` or empty slots.
    The ``account_usage`` field renders as a second line so quota information
    sits under the model/context footer rather than making that line too wide.
    """
    parts: list[str] = []
    trailing_lines: list[str] = []
    for field in fields:
        if field == "model":
            m = _model_short(model)
            if m:
                parts.append(m)
        elif field == "provider":
            p = _provider_short(provider)
            if p:
                parts.append(p)
        elif field == "runtime":
            runtime = _runtime_label(model, provider)
            if runtime:
                parts.append(runtime)
        elif field == "context_pct":
            if context_length and context_length > 0 and context_tokens >= 0:
                pct = max(0, min(100, round((context_tokens / context_length) * 100)))
                parts.append(f"{pct}%")
        elif field == "context_tokens":
            if context_length and context_length > 0 and context_tokens >= 0:
                used = _compact_tokens(context_tokens)
                total = _compact_tokens(context_length)
                if used and total:
                    parts.append(f"{used}/{total}")
        elif field == "context_meter":
            if context_length and context_length > 0 and context_tokens >= 0:
                pct = max(0, min(100, round((context_tokens / context_length) * 100)))
                used = _compact_tokens(context_tokens)
                total = _compact_tokens(context_length)
                if used and total:
                    parts.append(f"{pct}% ({used}/{total})")
        elif field == "cwd":
            rel = _home_relative_cwd(cwd or os.environ.get("TERMINAL_CWD", ""))
            if rel:
                parts.append(rel)
        elif field == "compaction":
            if compression_threshold is not None and compression_threshold > 0:
                pct = round(compression_threshold * 100)
                parts.append(f"compact@{pct}%")
        elif field == "account_usage":
            usage_line = _format_account_usage_footer(account_usage)
            if usage_line:
                trailing_lines.append(usage_line)
        # Unknown field names are silently ignored.

    lines: list[str] = []
    if parts:
        lines.append(_SEP.join(parts))
    lines.extend(trailing_lines)
    return "\n".join(lines)


def build_footer_line(
    *,
    user_config: dict[str, Any] | None,
    platform_key: str | None,
    model: Optional[str],
    provider: Optional[str],
    context_tokens: int,
    context_length: Optional[int],
    cwd: Optional[str] = None,
    compression_threshold: Optional[float] = None,
    account_usage: Optional[AccountUsageSnapshot] = None,
) -> str:
    """Top-level entry point used by gateway/run.py.

    Returns the footer text (empty string when disabled or no data).  Callers
    append this to the final response themselves, preserving a single blank
    line of separation.
    """
    cfg = resolve_footer_config(user_config, platform_key)
    if not cfg.get("enabled"):
        return ""
    return format_runtime_footer(
        model=model,
        provider=provider,
        context_tokens=context_tokens,
        context_length=context_length,
        cwd=cwd,
        compression_threshold=compression_threshold,
        account_usage=account_usage,
        fields=cfg.get("fields") or _DEFAULT_FIELDS,
    )
