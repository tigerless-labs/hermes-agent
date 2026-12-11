"""``pricing.table`` (Lara fork addition): offline prices come only from a configured table.

The table is the one the login center bills from, in its shape: ``models.<vendor>.<model>`` rows of micro-dollars per
million tokens (``input``, ``output``, ``cache_read``, cache writes per lifetime as ``cache_write_<lifetime>``), and for
a model that prices a long request higher, ``long_context_above`` with the ``long`` rates applying to the whole
request past it. ``pricing.table`` is the path to that file or the table itself. Set, a model not in it is unknown and
nothing else is consulted; a table that cannot be read leaves every model unknown. Unset, pricing is upstream's.
Cache writes are priced at the configured lifetime (``providers.<vendor>.prompt_cache_ttl``), else the shortest one
the row lists, which is the vendor's default.

A vendor configured as a ``providers.<name>`` block resolves at runtime to the provider ``custom``; such a route is
the vendor of the one block whose address has the route's host.
"""

from __future__ import annotations

import json
import logging
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

logger = logging.getLogger(__name__)

MICRO = Decimal(1_000_000)
RATE_FIELDS = {"input": "input_cost_per_million", "output": "output_cost_per_million",
               "cache_read": "cache_read_cost_per_million", "cache_write": "cache_write_cost_per_million"}
CACHE_WRITE_PREFIX = "cache_write_"
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_file_cache: dict[str, tuple[float, dict]] = {}


def _configured_source() -> Any:
    try:
        from hermes_cli.config import load_config_readonly
        section = load_config_readonly().get("pricing")
    except Exception:
        return None
    return section.get("table") if isinstance(section, dict) else None


def _read_file(path: str) -> dict:
    mtime = os.path.getmtime(path)
    cached = _file_cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    _file_cache[path] = (mtime, table)
    return table


def configured_table() -> Optional[dict]:
    """The configured table's ``models`` section; None when no table is configured, {} when it cannot be read."""
    source = _configured_source()
    if source is None or source == "":
        return None
    try:
        table = _read_file(os.path.expanduser(source)) if isinstance(source, str) else source
        models = table.get("models") if isinstance(table, dict) else None
        if not isinstance(models, dict):
            raise ValueError("no models section")
        return models
    except Exception as exc:
        logger.warning("Configured price table unreadable (%s); every model prices as unknown", type(exc).__name__)
        return {}


def _per_million(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value)) / MICRO
    except (InvalidOperation, ValueError):
        return None


def _lifetime_seconds(lifetime: str) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd])", lifetime.strip().lower())
    return float(match.group(1)) * _UNIT_SECONDS[match.group(2)] if match else float("inf")


def _cache_write_rate(rates: dict, lifetime: str) -> Any:
    if lifetime and f"{CACHE_WRITE_PREFIX}{lifetime}" in rates:
        return rates[f"{CACHE_WRITE_PREFIX}{lifetime}"]
    if "cache_write" in rates:
        return rates["cache_write"]
    lifetimes = sorted((key[len(CACHE_WRITE_PREFIX):] for key in rates if key.startswith(CACHE_WRITE_PREFIX)),
                       key=_lifetime_seconds)
    return rates[f"{CACHE_WRITE_PREFIX}{lifetimes[0]}"] if lifetimes else None


def _rates(rates: dict, lifetime: str) -> dict[str, Optional[Decimal]]:
    picked = {**rates, "cache_write": _cache_write_rate(rates, lifetime)}
    return {field: _per_million(picked.get(key)) for key, field in RATE_FIELDS.items()}


def _block_host(block: Any) -> str:
    from utils import base_url_hostname
    if not isinstance(block, dict):
        return ""
    address = block.get("api") or block.get("url") or block.get("base_url") or ""
    return base_url_hostname(str(address)).lower()


def configured_vendor(provider: Optional[str], base_url: Any, config: Optional[dict] = None) -> str:
    """The vendor a route bills and caches under: its provider, or for the ``custom`` provider Hermes resolves a
    ``providers.<name>`` block to, the one such block whose address has the route's host."""
    from utils import base_url_hostname
    name = str(provider or "").strip().lower()
    if name != "custom":
        return name
    host = base_url_hostname(str(base_url or "")).lower()
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    blocks = (config or {}).get("providers")
    named = [key for key, block in blocks.items() if host and _block_host(block) == host] if isinstance(blocks, dict) else []
    return str(named[0]).strip().lower() if len(named) == 1 else name


def table_entry(provider: str, model: str, base_url: Any = None) -> Any:
    """The configured row for ``(provider, model)`` as a pricing entry; None when the table does not list it."""
    from agent.usage_pricing import PricingEntry
    from agent.vendor_prompt_cache import configured_ttl
    provider = configured_vendor(provider, base_url)
    vendor = (configured_table() or {}).get(provider)
    row = vendor.get(model) if isinstance(vendor, dict) else None
    if not isinstance(row, dict):
        return None
    lifetime = configured_ttl(provider)
    tiers: dict[str, Any] = {}
    threshold, long = row.get("long_context_above"), row.get("long")
    if isinstance(threshold, int) and not isinstance(threshold, bool) and isinstance(long, dict):
        tiers = {"tier_threshold_tokens": threshold,
                 **{f"{field}_above": rate for field, rate in _rates(long, lifetime).items()}}
    return PricingEntry(**_rates(row, lifetime), source="custom_contract", pricing_version="configured-price-table",
                        **tiers)
