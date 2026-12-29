"""Estimated cost of usage records, in USD.

Prices come from the proxy's /v1/pricing — Ollama Cloud's published per-model
rates (https://ollama.com/pricing, parsed by the proxy every 12 hours), in USD
per million tokens. Local models (Ollama on this box, Colibri) cost nothing per
token. A cloud model with no published price is "unpriced": left out of totals
and counted separately so the page can say so.

Usage records don't carry cached-input token counts, so all input is priced at
the full input rate — an upper bound if Ollama applied its cached-input
discount. Off-peak rates (outside 12:00–18:00 UTC on weekdays, all weekend)
apply per record by its timestamp.
"""
import os
import re
import threading
import time
from datetime import timezone

import requests

CACHE_TTL_SECONDS = 300
_CLOUD_SUFFIX = re.compile(r'(?::|-)cloud$', re.IGNORECASE)
_lock = threading.Lock()
_cache = {'at': 0.0, 'prices': None}


def _proxy_base():
    return os.getenv('PROXY_BASE_URL', 'http://127.0.0.1:4089').rstrip('/')


def get_price_table():
    """{model_name: {input, cached_input, output, off_peak?}} from the proxy,
    cached for a few minutes. Keeps the last good table if the proxy is down;
    empty if it has never answered."""
    with _lock:
        if _cache['prices'] is not None and time.monotonic() - _cache['at'] < CACHE_TTL_SECONDS:
            return _cache['prices']
        try:
            resp = requests.get(f'{_proxy_base()}/v1/pricing', timeout=3)
            resp.raise_for_status()
            prices = (resp.json() or {}).get('prices')
            if isinstance(prices, dict):
                _cache['prices'] = prices
        except (requests.RequestException, ValueError):
            pass
        _cache['at'] = time.monotonic()
        return _cache['prices'] or {}


def is_cloud_model(model):
    return bool(_CLOUD_SUFFIX.search(model or ''))


def is_off_peak(dt):
    """Ollama's off-peak window, by the record's UTC time (naive = UTC)."""
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.weekday() >= 5 or dt.hour < 12 or dt.hour >= 18


def rates_for(table, model, off_peak):
    """{input, output} USD/M for a model, zeros for local models, or None when
    a cloud model has no published price."""
    if not is_cloud_model(model):
        return {'input': 0.0, 'output': 0.0}
    base = _CLOUD_SUFFIX.sub('', model)
    entry = table.get(base) or (table.get(base.split(':')[0]) if ':' in base else None)
    if not entry:
        return None
    rates = entry.get('off_peak') if off_peak and entry.get('off_peak') else entry
    return {'input': float(rates.get('input') or 0), 'output': float(rates.get('output') or 0)}


def cost_for(table, model, prompt_tokens, completion_tokens, off_peak):
    rates = rates_for(table, model, off_peak)
    if rates is None:
        return None
    return ((prompt_tokens or 0) * rates['input'] + (completion_tokens or 0) * rates['output']) / 1_000_000


def record_cost(table, record):
    """Cost of one UsageRecord, or None if its model is unpriced."""
    off = is_off_peak(record.created_at) if record.created_at else False
    return cost_for(table, record.model, record.prompt_tokens, record.completion_tokens, off)


class CostTotals:
    """Accumulates cost from (model, off_peak, prompt, completion, requests)
    aggregates, keeping unpriced usage separate."""

    def __init__(self):
        self.usd = 0.0
        self.unpriced_requests = 0
        self.unpriced_models = set()

    def add(self, table, model, off_peak, prompt, completion, requests_count):
        cost = cost_for(table, model, prompt, completion, bool(off_peak))
        if cost is None:
            self.unpriced_requests += requests_count or 0
            self.unpriced_models.add(model)
        else:
            self.usd += cost


def off_peak_sql(created_at_col):
    """SQL expression: 1 when the row's UTC timestamp is in the off-peak window.
    Mirrors is_off_peak() so aggregates match per-record costs."""
    from sqlalchemy import Integer, case, cast, func, or_
    hour = cast(func.strftime('%H', created_at_col), Integer)
    weekday = func.strftime('%w', created_at_col)  # 0 = Sunday
    return case((or_(weekday.in_(['0', '6']), hour < 12, hour >= 18), 1), else_=0)


def format_usd(value):
    if value is None:
        return '—'
    if value == 0:
        return '$0'
    if value < 0.01:
        return f'${value:.4f}'
    return f'${value:,.2f}'
