"""API blueprint — key management, validation, and metrics ingestion.

Routes used by the Vivus translation proxy:
  POST /api/v1/keys/validate   — check an API key, return user info
  POST /api/v1/metrics         — ingest usage telemetry from the proxy
  POST/GET /api/v1/sessions    — store / list CLI session bundles
  GET  /api/v1/sessions/<id>   — fetch one session bundle

Routes used by the portal UI:
  GET/POST /keys               — list / create API keys
  POST /keys/<id>/revoke       — revoke a key
"""

from datetime import datetime, timezone, timedelta
import base64
import binascii
import os
import re
from flask import Blueprint, render_template, redirect, url_for, flash, request, jsonify, current_app
from flask_login import login_required, current_user
from models import (
    db, ApiKey, UsageRecord, SiteSettings, CloudProvider, ToolCall,
    OAuthAuthCode, OAuthToken, OAUTH_ALLOWED_CLIENT_IDS, OAUTH_GRANTED_SCOPE, Feedback,
    EventRecord, TraceSpan, TraceLog, Group, User, GROUP_CAPABILITIES, utc_iso,
    SessionBundle,
)

api_bp = Blueprint('api', __name__, template_folder='templates')


# Per-user "cloud subagents" feature. When enabled for a user, the CLI routes
# all subagents to the chosen off-box cloud model (so fan-out parallelizes
# without contending for the single local GPU). The first entry is the default
# offered in the admin UI. Keep in sync with the proxy's cloud model table.
CLOUD_SUBAGENT_FLAG = 'vivus_cloud_subagent_model'
CLOUD_SUBAGENT_MODELS = [
    'minimax-m3:cloud',
    'qwen3-coder-next:cloud',
    'glm-5.2:cloud',
    'deepseek-v4-pro:cloud',
    'kimi-k2.7-code:cloud',
]

# Group default main model. The CLI uses it when the user hasn't picked a model
# with /model (and VIVUS_MODEL isn't set); see getVivusDefaultModel in the CLI.
# Lives in group.feature_flags; a per-user feature flag of the same key wins.
DEFAULT_MODEL_FLAG = 'vivus_default_model'

# Per-agent-type model configuration. The CLI reads this map (key in the
# delivered feature flags) and resolves each agent's model from it, overriding
# the baked task-aligned defaults. Keys are the CLI's agent-type identifiers.
AGENT_MODELS_FLAG = 'vivus_agent_models'

# Known agent types shown in the group editor, with the CLI's baked default
# (for reference) and a human label. Built-ins + the proxy agents.json agents.
KNOWN_AGENT_TYPES = [
    ('general-purpose', 'General purpose (default fan-out agent)', 'minimax-m3:cloud'),
    ('Explore', 'Explore — fast read-only codebase search', 'deepseek-v4-flash:cloud'),
    ('Plan', 'Plan — planning / reasoning', 'deepseek-v4-pro:cloud'),
    ('verification', 'Verification — careful checking', 'deepseek-v4-pro:cloud'),
    ('vivus-guide', 'Vivus guide — docs Q&A', 'deepseek-v4-flash:cloud'),
    ('statusline-setup', 'Statusline setup — config script', 'qwen3-coder-next:cloud'),
    ('coder', 'Coder — code editing', 'qwen3-coder-next:cloud'),
    ('explorer', 'Explorer — filesystem search', 'deepseek-v4-flash:cloud'),
    ('reviewer', 'Reviewer — code review', 'kimi-k2.7-code:cloud'),
    ('writer', 'Writer — file creation', 'qwen3-coder-next:cloud'),
    # Not a subagent: the auto-mode permission classifier. Blank = classify on
    # the main loop model. It is awaited inline before each gated tool runs, so
    # a faster model cuts real wait — but it is judging whether a command is
    # safe to auto-approve, so a weaker one is a security tradeoff, not a free win.
    ('auto-mode-classifier', 'Auto-mode classifier — permission safety check (blank = main model)', ''),
]


def _available_model_names():
    """Best-effort list of model names the proxy/Ollama can serve, for the
    group-editor dropdowns. Falls back to the curated cloud list on error."""
    import requests as _requests
    names = []
    try:
        import app as _app  # OLLAMA_API_URL + ollama_headers live in app.py
        resp = _requests.get(f'{_app.OLLAMA_API_URL}/tags',
                             headers=_app.ollama_headers(), timeout=3)
        if resp.ok:
            data = resp.json() or {}
            names = sorted({m.get('name') for m in data.get('models', []) if m.get('name')})
    except Exception:
        names = []
    if not names:
        names = list(CLOUD_SUBAGENT_MODELS)
    import app as _app
    names.extend(model['name'] for model in _app.colibri_catalog()['models'])
    return sorted(set(names))


_CLOUD_MODEL_ID = re.compile(r'^[a-z0-9][a-z0-9._\-/]*(?::[a-z0-9._\-]+)?(?::|-)cloud$', re.IGNORECASE)


def _cloud_catalog_model_ids():
    """Ollama Cloud chat models from the proxy's price table, as Ollama model
    IDs ("deepseek-v4.1-flash" → "deepseek-v4.1-flash:cloud", "gpt-oss:120b" →
    "gpt-oss:120b-cloud"). Embedding-only rows (no output price) are skipped."""
    from pricing import get_price_table
    ids = []
    for name, entry in (get_price_table() or {}).items():
        if not isinstance(entry, dict) or entry.get('output') is None:
            continue
        ids.append(f'{name}-cloud' if ':' in name else f'{name}:cloud')
    return sorted(set(ids))


def _model_choices():
    """(installed, cloud_addable) for the group editor's dropdowns."""
    installed = _available_model_names()
    installed_set = set(installed)
    cloud_addable = [m for m in _cloud_catalog_model_ids() if m not in installed_set]
    return installed, cloud_addable


def _pull_missing_cloud_models(models):
    """Pull any Ollama Cloud model in `models` that isn't installed yet (a tiny
    manifest, no weights). Returns (pulled, failed[(model, reason)])."""
    import requests as _requests
    import app as _app
    installed = set(_available_model_names())
    pulled, failed = [], []
    for model in sorted({m for m in models if m and m not in installed and _CLOUD_MODEL_ID.match(m)}):
        try:
            resp = _requests.post(f'{_app.OLLAMA_API_URL}/pull', json={'model': model, 'stream': False},
                                  headers=_app.ollama_headers(), timeout=90)
            data = resp.json() if resp.content else {}
            if resp.ok and data.get('status') == 'success':
                pulled.append(model)
            else:
                failed.append((model, data.get('error') or f'HTTP {resp.status_code}'))
        except (_requests.RequestException, ValueError) as exc:
            failed.append((model, str(exc)))
    return pulled, failed


def _cloud_model_names():
    """Installed models that are cloud-hosted rather than local weights, for
    the "fallback cloud subagent model" dropdowns. Cloud models aren't
    literally size 0 (Ollama reports a few hundred bytes for the manifest
    pointer, e.g. 293-362), but that's under 1 MB vs. multi-GB for every real
    local model — same convention the Models page's "0.0 MB" display relies
    on (rounds to 0.0 at 1 decimal). Falls back to the curated list on
    error/empty."""
    import requests as _requests
    names = []
    try:
        import app as _app
        resp = _requests.get(f'{_app.OLLAMA_API_URL}/tags',
                             headers=_app.ollama_headers(), timeout=3)
        if resp.ok:
            data = resp.json() or {}
            names = sorted({
                m.get('name') for m in data.get('models', [])
                if m.get('name') and (m.get('size') or 0) < 1024 * 1024
            })
    except Exception:
        names = []
    if not names:
        names = list(CLOUD_SUBAGENT_MODELS)
    return names


def _merged_feature_flags(user):
    """Compose the feature flags delivered to the CLI for a user.

    Precedence (later wins): group.feature_flags → group.agent_models (as
    AGENT_MODELS_FLAG) → user.feature_flags (per-user overrides, incl. a
    per-user AGENT_MODELS_FLAG that merges on top of the group's per-agent map).

    CLOUD_SUBAGENT_FLAG is group-only (no admin UI sets it per-user anymore) —
    stripped from user_flags so a stale per-user value from before that change
    can't silently keep overriding the group's setting.
    """
    flags = {}
    group = getattr(user, 'group', None) if user else None
    if group:
        if group.feature_flags:
            flags.update(group.feature_flags)
        if group.agent_models:
            flags[AGENT_MODELS_FLAG] = dict(group.agent_models)

    user_flags = dict((user.feature_flags or {})) if user else {}
    user_flags.pop(CLOUD_SUBAGENT_FLAG, None)
    # Merge a per-user agent map ON TOP of the group's (per-agent granularity).
    user_agent_models = user_flags.pop(AGENT_MODELS_FLAG, None)
    if isinstance(user_agent_models, dict):
        merged = dict(flags.get(AGENT_MODELS_FLAG, {}))
        merged.update(user_agent_models)
        flags[AGENT_MODELS_FLAG] = merged
    # Remaining user-level flags override group-level keys.
    flags.update(user_flags)
    # Drop an empty agent map so the CLI cleanly falls back to baked defaults.
    if AGENT_MODELS_FLAG in flags and not flags[AGENT_MODELS_FLAG]:
        flags.pop(AGENT_MODELS_FLAG, None)
    return flags


def _user_from_request():
    """Resolve the calling user from an x-api-key header or OAuth bearer token.

    Mirrors the dual-auth resolution used by the feedback endpoints — the proxy
    forwards whichever credential the CLI used. Returns a User or None.
    """
    raw_key = request.headers.get('x-api-key') or ''
    api_key_obj = ApiKey.lookup(raw_key) if raw_key else None
    if api_key_obj:
        return api_key_obj.user
    auth_header = request.headers.get('Authorization', '')
    if auth_header.lower().startswith('bearer '):
        token_obj = OAuthToken.lookup_access(auth_header[7:].strip())
        if token_obj:
            from models import User
            return User.query.get(token_obj.user_id)
    return None


# ---------------------------------------------------------------------------
# Portal UI — API key management
# ---------------------------------------------------------------------------

@api_bp.route('/keys', methods=['GET', 'POST'])
@login_required
def keys():
    if request.method == 'POST':
        name = request.form.get('key_name', '').strip() or 'default'
        raw_key, key_hash, key_prefix = ApiKey.generate_key()
        api_key = ApiKey(
            user_id=current_user.id,
            name=name,
            key_hash=key_hash,
            key_prefix=key_prefix,
        )
        db.session.add(api_key)
        db.session.commit()
        # Show the raw key exactly once
        flash(f'API key created. Copy it now — it will not be shown again: {raw_key}', 'success')
        return redirect(url_for('api.keys'))

    user_keys = current_user.api_keys.order_by(ApiKey.created_at.desc()).all()
    return render_template('keys.html', keys=user_keys)


@api_bp.route('/keys/<int:key_id>/revoke', methods=['POST'])
@login_required
def revoke_key(key_id):
    api_key = ApiKey.query.get_or_404(key_id)
    if api_key.user_id != current_user.id and not current_user.is_admin:
        flash('Not authorized.', 'danger')
        return redirect(url_for('api.keys'))
    api_key.is_active = False
    db.session.commit()
    flash(f'Key "{api_key.name}" revoked.', 'info')
    return redirect(url_for('api.keys'))


# ---------------------------------------------------------------------------
# Proxy-facing API — key validation
# ---------------------------------------------------------------------------

@api_bp.route('/api/v1/keys/validate', methods=['POST'])
def validate_key():
    """Called by server.mjs on every request to authenticate the API key.

    Expects JSON: {"key": "sk-vivus-..."}
    Returns 200 with user info or 401.
    """
    data = request.get_json(silent=True) or {}
    raw_key = data.get('key', '')

    if not raw_key:
        return jsonify({'valid': False, 'error': 'Missing key'}), 401

    api_key = ApiKey.lookup(raw_key)
    if not api_key:
        return jsonify({'valid': False, 'error': 'Invalid or revoked key'}), 401

    user = api_key.user
    if not user.is_active:
        return jsonify({'valid': False, 'error': 'User disabled'}), 401

    # Update last-used timestamp
    api_key.last_used_at = datetime.now(timezone.utc)
    db.session.commit()

    return jsonify({
        'valid': True,
        'user_id': user.id,
        'username': user.username,
        'is_admin': user.is_admin,
        'key_id': api_key.id,
    })


# ---------------------------------------------------------------------------
# Proxy-facing API — metrics / telemetry ingestion
# ---------------------------------------------------------------------------

@api_bp.route('/api/v1/metrics', methods=['POST'])
def ingest_metrics():
    """Called by server.mjs after each completed request to record usage.

    Expects JSON:
    {
      "key": "sk-vivus-...",
      "model": "qwen3.5:35b",
      "tier": "default",
      "prompt_tokens": 1234,
      "completion_tokens": 567,
      "total_tokens": 1801,
      "duration_ms": 4500,
      "endpoint": "/v1/messages"
    }
    """
    data = request.get_json(silent=True) or {}
    raw_key = data.get('key', '')

    api_key = ApiKey.lookup(raw_key) if raw_key else None
    if not api_key:
        # Accept metrics even if key is unknown — don't block on this
        return jsonify({'ok': True, 'warning': 'unknown key'}), 200

    # Normalize list fields to comma-separated strings
    tool_names_raw = data.get('tool_names')
    tool_names = ','.join(tool_names_raw) if isinstance(tool_names_raw, list) else (tool_names_raw or None)
    tools_avail_raw = data.get('tools_available')
    tools_available = ','.join(tools_avail_raw) if isinstance(tools_avail_raw, list) else (tools_avail_raw or None)
    salvaged_tools_raw = data.get('salvaged_tools')
    salvaged_tools = ','.join(salvaged_tools_raw) if isinstance(salvaged_tools_raw, list) else (salvaged_tools_raw or None)
    raw_text = data.get('raw_text')
    if isinstance(raw_text, str) and len(raw_text) > 20000:
        raw_text = raw_text[:20000] + '\n…(truncated)'

    # Auto-mode classifier's own side-query: this row IS a classify_result
    # call, captured (action='classify') only when CAPTURE_TOOL_DETAILS=1.
    # target is 'deny'/'allow' — see normalizeToolCall in server.mjs.
    tool_calls_raw = data.get('tool_calls')
    classifier_denied = isinstance(tool_calls_raw, list) and any(
        isinstance(tc, dict) and tc.get('action') == 'classify' and tc.get('target') == 'deny'
        for tc in tool_calls_raw
    )

    record = UsageRecord(
        user_id=api_key.user_id,
        api_key_id=api_key.id,
        model=data.get('model', 'unknown'),
        tier=data.get('tier', 'default'),
        prompt_tokens=data.get('prompt_tokens', 0),
        completion_tokens=data.get('completion_tokens', 0),
        total_tokens=data.get('total_tokens', 0),
        duration_ms=data.get('duration_ms', 0),
        endpoint=data.get('endpoint', ''),
        stop_reason=data.get('stop_reason'),
        tool_names=tool_names,
        tools_available=tools_available,
        tool_round=data.get('tool_round', 0),
        query_summary=(data.get('query_summary') or '')[:500] or None,
        error=data.get('error'),
        messages_sent=data.get('messages_sent', 0),
        prompt_budget_dropped=data.get('prompt_budget_dropped', 0),
        session_id=(data.get('session_id') or None),
        salvaged=bool(data.get('salvaged')),
        salvaged_tools=salvaged_tools,
        raw_text=(raw_text or None),
        classifier_denied=classifier_denied,
    )
    db.session.add(record)
    db.session.flush()  # assign record.id before linking tool calls

    # Optional captured tool details (proxy sends these only with
    # CAPTURE_TOOL_DETAILS=1). Already redacted + size-capped upstream; we
    # additionally hard-cap each field here as defense in depth.
    tool_calls = data.get('tool_calls')
    if isinstance(tool_calls, list):
        FIELD_CAP = 16000

        def _cap(v):
            if v is None:
                return None
            s = v if isinstance(v, str) else str(v)
            return s[:FIELD_CAP] if len(s) > FIELD_CAP else s

        for i, tc in enumerate(tool_calls[:50]):
            if not isinstance(tc, dict) or not tc.get('name'):
                continue
            db.session.add(ToolCall(
                usage_record_id=record.id,
                seq=i,
                tool_use_id=(str(tc.get('id'))[:100] if tc.get('id') else None),
                name=str(tc.get('name'))[:80],
                action=(str(tc.get('action'))[:20] if tc.get('action') else None),
                target=_cap(tc.get('target')),
                command=_cap(tc.get('command')),
                old_text=_cap(tc.get('old_text')),
                new_text=_cap(tc.get('new_text')),
                content=_cap(tc.get('content')),
                bytes=int(tc.get('bytes') or 0),
            ))

    # Tool RESULTS — always arrive in a LATER request than the tool_use they
    # answer (the CLI resends full history each turn; the freshest tool_result
    # batch is for calls captured on a PRIOR ingest_metrics call). Correlate by
    # tool_use_id and UPDATE that earlier row rather than inserting a new one.
    # Scoped to this api_key's user so one user's results can never land on
    # another user's row. Only the most recent still-empty match is updated,
    # in case a tool_use_id were ever reused (shouldn't happen, but cheap to
    # guard against clobbering an already-filled-in result).
    tool_results = data.get('tool_results')
    if isinstance(tool_results, list):
        FIELD_CAP = 16000
        for tr in tool_results[:50]:
            if not isinstance(tr, dict) or not tr.get('tool_use_id'):
                continue
            content = tr.get('content')
            if isinstance(content, str) and len(content) > FIELD_CAP:
                content = content[:FIELD_CAP] + '\n…(truncated)'
            match = (
                ToolCall.query
                .join(UsageRecord, ToolCall.usage_record_id == UsageRecord.id)
                .filter(
                    UsageRecord.user_id == api_key.user_id,
                    ToolCall.tool_use_id == str(tr.get('tool_use_id'))[:100],
                    ToolCall.result_content.is_(None),
                )
                .order_by(ToolCall.id.desc())
                .first()
            )
            if match:
                match.result_content = content
                match.result_is_error = bool(tr.get('is_error'))

    db.session.commit()

    return jsonify({'ok': True}), 200


# ---------------------------------------------------------------------------
# Proxy-facing API — feedback ingestion
# ---------------------------------------------------------------------------

def _bounded_payload_json(inner, limit=600000):
    """Serialize a payload to VALID JSON within `limit` chars.

    Bounds size by trimming the transcript array (dropping the OLDEST messages)
    and/or truncating long string values — NEVER by slicing the JSON string,
    which corrupts it and makes the stored payload unparseable. Always returns
    valid JSON so the admin viewer can render it.
    """
    import json as _json
    try:
        s = _json.dumps(inner, ensure_ascii=False)
    except Exception:
        return _json.dumps({'_error': 'unserializable payload'})
    if len(s) <= limit:
        return s
    # 1) Trim an oversized transcript array (keep the NEWEST messages).
    if isinstance(inner, dict) and isinstance(inner.get('transcript'), list):
        base = {k: v for k, v in inner.items() if k != 'transcript'}
        total = len(inner['transcript'])
        keep = list(inner['transcript'])
        while keep:
            candidate = {**base, 'transcript': keep,
                         '_truncated': f'showing last {len(keep)} of {total} messages'}
            cs = _json.dumps(candidate, ensure_ascii=False)
            if len(cs) <= limit:
                return cs
            keep = keep[max(1, len(keep) // 4):]  # drop oldest ~25%, converge fast
        inner = base  # transcript can't fit at all — fall through to value capping

    # 2) Recursively cap long string values anywhere in the structure. This
    #    handles payloads with NO transcript array (e.g. bloated by embedded
    #    tool schemas / system context) that the step above can't shrink.
    def _shrink(obj, budget):
        if isinstance(obj, str):
            return obj if len(obj) <= budget else obj[:budget] + '…(truncated)'
        if isinstance(obj, list):
            return [_shrink(x, budget) for x in obj]
        if isinstance(obj, dict):
            return {k: _shrink(v, budget) for k, v in obj.items()}
        return obj
    for cap in (8000, 2000, 500, 100):
        shrunk = _shrink(inner, cap)
        if isinstance(shrunk, dict):
            shrunk = {**shrunk, '_truncated': f'string values capped at {cap} chars'}
        cs = _json.dumps(shrunk, ensure_ascii=False)
        if len(cs) <= limit:
            return cs

    # 3) Last resort: a VALID JSON object carrying a bounded raw excerpt as a
    #    string value (json.dumps escapes it, so the result stays parseable).
    return _json.dumps({
        '_truncated': 'payload too large to store structured; raw excerpt only',
        '_raw_excerpt': s[:limit - 200],
    }, ensure_ascii=False)


@api_bp.route('/api/v1/feedback', methods=['POST'])
def ingest_feedback():
    """Called by the proxy when a user submits /feedback or /bug in the CLI.

    The CLI sends { "content": "<json-string>" } where the inner JSON has
    shape { description, platform, version, gitRepo, message_count, datetime,
    transcript, ... }. The user's actual feedback text is `description`.
    Returns { feedback_id } — the CLI treats a missing feedback_id as failure.
    """
    import json as _json
    data = request.get_json(silent=True) or {}

    # Unwrap the CLI envelope: the real payload is a JSON string in `content`.
    inner = {}
    content = data.get('content')
    if isinstance(content, str) and content:
        try:
            inner = _json.loads(content)
        except (ValueError, TypeError):
            inner = {}
    elif isinstance(content, dict):
        inner = content
    # Some callers may post the payload directly (no envelope).
    if not inner:
        inner = data

    # The user's feedback text lives in `description`.
    comment = (inner.get('description') or inner.get('comment') or inner.get('feedback') or '')[:4000]
    category = (inner.get('category') or inner.get('type') or 'feedback')[:20]

    # Resolve the submitting user from the forwarded API key.
    raw_key = (
        request.headers.get('x-api-key')
        or inner.get('api_key')
        or data.get('api_key')
        or ''
    )
    api_key_obj = ApiKey.lookup(raw_key) if raw_key else None
    user_id = api_key_obj.user_id if api_key_obj else None
    key_prefix = api_key_obj.key_prefix if api_key_obj else None

    # Fall back to the OAuth bearer token for OAuth-authenticated users.
    if user_id is None:
        auth_header = request.headers.get('Authorization', '')
        if auth_header.lower().startswith('bearer '):
            token_obj = OAuthToken.lookup_access(auth_header[7:].strip())
            if token_obj:
                user_id = token_obj.user_id

    # Store the full inner payload (transcript, env, version) for admin review.
    payload_str = _bounded_payload_json(inner)

    record = Feedback(
        user_id=user_id,
        category=category,
        comment=comment,
        payload=payload_str,
        key_prefix=key_prefix,
    )
    db.session.add(record)
    db.session.commit()

    return jsonify({'feedback_id': f'fb_{record.id}', 'ok': True}), 200


# ---------------------------------------------------------------------------
# Proxy-facing API — CLI product / behavioral event ingestion
# ---------------------------------------------------------------------------

@api_bp.route('/api/v1/events', methods=['POST'])
def ingest_events():
    """Ingest a batch of CLI product events forwarded by the proxy.

    The CLI's portal event sink (VIVUS_CODE_ENABLE_EVENT_LOGGING=1) batches
    tengu_* events and POSTs them to the proxy, which forwards here. Body:
      { client, run_id, user_id (CLI device id), events: [ {event, timestamp, metadata} ] }
    Auth (x-api-key or OAuth bearer, forwarded by the proxy) resolves the
    portal user when available. Always returns 200 so the CLI never blocks.
    """
    import json as _json
    data = request.get_json(silent=True) or {}
    events = data.get('events')
    if not isinstance(events, list) or not events:
        return jsonify({'ok': True, 'stored': 0}), 200

    user = _user_from_request()
    user_id = user.id if user else None
    raw_key = request.headers.get('x-api-key') or ''
    api_key_obj = ApiKey.lookup(raw_key) if raw_key else None
    key_prefix = api_key_obj.key_prefix if api_key_obj else None

    run_id = data.get('run_id') or None
    device_id = data.get('user_id') or None
    client = (data.get('client') or 'vivus-cli')[:40]

    stored = 0
    for ev in events[:500]:
        if not isinstance(ev, dict):
            continue
        name = ev.get('event')
        if not name:
            continue

        ts = ev.get('timestamp')
        client_ts = None
        if isinstance(ts, (int, float)):
            try:
                client_ts = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
            except (ValueError, OverflowError, OSError):
                client_ts = None

        meta = ev.get('metadata')
        try:
            meta_str = _json.dumps(meta, ensure_ascii=False)[:8000] if meta is not None else None
        except (TypeError, ValueError):
            meta_str = None

        db.session.add(EventRecord(
            user_id=user_id,
            event=str(name)[:120],
            run_id=(str(run_id)[:64] if run_id else None),
            device_id=(str(device_id)[:64] if device_id else None),
            client=client,
            metadata_json=meta_str,
            client_ts=client_ts,
            key_prefix=key_prefix,
        ))
        stored += 1

    db.session.commit()
    return jsonify({'ok': True, 'stored': stored}), 200


# ---------------------------------------------------------------------------
# Proxy-facing API — OpenTelemetry (OTLP/JSON) ingestion
# ---------------------------------------------------------------------------

_OTLP_ATTR_CAP = 16000  # per-attribute-value char cap (defense in depth)


def _safe_int(v):
    """Parse an OTLP numeric field (often a string-encoded int64) to int|None."""
    if v is None:
        return None
    try:
        return int(v)
    except (ValueError, TypeError):
        return None


def _otlp_value(v):
    """Decode a single OTLP AnyValue object into a Python scalar/list/dict."""
    if not isinstance(v, dict):
        return v
    if 'stringValue' in v:
        return v['stringValue']
    if 'intValue' in v:
        try:
            return int(v['intValue'])
        except (ValueError, TypeError):
            return v['intValue']
    if 'doubleValue' in v:
        return v['doubleValue']
    if 'boolValue' in v:
        return bool(v['boolValue'])
    if 'arrayValue' in v:
        vals = (v['arrayValue'] or {}).get('values', []) or []
        return [_otlp_value(x) for x in vals]
    if 'kvlistValue' in v:
        return _otlp_attrs_to_dict((v['kvlistValue'] or {}).get('values', []))
    return None


def _otlp_attrs_to_dict(attr_list):
    """Convert an OTLP attribute list [{key, value}] into a flat dict."""
    out = {}
    if not isinstance(attr_list, list):
        return out
    for kv in attr_list:
        if not isinstance(kv, dict):
            continue
        k = kv.get('key')
        if not k:
            continue
        val = _otlp_value(kv.get('value'))
        if isinstance(val, str) and len(val) > _OTLP_ATTR_CAP:
            val = val[:_OTLP_ATTR_CAP] + f'…(+{len(val) - _OTLP_ATTR_CAP} chars)'
        out[k] = val
    return out


def _otlp_session_id(attrs):
    """Best-effort session/run id from common attribute keys."""
    for k in ('session.id', 'session_id', 'sessionId', 'run_id', 'conversation.id'):
        v = attrs.get(k)
        if v:
            return str(v)[:64]
    return None


@api_bp.route('/api/v1/otlp/traces', methods=['POST'])
def ingest_otlp_traces():
    """Ingest an OTLP/JSON trace export forwarded by the proxy (/v1/traces)."""
    import json as _json
    data = request.get_json(silent=True) or {}
    user = _user_from_request()
    user_id = user.id if user else None
    raw_key = request.headers.get('x-api-key') or ''
    api_key_obj = ApiKey.lookup(raw_key) if raw_key else None
    key_prefix = api_key_obj.key_prefix if api_key_obj else None

    stored = 0
    for rs in (data.get('resourceSpans') or [])[:200]:
        res_attrs = _otlp_attrs_to_dict((rs.get('resource') or {}).get('attributes', []))
        for ss in (rs.get('scopeSpans') or [])[:200]:
            for sp in (ss.get('spans') or [])[:1000]:
                attrs = _otlp_attrs_to_dict(sp.get('attributes', []))
                merged_for_session = {**res_attrs, **attrs}
                start_ns = _safe_int(sp.get('startTimeUnixNano'))
                end_ns = _safe_int(sp.get('endTimeUnixNano'))
                dur_ms = None
                if start_ns and end_ns and end_ns >= start_ns:
                    dur_ms = int((end_ns - start_ns) / 1_000_000)
                status = sp.get('status') or {}
                try:
                    attrs_str = _json.dumps(attrs, ensure_ascii=False)[:120000]
                except (TypeError, ValueError):
                    attrs_str = None
                db.session.add(TraceSpan(
                    trace_id=str(sp.get('traceId') or '')[:40],
                    span_id=str(sp.get('spanId') or '')[:24],
                    parent_span_id=(str(sp.get('parentSpanId'))[:24] if sp.get('parentSpanId') else None),
                    name=str(sp.get('name') or '')[:120],
                    span_type=(str(attrs.get('span.type'))[:40] if attrs.get('span.type') else None),
                    start_ns=start_ns,
                    end_ns=end_ns,
                    duration_ms=dur_ms,
                    status_code=_safe_int(status.get('code')),
                    user_id=user_id,
                    session_id=_otlp_session_id(merged_for_session),
                    attributes_json=attrs_str,
                    key_prefix=key_prefix,
                ))
                stored += 1

    db.session.commit()
    return jsonify({'ok': True, 'stored': stored}), 200


@api_bp.route('/api/v1/otlp/logs', methods=['POST'])
def ingest_otlp_logs():
    """Ingest an OTLP/JSON log export forwarded by the proxy (/v1/logs)."""
    import json as _json
    data = request.get_json(silent=True) or {}
    user = _user_from_request()
    user_id = user.id if user else None
    raw_key = request.headers.get('x-api-key') or ''
    api_key_obj = ApiKey.lookup(raw_key) if raw_key else None
    key_prefix = api_key_obj.key_prefix if api_key_obj else None

    stored = 0
    for rl in (data.get('resourceLogs') or [])[:200]:
        res_attrs = _otlp_attrs_to_dict((rl.get('resource') or {}).get('attributes', []))
        for sl in (rl.get('scopeLogs') or [])[:200]:
            for lr in (sl.get('logRecords') or [])[:1000]:
                attrs = _otlp_attrs_to_dict(lr.get('attributes', []))
                body = _otlp_value(lr.get('body'))
                if not isinstance(body, str):
                    try:
                        body = _json.dumps(body, ensure_ascii=False)
                    except (TypeError, ValueError):
                        body = str(body)
                if body and len(body) > 120000:
                    body = body[:120000]
                try:
                    attrs_str = _json.dumps(attrs, ensure_ascii=False)[:120000]
                except (TypeError, ValueError):
                    attrs_str = None
                db.session.add(TraceLog(
                    trace_id=(str(lr.get('traceId'))[:40] if lr.get('traceId') else None),
                    span_id=(str(lr.get('spanId'))[:24] if lr.get('spanId') else None),
                    severity=(str(lr.get('severityText'))[:20] if lr.get('severityText') else None),
                    body=body,
                    attributes_json=attrs_str,
                    time_ns=_safe_int(lr.get('timeUnixNano')),
                    user_id=user_id,
                    session_id=_otlp_session_id({**res_attrs, **attrs}),
                    key_prefix=key_prefix,
                ))
                stored += 1

    db.session.commit()
    return jsonify({'ok': True, 'stored': stored}), 200


@api_bp.route('/api/v1/otlp/metrics', methods=['POST'])
def ingest_otlp_metrics():
    """Accept (and currently drop) OTLP metric exports so the exporter gets a
    clean 200. Usage metrics are already captured via /api/v1/metrics."""
    return jsonify({'ok': True}), 200


@api_bp.route('/api/v1/transcript_share', methods=['POST'])
def ingest_transcript_share():
    """Called by the proxy when a user shares their session transcript from the
    feedback survey ("vote 1-4" → "share transcript?").

    The CLI sends { content: "<json-string>", appearance_id }. The inner JSON
    has { trigger, version, platform, transcript, ... }. Stored as a feedback
    row with category 'transcript_share'. Returns { transcript_id }.
    """
    import json as _json
    data = request.get_json(silent=True) or {}

    inner = {}
    content = data.get('content')
    if isinstance(content, str) and content:
        try:
            inner = _json.loads(content)
        except (ValueError, TypeError):
            inner = {}
    elif isinstance(content, dict):
        inner = content

    trigger = (inner.get('trigger') or 'transcript_share')[:40]

    raw_key = request.headers.get('x-api-key') or ''
    api_key_obj = ApiKey.lookup(raw_key) if raw_key else None
    user_id = api_key_obj.user_id if api_key_obj else None
    key_prefix = api_key_obj.key_prefix if api_key_obj else None
    if user_id is None:
        auth_header = request.headers.get('Authorization', '')
        if auth_header.lower().startswith('bearer '):
            token_obj = OAuthToken.lookup_access(auth_header[7:].strip())
            if token_obj:
                user_id = token_obj.user_id

    payload_str = _bounded_payload_json(inner)

    record = Feedback(
        user_id=user_id,
        category='transcript_share',
        comment=f'Transcript share ({trigger})',
        payload=payload_str,
        key_prefix=key_prefix,
    )
    db.session.add(record)
    db.session.commit()

    return jsonify({'transcript_id': f'ts_{record.id}', 'ok': True}), 200


# ---------------------------------------------------------------------------
# Proxy-facing API — per-user feature flags
# ---------------------------------------------------------------------------

@api_bp.route('/api/vivus_cli_feature_flags', methods=['GET'])
def vivus_cli_feature_flags():
    """Called by the proxy's /api/vivus_cli/bootstrap to fetch this user's
    per-user feature flags (e.g. cloud subagents).

    Auth via x-api-key or OAuth bearer — the proxy forwards whichever the CLI
    used. The CLI mirrors the returned flags into its GrowthBook config
    overrides. Unknown caller → empty flags so users fall back to safe local
    defaults (never auto-enabling cloud usage).
    """
    user = _user_from_request()
    flags = _merged_feature_flags(user) if user else {}
    return jsonify({'feature_flags': flags})


# ---------------------------------------------------------------------------
# Portal UI — admin feedback viewer
# ---------------------------------------------------------------------------

def _short_json(obj, limit=300):
    """Compact single-line JSON preview of a tool input/result."""
    import json as _json
    try:
        s = _json.dumps(obj, ensure_ascii=False)
    except Exception:
        s = str(obj)
    s = ' '.join(s.split())
    return s[:limit] + ('…' if len(s) > limit else '')


def _flatten_tool_result(content, limit=600):
    """Tool results may be a string or a list of {type:text,text} blocks."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                parts.append(b.get('text') or b.get('content') or '')
            elif isinstance(b, str):
                parts.append(b)
        text = '\n'.join(p for p in parts if p)
    else:
        text = '' if content is None else str(content)
    text = text.strip()
    return text[:limit] + ('…' if len(text) > limit else '')


def _summarize_message(m):
    """Normalize one transcript message into {role, parts:[(kind, text)]}.

    Handles both flat ({role, content}) and nested ({type, message:{role,content}})
    shapes, and content as a string or a list of typed blocks.
    """
    if not isinstance(m, dict):
        return None
    role = m.get('role')
    content = m.get('content')
    inner = m.get('message')
    if role is None and isinstance(inner, dict):
        role = inner.get('role')
        content = inner.get('content')
    if role is None:
        role = m.get('type')  # 'user' / 'assistant'

    parts = []
    if isinstance(content, str):
        if content.strip():
            parts.append(('text', content.strip()))
    elif isinstance(content, list):
        for b in content:
            if isinstance(b, str):
                if b.strip():
                    parts.append(('text', b.strip()))
                continue
            if not isinstance(b, dict):
                continue
            bt = b.get('type')
            if bt == 'text':
                t = (b.get('text') or '').strip()
                if t:
                    parts.append(('text', t))
            elif bt == 'thinking':
                t = (b.get('thinking') or '').strip()
                if t:
                    parts.append(('thinking', t))
            elif bt == 'tool_use':
                name = b.get('name', 'tool')
                parts.append(('tool_use', f"{name}({_short_json(b.get('input', {}))})"))
            elif bt == 'tool_result':
                parts.append(('tool_result', _flatten_tool_result(b.get('content'))))
            elif bt == 'image':
                parts.append(('text', '[image]'))
    if not parts:
        return None
    return {'role': role or 'unknown', 'parts': parts}


def _recover_partial_json(payload_str):
    """Recover the valid leading portion of a JSON object truncated mid-stream.

    Legacy feedback rows (stored before _bounded_payload_json) were size-capped
    by slicing the serialized JSON at a fixed byte limit. That slice cuts through
    whatever value was mid-write — typically a long embedded string such as
    ``rawTranscriptJsonl`` — leaving an unterminated string and unbalanced
    brackets, so the whole payload fails to parse. This scans the prefix,
    tracking the furthest point at which the structure could be validly closed
    (just after a complete array element or object key/value pair), closes the
    still-open containers there, and parses that. Returns
    (obj, recovered_char_count) on success or (None, 0) otherwise.
    """
    import json as _json
    stack = []            # each entry: ['{' | '[', state]
    in_str = False
    esc = False
    best = None           # (truncate_index, closing_bracket_string)

    def _mark(idx):
        nonlocal best
        closers = ''.join('}' if c[0] == '{' else ']' for c in reversed(stack))
        best = (idx, closers)

    i, n = 0, len(payload_str)
    while i < n:
        ch = payload_str[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
                if stack:
                    top = stack[-1]
                    if top[0] == '{':
                        # A string in 'key' position is an object key (we cannot
                        # close right after it); in 'value' position it's a value.
                        if top[1] == 'key':
                            top[1] = 'colon'
                        elif top[1] == 'value':
                            top[1] = 'comma'
                            _mark(i + 1)
                    else:
                        top[1] = 'comma'
                        _mark(i + 1)
                else:
                    _mark(i + 1)
            i += 1
            continue
        if ch in ' \t\r\n':
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch in '{[':
            stack.append([ch, 'key' if ch == '{' else 'value'])
            i += 1
            continue
        if ch in '}]':
            if stack:
                stack.pop()
            if stack:
                stack[-1][1] = 'comma'
            i += 1
            _mark(i)
            continue
        if ch == ':':
            if stack and stack[-1][0] == '{' and stack[-1][1] == 'colon':
                stack[-1][1] = 'value'
            i += 1
            continue
        if ch == ',':
            if stack:
                top = stack[-1]
                top[1] = 'key' if top[0] == '{' else 'value'
            i += 1
            continue
        # Bare literal: number / true / false / null. Consume to its end.
        j = i
        while j < n and payload_str[j] not in ',}]:" \t\r\n':
            j += 1
        if j >= n:
            break  # literal runs to EOF — it may itself be truncated
        if stack:
            stack[-1][1] = 'comma'
        _mark(j)
        i = j

    if best is None:
        return None, 0
    idx, closers = best
    try:
        return _json.loads(payload_str[:idx] + closers), idx
    except Exception:
        return None, 0


def _messages_from_raw_jsonl(payload_str, limit=500):
    """Salvage conversation bubbles from a ``rawTranscriptJsonl`` string value.

    Some feedback payloads (notably large / "client ended early" sessions)
    embed the transcript only as ``rawTranscriptJsonl`` — a JSON string whose
    decoded value is JSONL, one transcript record per line — instead of a
    structured ``transcript`` array. Legacy size-capped rows may also have this
    string truncated mid-stream. Decode the longest valid prefix of the string
    value, split it on real newlines, and summarize each complete record so
    these rows render like the structured ones. Returns a (possibly empty) list
    of ``{role, parts}`` dicts.
    """
    import json as _json
    if not payload_str:
        return []
    key = '"rawTranscriptJsonl"'
    i = payload_str.find(key)
    if i < 0:
        return []
    # Step past the key and its colon to the opening quote of the value.
    q = payload_str.find('"', i + len(key))
    if q < 0:
        return []
    body = payload_str[q + 1:]
    # Cut at the first UNESCAPED closing quote if the value is intact; a
    # truncated value simply runs to end-of-string (no closing quote).
    k, n = 0, len(body)
    while k < n:
        ch = body[k]
        if ch == '\\':
            k += 2
            continue
        if ch == '"':
            body = body[:k]
            break
        k += 1
    # Decode the JSON string body. Truncation only damages the last few chars
    # (a dangling backslash or partial \uXXXX), so trim minimally until it
    # unescapes.
    decoded = None
    for cut in range(0, 8):
        frag = body if cut == 0 else body[:-cut]
        try:
            decoded = _json.loads('"' + frag + '"')
            break
        except Exception:
            continue
    if not decoded:
        return []
    msgs = []
    for line in decoded.split('\n'):
        line = line.strip()
        if not line:
            continue
        try:
            rec = _json.loads(line)
        except Exception:
            continue  # truncated final line / non-JSON noise
        summary = _summarize_message(rec)
        if summary:
            msgs.append(summary)
        if len(msgs) >= limit:
            break
    return msgs


def _parse_feedback_payload(payload_str):
    """Parse a stored feedback payload into displayable meta + conversation."""
    import json as _json
    out = {'meta': {}, 'messages': [], 'raw': payload_str or ''}
    if not payload_str:
        return out

    truncated_note = None
    try:
        data = _json.loads(payload_str)
    except Exception:
        # Invalid JSON — almost always a legacy row capped by slicing the JSON
        # string mid-value. Recover the valid prefix so the surviving fields
        # (scalars, errors[], any complete transcript entries) still render
        # nicely instead of dumping the raw escaped one-line blob.
        data, kept = _recover_partial_json(payload_str)
        if isinstance(data, dict):
            truncated_note = (
                'payload was truncated/corrupted — recovered %d of %d characters; '
                'trailing data (e.g. transcript tail) was dropped'
                % (kept, len(payload_str))
            )
        else:
            # Last resort: regex out top-level scalar meta from the raw text.
            import re as _re
            for k in ('description', 'platform', 'version', 'datetime', 'message_count', 'terminal'):
                mm = _re.search(r'"' + k + r'"\s*:\s*"?([^",}]*)', payload_str)
                if mm and mm.group(1):
                    out['meta'][k] = mm.group(1).strip()
            out['meta']['_truncated'] = 'payload was truncated/corrupted — showing recovered fields only'
            return out

    if not isinstance(data, dict):
        return out
    for k in ('trigger', 'description', 'platform', 'version', 'gitRepo',
              'message_count', 'datetime', '_truncated'):
        if k in data and data[k] not in (None, ''):
            out['meta'][k] = data[k]
    if truncated_note:
        out['meta']['_truncated'] = truncated_note
    try:
        out['raw'] = _json.dumps(data, indent=2, ensure_ascii=False)
    except Exception:
        pass
    transcript = data.get('transcript')
    if isinstance(transcript, list):
        msgs = [_summarize_message(m) for m in transcript]
        out['messages'] = [m for m in msgs if m]
    # Fallback: payloads that carry the conversation only as rawTranscriptJsonl
    # (no structured transcript array) — including truncated legacy rows where
    # that string is the sole surviving conversation data — still render bubbles.
    if not out['messages']:
        out['messages'] = _messages_from_raw_jsonl(payload_str)
    return out


@api_bp.route('/admin/feedback')
@login_required
def admin_feedback():
    if not current_user.has_permission('view_feedback'):
        flash('Admin only.', 'danger')
        return redirect(url_for('api.usage'))
    from models import User
    page = request.args.get('page', 1, type=int)
    category = request.args.get('category', '')
    q = Feedback.query.order_by(Feedback.created_at.desc())
    if category:
        q = q.filter(Feedback.category == category)
    pagination = q.paginate(page=page, per_page=25, error_out=False)
    users = {u.id: u.username for u in User.query.all()}
    parsed = {fb.id: _parse_feedback_payload(fb.payload) for fb in pagination.items}
    return render_template(
        'admin_feedback.html',
        feedbacks=pagination.items,
        pagination=pagination,
        users=users,
        parsed=parsed,
        category_filter=category,
    )


# ---------------------------------------------------------------------------
# Portal UI — CLI product events (telemetry) viewer
# ---------------------------------------------------------------------------

# Human-friendly labels for the feedback-survey rating values.
_RATING_LABELS = {'good': 'Good', 'fine': 'Fine', 'bad': 'Bad', 'dismissed': 'Dismissed'}


@api_bp.route('/admin/events')
@login_required
def admin_events():
    """Browse CLI product events forwarded by the proxy (tengu_* telemetry),
    with a feedback-survey rating summary. Admin sees all; regular users see
    only their own events. Filterable by date range (?preset= or ?start=&end=),
    same scheme as /admin/insights and /usage. Free-text ?q= searches the
    event name, metadata, run/device id, client, and (admin) username."""
    import json as _json
    from sqlalchemy import func, or_
    from models import User

    is_admin = current_user.has_permission('view_events')
    page = request.args.get('page', 1, type=int)
    event_filter = request.args.get('event', '')
    q_text = request.args.get('q', '').strip()
    now = datetime.now(timezone.utc)
    start_dt, end_dt, preset = _insights_date_range(now)
    start_val = start_dt.strftime('%Y-%m-%d') if (start_dt and preset == 'custom') else ''
    end_val = end_dt.strftime('%Y-%m-%d') if (end_dt and preset == 'custom') else ''
    if preset == 'custom':
        date_kwargs = {'start': start_val, 'end': end_val}
    elif preset == 'all':
        date_kwargs = {'preset': 'all'}
    else:
        date_kwargs = {'preset': preset}
    if q_text:
        date_kwargs['q'] = q_text

    def _range(q):
        if start_dt is not None:
            q = q.filter(EventRecord.created_at >= start_dt)
        if end_dt is not None:
            q = q.filter(EventRecord.created_at <= end_dt)
        return q

    def _search(q):
        if not q_text:
            return q
        like = f'%{q_text}%'
        conditions = [
            EventRecord.event.ilike(like),
            EventRecord.metadata_json.ilike(like),
            EventRecord.run_id.ilike(like),
            EventRecord.device_id.ilike(like),
            EventRecord.client.ilike(like),
        ]
        if is_admin:
            matching_user_ids = [u.id for u in User.query.filter(User.username.ilike(like)).all()]
            if matching_user_ids:
                conditions.append(EventRecord.user_id.in_(matching_user_ids))
        return q.filter(or_(*conditions))

    base_q = _search(_range(EventRecord.query))
    if not is_admin:
        base_q = base_q.filter(EventRecord.user_id == current_user.id)

    q = base_q.order_by(EventRecord.id.desc())
    if event_filter:
        q = q.filter(EventRecord.event == event_filter)
    pagination = q.paginate(page=page, per_page=50, error_out=False)

    users = {u.id: u.username for u in User.query.all()}

    # Event-name breakdown (respecting the per-user scope) for the overview +
    # filter chips.
    counts_q = _search(_range(db.session.query(EventRecord.event, func.count(EventRecord.id))))
    if not is_admin:
        counts_q = counts_q.filter(EventRecord.user_id == current_user.id)
    counts = counts_q.group_by(EventRecord.event).order_by(func.count(EventRecord.id).desc()).all()
    total_events = sum(c for _, c in counts)

    runs_q = _search(_range(db.session.query(func.count(func.distinct(EventRecord.run_id)))))
    if not is_admin:
        runs_q = runs_q.filter(EventRecord.user_id == current_user.id)
    distinct_runs = runs_q.scalar() or 0

    # Feedback-survey rating tally: response lives in the metadata of the
    # 'responded' events (event_type == 'responded').
    ratings = {'good': 0, 'fine': 0, 'bad': 0, 'dismissed': 0}
    survey_q = _search(_range(db.session.query(EventRecord.metadata_json).filter(
        EventRecord.event == 'tengu_feedback_survey_event')))
    if not is_admin:
        survey_q = survey_q.filter(EventRecord.user_id == current_user.id)
    for (meta_str,) in survey_q.all():
        try:
            m = _json.loads(meta_str) if meta_str else {}
        except (ValueError, TypeError):
            continue
        if m.get('event_type') == 'responded':
            r = m.get('response')
            if r in ratings:
                ratings[r] += 1
    survey_total = sum(ratings.values())

    # Pretty-print metadata for the visible rows. Also extract the survey
    # rating (response) for feedback-survey rows so the table can show it inline.
    parsed = {}
    survey_resp = {}
    for ev in pagination.items:
        if not ev.metadata_json:
            parsed[ev.id] = ''
            continue
        try:
            m = _json.loads(ev.metadata_json)
            parsed[ev.id] = _json.dumps(m, indent=2, ensure_ascii=False)
            if ev.event == 'tengu_feedback_survey_event' and isinstance(m, dict):
                if m.get('event_type') == 'responded' and m.get('response'):
                    survey_resp[ev.id] = m.get('response')
                elif m.get('event_type'):
                    survey_resp[ev.id] = m.get('event_type')  # appeared / etc.
        except (ValueError, TypeError):
            parsed[ev.id] = ev.metadata_json

    return render_template(
        'admin_events.html',
        events=pagination.items,
        pagination=pagination,
        users=users,
        counts=counts,
        total_events=total_events,
        distinct_runs=distinct_runs,
        ratings=ratings,
        rating_labels=_RATING_LABELS,
        survey_total=survey_total,
        survey_resp=survey_resp,
        event_filter=event_filter,
        q=q_text,
        parsed=parsed,
        is_admin=is_admin,
        preset=preset, start_val=start_val, end_val=end_val, date_kwargs=date_kwargs,
    )


# ---------------------------------------------------------------------------
# Portal UI — aggregate insights from CLI events
# ---------------------------------------------------------------------------

def _tz_offset_minutes():
    """Viewer's UTC offset, from the tz_offset cookie base.html sets.

    Instants are stored UTC, but day/hour buckets and the date pickers are only
    meaningful against the viewer's own calendar — bucketing in UTC puts an
    evening request in the US into tomorrow's bar. Defaults to UTC, which is what
    a browser that hasn't sent the cookie yet gets.
    """
    try:
        return max(-840, min(840, int(request.cookies.get('tz_offset', '0'))))
    except (TypeError, ValueError):
        return 0


def _local_bucket(col, fmt, bin_minutes=None):
    """strftime bucket shifted into the viewer's local day/hour.

    bin_minutes groups within the hour, which SQLite has no native bucket for —
    needed by the sub-day ranges, where per-minute is too fine to read.
    """
    from sqlalchemy import func, Integer

    off = _tz_offset_minutes()
    args = (col, '%+d minutes' % off) if off else (col,)
    if not bin_minutes or bin_minutes <= 1:
        return func.strftime(fmt, *args)
    minute = func.cast(func.strftime('%M', *args), Integer)
    # cast() to floor, not // or / — SQLAlchemy's / is true division, which
    # leaves the minute unbinned (7/5*5 == 7.0).
    binned = func.cast(minute / bin_minutes, Integer) * bin_minutes
    return func.strftime('%Y-%m-%dT%H:', *args).concat(func.printf('%02d', binned))


def _chart_granularity(span_seconds):
    """(strftime fmt, minute bin or None, walk step, label kind) for a window.

    Sized so every preset lands in roughly the 24-60 bar range; the day/hour/week
    thresholds reproduce the previous behaviour for 24h and longer.
    """
    mins = max(1, int(span_seconds // 60))
    for limit, b in ((60, 1), (180, 5), (360, 10), (720, 15)):
        if mins <= limit:
            return '%Y-%m-%dT%H:%M', b, timedelta(minutes=b), 'minute'
    span_days = int(mins // 1440) + 1
    if span_days <= 2:
        return '%Y-%m-%dT%H', None, timedelta(hours=1), 'hour'
    if span_days <= 60:
        return '%Y-%m-%d', None, timedelta(days=1), 'day'
    return '%Y-%W', None, timedelta(weeks=1), 'week'


# Date-range selector. One definition drives both the button row (app.py exposes
# DATE_PRESETS to Jinja) and the window resolution, so the four pages that offer
# a range picker can't drift apart.
DATE_PRESETS = [
    ('30m', '30m'), ('1h', '1h'), ('3h', '3h'), ('6h', '6h'), ('12h', '12h'),
    ('24h', '24h'), ('7d', '7d'), ('14d', '14d'), ('30d', '30d'), ('90d', '90d'),
    ('all', 'All'),
]
PRESET_WINDOWS = {
    '30m': timedelta(minutes=30), '1h': timedelta(hours=1), '3h': timedelta(hours=3),
    '6h': timedelta(hours=6), '12h': timedelta(hours=12), '24h': timedelta(days=1),
    '7d': timedelta(days=7), '14d': timedelta(days=14), '30d': timedelta(days=30),
    '90d': timedelta(days=90),
}


def _insights_date_range(now):
    """Resolve the insights date window from ?start/?end (YYYY-MM-DD) or ?preset.
    Returns (start_dt, end_dt, preset) where a None start means 'all time'."""
    # A picked date means local midnight-to-midnight, not UTC's.
    tz_shift = timedelta(minutes=_tz_offset_minutes())

    def _parse_d(s, end=False):
        try:
            d = datetime.strptime((s or '').strip(), '%Y-%m-%d').replace(tzinfo=timezone.utc)
            if end:
                d = d.replace(hour=23, minute=59, second=59, microsecond=999999)
            return d - tz_shift
        except (ValueError, TypeError):
            return None

    preset = request.args.get('preset', '14d')
    start_dt = _parse_d(request.args.get('start'))
    end_dt = _parse_d(request.args.get('end'), end=True)
    if start_dt or end_dt:
        preset = 'custom'
        end_dt = end_dt or now
        start_dt = start_dt or (end_dt - timedelta(days=14))
    elif preset == 'all':
        start_dt, end_dt = None, now
    else:
        if preset not in PRESET_WINDOWS:
            preset = '14d'
        start_dt, end_dt = now - PRESET_WINDOWS[preset], now
    return start_dt, end_dt, preset


@api_bp.route('/admin/insights')
@login_required
def admin_insights():
    """Aggregate insights from the tengu_* event stream: activity over time, top
    slash commands, skills, errors, models, session stats, and a per-user
    breakdown. Filterable by date range (?preset= or ?start=&end=) and drillable
    to a single user (?user_id=). Admin = all users; user = own."""
    import json as _json
    from collections import Counter, defaultdict
    from datetime import timedelta
    from sqlalchemy import func

    is_admin = current_user.has_permission('view_insights')
    now = datetime.now(timezone.utc)
    start_dt, end_dt, preset = _insights_date_range(now)
    start_val = start_dt.strftime('%Y-%m-%d') if (start_dt and preset == 'custom') else ''
    end_val = end_dt.strftime('%Y-%m-%d') if (end_dt and preset == 'custom') else ''

    # Drill-down: focus a single user (admin only; users are always scoped to self).
    focus_user = None
    focus_user_id = None
    if is_admin:
        _fid = request.args.get('user_id', type=int)
        if _fid:
            focus_user = db.session.get(User, _fid)
            focus_user_id = focus_user.id if focus_user else None

    # Query string carrying the active date filter, so drill links keep the window.
    if preset == 'custom':
        date_kwargs = {'start': start_val, 'end': end_val}
    elif preset == 'all':
        date_kwargs = {'preset': 'all'}
    else:
        date_kwargs = {'preset': preset}

    def _scope(q):
        if not is_admin:
            return q.filter(EventRecord.user_id == current_user.id)
        if focus_user_id:
            return q.filter(EventRecord.user_id == focus_user_id)
        return q

    def _range(q):
        if start_dt is not None:
            q = q.filter(EventRecord.created_at >= start_dt)
        if end_dt is not None:
            q = q.filter(EventRecord.created_at <= end_dt)
        return q

    def _base(q):
        return _range(_scope(q))

    total_events = _base(db.session.query(func.count(EventRecord.id))).scalar() or 0
    distinct_runs = _base(db.session.query(func.count(func.distinct(EventRecord.run_id)))).scalar() or 0

    # Activity chart — granularity adapts to the selected window.
    if start_dt is None:
        chart_start, span_seconds = now - timedelta(days=90), 90 * 86400
    else:
        chart_start = start_dt
        span_seconds = (end_dt - start_dt).total_seconds()
    fmt, bin_minutes, step, gran = _chart_granularity(span_seconds)
    bkt_expr = _local_bucket(EventRecord.created_at, fmt, bin_minutes)
    brows = _range(_scope(db.session.query(
        bkt_expr, func.count(EventRecord.id)
    ))).group_by(bkt_expr).all()
    bmap = {k: c for (k, c) in brows if k}
    activity = []
    tz_shift = timedelta(minutes=_tz_offset_minutes())
    # Walk in local time so labels and keys match the shifted buckets.
    local_cur = chart_start + tz_shift
    if bin_minutes:
        # Must start on a bin boundary or no key will ever match.
        local_cur = local_cur.replace(minute=(local_cur.minute // bin_minutes) * bin_minutes,
                                      second=0, microsecond=0)
    local_end, _guard = (end_dt or now) + tz_shift, 0
    while local_cur <= local_end and _guard < 240:
        if gran == 'minute':
            lbl = local_cur.strftime('%H:%M')
        elif gran == 'hour':
            lbl = local_cur.strftime('%Hh')
        else:
            lbl = local_cur.strftime('%m-%d')
        activity.append({'date': lbl, 'count': bmap.get(local_cur.strftime(fmt), 0)})
        local_cur += step
        _guard += 1
    activity_max = max((a['count'] for a in activity), default=0)

    # Pull metadata for the breakdown events (date + scope filtered).
    def _meta_rows(event_name, limit=20000):
        q = _base(db.session.query(EventRecord.metadata_json)).filter(
            EventRecord.event == event_name
        ).order_by(EventRecord.id.desc()).limit(limit)
        out = []
        for (m,) in q.all():
            if not m:
                continue
            try:
                out.append(_json.loads(m))
            except (ValueError, TypeError):
                continue
        return out

    cmd_counter = Counter()
    for m in _meta_rows('tengu_input_command'):
        c = m.get('input')
        if c:
            cmd_counter[str(c)[:40]] += 1
    top_commands = cmd_counter.most_common(12)

    skill_counter = Counter()
    for m in _meta_rows('tengu_skill_loaded'):
        s = m.get('_PROTO_skill_name') or m.get('skill_name')
        if s:
            skill_counter[str(s)[:60]] += 1
    top_skills = skill_counter.most_common(12)

    model_counter = Counter()
    for m in _meta_rows('tengu_api_query'):
        mod = m.get('model')
        if mod:
            model_counter[str(mod)[:50]] += 1
    top_models = model_counter.most_common(10)

    err_counter = Counter()
    for m in _meta_rows('tengu_unhandled_rejection'):
        err_counter[str(m.get('error_name') or 'unknown')[:50]] += 1
    top_errors = err_counter.most_common(10)
    error_event_total = _base(db.session.query(func.count(EventRecord.id))).filter(
        (EventRecord.event.like('%_error%')) | (EventRecord.event.like('%rejection%')) |
        (EventRecord.event.like('%_failed%'))
    ).scalar() or 0

    sess = {'count': 0, 'cost': 0.0, 'api_ms': 0, 'wall_ms': 0, 'added': 0, 'removed': 0, 'in_tok': 0, 'out_tok': 0}
    for m in _meta_rows('tengu_exit'):
        sess['count'] += 1
        sess['cost'] += float(m.get('last_session_cost') or 0)
        sess['api_ms'] += int(m.get('last_session_api_duration') or 0)
        sess['wall_ms'] += int(m.get('last_session_duration') or 0)
        sess['added'] += int(m.get('last_session_lines_added') or 0)
        sess['removed'] += int(m.get('last_session_lines_removed') or 0)
        sess['in_tok'] += int(m.get('last_session_total_input_tokens') or m.get('last_session_input_tokens') or 0)
        sess['out_tok'] += int(m.get('last_session_total_output_tokens') or m.get('last_session_output_tokens') or 0)

    ratings = {'good': 0, 'fine': 0, 'bad': 0, 'dismissed': 0}
    for m in _meta_rows('tengu_feedback_survey_event'):
        if m.get('event_type') == 'responded' and m.get('response') in ratings:
            ratings[m['response']] += 1

    # Per-user breakdown — who was active in the window (admin, unfocused view).
    by_user = []
    if is_admin and not focus_user_id:
        urows = _range(db.session.query(
            EventRecord.user_id,
            func.count(EventRecord.id),
            func.count(func.distinct(EventRecord.run_id)),
            func.max(EventRecord.created_at),
        )).group_by(EventRecord.user_id).all()
        umap = {u.id: u for u in User.query.all()}
        cbu = defaultdict(lambda: {'cost': 0.0, 'added': 0, 'removed': 0})
        exq = _range(db.session.query(EventRecord.user_id, EventRecord.metadata_json)).filter(
            EventRecord.event == 'tengu_exit'
        ).order_by(EventRecord.id.desc()).limit(20000)
        for uid, mj in exq.all():
            if not mj:
                continue
            try:
                m = _json.loads(mj)
            except (ValueError, TypeError):
                continue
            cbu[uid]['cost'] += float(m.get('last_session_cost') or 0)
            cbu[uid]['added'] += int(m.get('last_session_lines_added') or 0)
            cbu[uid]['removed'] += int(m.get('last_session_lines_removed') or 0)
        for uid, ev, runs, last in urows:
            u = umap.get(uid)
            c = cbu.get(uid, {})
            by_user.append({
                'user_id': uid,
                'username': (u.username if u else ('(anonymous)' if uid is None else 'user %s' % uid)),
                'email': (u.email if u else ''),
                'is_admin': bool(u.is_admin) if u else False,
                'events': ev, 'sessions': runs, 'last': last,
                'cost': c.get('cost', 0.0), 'added': c.get('added', 0), 'removed': c.get('removed', 0),
            })
        by_user.sort(key=lambda x: x['events'], reverse=True)

    return render_template(
        'admin_insights.html',
        total_events=total_events,
        distinct_runs=distinct_runs,
        activity=activity,
        activity_max=activity_max,
        activity_gran=gran,
        top_commands=top_commands,
        top_skills=top_skills,
        top_models=top_models,
        top_errors=top_errors,
        error_event_total=error_event_total,
        sess=sess,
        ratings=ratings,
        rating_labels=_RATING_LABELS,
        is_admin=is_admin,
        by_user=by_user,
        preset=preset,
        start_val=start_val,
        end_val=end_val,
        focus_user=focus_user,
        date_kwargs=date_kwargs,
    )


# Metadata event + keys behind each drillable insight dimension.
_INSIGHT_DETAIL_SPEC = {
    'command': ('tengu_input_command', ['input']),
    'skill': ('tengu_skill_loaded', ['_PROTO_skill_name', 'skill_name']),
    'model': ('tengu_api_query', ['model']),
    'error': ('tengu_unhandled_rejection', ['error_name']),
}


@api_bp.route('/admin/insights/detail')
@login_required
def admin_insights_detail():
    """JSON drill-down: who used a given command/skill/model/error, with when +
    run + client. Honors the same date/user filters as the insights page."""
    import json as _json

    is_admin = current_user.has_permission('view_insights')
    now = datetime.now(timezone.utc)
    start_dt, end_dt, _ = _insights_date_range(now)

    spec = _INSIGHT_DETAIL_SPEC.get(request.args.get('type', ''))
    if not spec:
        return jsonify({'error': 'unknown type'}), 400
    event_name, keys = spec
    value = request.args.get('value', '')

    q = db.session.query(EventRecord).filter(EventRecord.event == event_name)
    if not is_admin:
        q = q.filter(EventRecord.user_id == current_user.id)
    else:
        _fid = request.args.get('user_id', type=int)
        if _fid:
            q = q.filter(EventRecord.user_id == _fid)
    if start_dt is not None:
        q = q.filter(EventRecord.created_at >= start_dt)
    if end_dt is not None:
        q = q.filter(EventRecord.created_at <= end_dt)
    q = q.order_by(EventRecord.id.desc()).limit(1500)

    umap = {u.id: u for u in User.query.all()}
    rows = []
    for r in q.all():
        try:
            m = _json.loads(r.metadata_json or '{}')
        except (ValueError, TypeError):
            m = {}
        v = ''
        for k in keys:
            if m.get(k):
                v = str(m[k])
                break
        # Aggregates truncate the displayed value, so match by prefix.
        if value and v[:len(value)] != value:
            continue
        u = umap.get(r.user_id)
        rows.append({
            'user': (u.username if u else ('(anonymous)' if r.user_id is None else 'user %s' % r.user_id)),
            'user_id': r.user_id,
            'ts': utc_iso(r.created_at),
            'run_id': (r.run_id or '')[:12],
            'client': r.client or '',
            'value': v[:160],
        })
        if len(rows) >= 400:
            break
    return jsonify({'type': request.args.get('type'), 'value': value, 'count': len(rows), 'rows': rows})


# ---------------------------------------------------------------------------
# Portal UI — OpenTelemetry trace viewer
# ---------------------------------------------------------------------------

def _span_attr_preview(attrs):
    """A compact one-line hint for a span row (tool name, model, etc.)."""
    for k in ('tool.name', 'tool_name', 'model', 'hook.name', 'error', 'error.message'):
        v = attrs.get(k)
        if v:
            return f'{k}={v}'
    return ''


@api_bp.route('/admin/traces')
@login_required
def admin_traces():
    """Browse OpenTelemetry traces (span trees) from the CLI deep-tracing
    exporter. Admin = all users; user = own. Free-text ?q= matches any span's
    name, span type, trace id, session id, or attributes within a trace, plus
    (admin) username."""
    import json as _json
    from sqlalchemy import func, or_

    is_admin = current_user.has_permission('view_traces')
    from models import User
    users = {u.id: u.username for u in User.query.all()}

    page = request.args.get('page', 1, type=int)
    per_page = 20
    q_text = request.args.get('q', '').strip()

    def _scope(q):
        return q if is_admin else q.filter(TraceSpan.user_id == current_user.id)

    # Distinct traces ordered by recency (max row id per trace_id). The search
    # filter is applied per-span BEFORE grouping, so a trace is included if
    # ANY of its spans match (e.g. a tool-call argument buried a few levels
    # deep), not just the root span.
    tq = _scope(db.session.query(
        TraceSpan.trace_id, func.max(TraceSpan.id).label('mx')
    ))
    if q_text:
        like = f'%{q_text}%'
        conditions = [
            TraceSpan.name.ilike(like),
            TraceSpan.span_type.ilike(like),
            TraceSpan.trace_id.ilike(like),
            TraceSpan.session_id.ilike(like),
            TraceSpan.attributes_json.ilike(like),
        ]
        if is_admin:
            matching_user_ids = [u.id for u in User.query.filter(User.username.ilike(like)).all()]
            if matching_user_ids:
                conditions.append(TraceSpan.user_id.in_(matching_user_ids))
        tq = tq.filter(or_(*conditions))
    tq = tq.group_by(TraceSpan.trace_id).order_by(func.max(TraceSpan.id).desc())
    total_traces = tq.count()
    trace_rows = tq.limit(per_page).offset((page - 1) * per_page).all()
    trace_ids = [r[0] for r in trace_rows]

    total_spans = _scope(db.session.query(func.count(TraceSpan.id))).scalar() or 0

    traces = []
    if trace_ids:
        all_spans = _scope(TraceSpan.query.filter(TraceSpan.trace_id.in_(trace_ids))).all()
        by_trace = {}
        for s in all_spans:
            by_trace.setdefault(s.trace_id, []).append(s)

        for tid in trace_ids:
            spans = by_trace.get(tid, [])
            by_id = {s.span_id: s for s in spans}
            children = {}
            roots = []
            for s in spans:
                if s.parent_span_id and s.parent_span_id in by_id:
                    children.setdefault(s.parent_span_id, []).append(s)
                else:
                    roots.append(s)
            roots.sort(key=lambda s: (s.start_ns or 0))

            ordered = []  # (span, depth)

            def _walk(node, depth):
                ordered.append((node, depth))
                kids = sorted(children.get(node.span_id, []), key=lambda s: (s.start_ns or 0))
                for k in kids:
                    _walk(k, depth + 1)

            for r in roots:
                _walk(r, 0)

            root = roots[0] if roots else (spans[0] if spans else None)
            root_attrs = {}
            if root and root.attributes_json:
                try:
                    root_attrs = _json.loads(root.attributes_json)
                except (ValueError, TypeError):
                    root_attrs = {}
            error_count = sum(1 for s in spans if s.status_code == 2)

            span_vms = []
            for s, depth in ordered:
                try:
                    attrs = _json.loads(s.attributes_json) if s.attributes_json else {}
                except (ValueError, TypeError):
                    attrs = {}
                span_vms.append({
                    'depth': depth,
                    'name': s.name,
                    'span_type': s.span_type,
                    'duration_ms': s.duration_ms,
                    'status_code': s.status_code,
                    'span_id': s.span_id,
                    'preview': _span_attr_preview(attrs),
                    'attrs_pretty': _json.dumps(attrs, indent=2, ensure_ascii=False) if attrs else '',
                })

            traces.append({
                'trace_id': tid,
                'root_name': root.name if root else '(unknown)',
                'root_duration_ms': root.duration_ms if root else None,
                'start_dt': (datetime.fromtimestamp(root.start_ns / 1e9, tz=timezone.utc)
                             if root and root.start_ns else (root.created_at if root else None)),
                'user': users.get(root.user_id) if root else None,
                'prompt': str(root_attrs.get('user_prompt') or '')[:160],
                'span_count': len(spans),
                'error_count': error_count,
                'spans': span_vms,
            })

    # Pagination shim (lightweight; mirrors what the template expects).
    class _Pg:
        def __init__(self, page, per_page, total):
            self.page = page
            self.per_page = per_page
            self.total = total
            self.pages = max(1, (total + per_page - 1) // per_page)

        def iter_pages(self, **kw):
            return range(1, self.pages + 1)

    pagination = _Pg(page, per_page, total_traces)

    return render_template(
        'admin_traces.html',
        traces=traces,
        pagination=pagination,
        total_traces=total_traces,
        total_spans=total_spans,
        is_admin=is_admin,
        q=q_text,
    )




# ---------------------------------------------------------------------------
# Portal UI — usage analytics dashboard
# ---------------------------------------------------------------------------

@api_bp.route('/usage')
@login_required
def usage():
    """Rich analytics dashboard. Admins see all users; regular users see own data.
    Filterable by date range (?preset= or ?start=&end=), same scheme as /admin/insights.
    Free-text ?q= searches query text, model, tool names, error, stop reason,
    session id, and (admin) username."""
    from sqlalchemy import func, case, cast, String, or_
    from models import User
    from datetime import timedelta

    is_admin = current_user.has_permission('view_usage')
    now = datetime.now(timezone.utc)
    start_dt, end_dt, preset = _insights_date_range(now)
    start_val = start_dt.strftime('%Y-%m-%d') if (start_dt and preset == 'custom') else ''
    end_val = end_dt.strftime('%Y-%m-%d') if (end_dt and preset == 'custom') else ''
    if preset == 'custom':
        date_kwargs = {'start': start_val, 'end': end_val}
    elif preset == 'all':
        date_kwargs = {'preset': 'all'}
    else:
        date_kwargs = {'preset': preset}
    q_text = request.args.get('q', '').strip()
    if q_text:
        date_kwargs['q'] = q_text

    def _range(q):
        if start_dt is not None:
            q = q.filter(UsageRecord.created_at >= start_dt)
        if end_dt is not None:
            q = q.filter(UsageRecord.created_at <= end_dt)
        return q

    def _search(q):
        if not q_text:
            return q
        like = f'%{q_text}%'
        conditions = [
            UsageRecord.query_summary.ilike(like),
            UsageRecord.model.ilike(like),
            UsageRecord.tool_names.ilike(like),
            UsageRecord.tools_available.ilike(like),
            UsageRecord.error.ilike(like),
            UsageRecord.stop_reason.ilike(like),
            UsageRecord.session_id.ilike(like),
        ]
        if is_admin:
            matching_user_ids = [u.id for u in User.query.filter(User.username.ilike(like)).all()]
            if matching_user_ids:
                conditions.append(UsageRecord.user_id.in_(matching_user_ids))
        return q.filter(or_(*conditions))

    base_q = _search(_range(UsageRecord.query))
    if not is_admin:
        base_q = base_q.filter(UsageRecord.user_id == current_user.id)

    # --- Summary stats ---
    totals = _search(_range(db.session.query(
        func.count(UsageRecord.id).label('requests'),
        func.coalesce(func.sum(UsageRecord.prompt_tokens), 0).label('prompt'),
        func.coalesce(func.sum(UsageRecord.completion_tokens), 0).label('completion'),
        func.coalesce(func.sum(UsageRecord.total_tokens), 0).label('total'),
        func.coalesce(func.sum(case((UsageRecord.error != None, 1), else_=0)), 0).label('errors'),
        func.coalesce(func.sum(UsageRecord.duration_ms), 0).label('total_duration_ms'),
    )))
    if not is_admin:
        totals = totals.filter(UsageRecord.user_id == current_user.id)
    totals = totals.first()

    # --- Per-user breakdown (admin) ---
    users_data = None
    if is_admin:
        user_stats = _search(_range(db.session.query(
            UsageRecord.user_id,
            func.count(UsageRecord.id).label('requests'),
            func.coalesce(func.sum(UsageRecord.total_tokens), 0).label('total_tokens'),
            func.coalesce(func.sum(case((UsageRecord.error != None, 1), else_=0)), 0).label('errors'),
            func.coalesce(func.sum(UsageRecord.duration_ms), 0).label('total_duration_ms'),
            func.max(UsageRecord.created_at).label('last_active'),
        ))).group_by(UsageRecord.user_id).all()
        # Join with usernames
        user_map = {u.id: u.username for u in User.query.all()}
        users_data = [{
            'user_id': s.user_id,
            'username': user_map.get(s.user_id, f'user-{s.user_id}'),
            'requests': s.requests,
            'total_tokens': s.total_tokens,
            'errors': s.errors,
            'total_duration_ms': s.total_duration_ms,
            'last_active': s.last_active,
        } for s in user_stats]

    # --- Tool usage breakdown ---
    # Aggregate in SQL by distinct comma-separated combo, then split once per combo.
    # The base table may have ~20k matching rows, but distinct combos are typically <50.
    tool_combo_q = _search(_range(db.session.query(
        UsageRecord.tool_names,
        func.count(UsageRecord.id).label('n'),
    ).filter(UsageRecord.tool_names != None)))
    if not is_admin:
        tool_combo_q = tool_combo_q.filter(UsageRecord.user_id == current_user.id)
    tool_combo_rows = tool_combo_q.group_by(UsageRecord.tool_names).all()
    tool_counts = {}
    for combo, n in tool_combo_rows:
        if not combo:
            continue
        for t in combo.split(','):
            t = t.strip()
            if t:
                tool_counts[t] = tool_counts.get(t, 0) + n
    tool_usage = sorted(tool_counts.items(), key=lambda x: -x[1])

    # --- Stop reason distribution ---
    stop_stats = _search(_range(db.session.query(
        UsageRecord.stop_reason,
        func.count(UsageRecord.id).label('count'),
    )))
    if not is_admin:
        stop_stats = stop_stats.filter(UsageRecord.user_id == current_user.id)
    stop_stats = stop_stats.group_by(UsageRecord.stop_reason).all()

    # --- Error types ---
    error_stats = _search(_range(db.session.query(
        UsageRecord.error,
        func.count(UsageRecord.id).label('count'),
    ).filter(UsageRecord.error != None)))
    if not is_admin:
        error_stats = error_stats.filter(UsageRecord.user_id == current_user.id)
    error_stats = error_stats.group_by(UsageRecord.error).order_by(func.count(UsageRecord.id).desc()).limit(10).all()

    # --- Activity over time — granularity adapts to the selected window,
    # same scheme as /admin/insights' activity chart. Bucket label is kept
    # under the `day` attribute name for template/JS compatibility even when
    # the granularity is hourly or weekly.
    if start_dt is None:
        span_seconds = 90 * 86400
    else:
        span_seconds = (end_dt - start_dt).total_seconds()
    day_fmt, bin_minutes, _step, _gran = _chart_granularity(span_seconds)
    bkt_expr = _local_bucket(UsageRecord.created_at, day_fmt, bin_minutes)
    daily = _search(_range(db.session.query(
        bkt_expr.label('day'),
        func.count(UsageRecord.id).label('requests'),
        func.coalesce(func.sum(UsageRecord.total_tokens), 0).label('tokens'),
        func.coalesce(func.sum(case((UsageRecord.error != None, 1), else_=0)), 0).label('errors'),
    )))
    if not is_admin:
        daily = daily.filter(UsageRecord.user_id == current_user.id)
    daily = daily.group_by(bkt_expr).order_by(bkt_expr).all()

    # --- Avg response time by model ---
    tier_perf = _search(_range(db.session.query(
        UsageRecord.model,
        func.count(UsageRecord.id).label('count'),
        func.avg(UsageRecord.duration_ms).label('avg_ms'),
        func.avg(UsageRecord.completion_tokens).label('avg_completion'),
    ).filter(UsageRecord.error == None)))
    if not is_admin:
        tier_perf = tier_perf.filter(UsageRecord.user_id == current_user.id)
    tier_perf = tier_perf.group_by(UsageRecord.model).all()

    # --- Estimated cost (pricing.py): aggregate per user/model/off-peak in SQL,
    # then apply Ollama Cloud prices. Off-peak is per record timestamp.
    from pricing import CostTotals, format_usd, get_price_table, off_peak_sql, record_cost
    price_table = get_price_table()
    off_expr = off_peak_sql(UsageRecord.created_at)
    cost_q = _search(_range(db.session.query(
        UsageRecord.user_id,
        UsageRecord.model,
        off_expr.label('off'),
        func.coalesce(func.sum(UsageRecord.prompt_tokens), 0).label('prompt'),
        func.coalesce(func.sum(UsageRecord.completion_tokens), 0).label('completion'),
        func.count(UsageRecord.id).label('n'),
    )))
    if not is_admin:
        cost_q = cost_q.filter(UsageRecord.user_id == current_user.id)
    cost_total = CostTotals()
    cost_by_user = {}
    model_costs = {}
    for row in cost_q.group_by(UsageRecord.user_id, UsageRecord.model, off_expr).all():
        args = (price_table, row.model, row.off, row.prompt, row.completion, row.n)
        cost_total.add(*args)
        cost_by_user.setdefault(row.user_id, CostTotals()).add(*args)
        m = model_costs.setdefault(row.model, {'model': row.model, 'requests': 0, 'prompt': 0, 'completion': 0, 'cost': CostTotals()})
        m['requests'] += row.n
        m['prompt'] += row.prompt
        m['completion'] += row.completion
        m['cost'].add(*args)
    model_costs = sorted(model_costs.values(), key=lambda m: (-m['cost'].usd, -m['requests']))

    groups_data = None
    if users_data is not None:
        for u in users_data:
            c = cost_by_user.get(u['user_id'])
            u['cost'] = c.usd if c else 0.0
            u['unpriced'] = c.unpriced_requests if c else 0
        users_data.sort(key=lambda u: -u['cost'])
        group_of = {u.id: u.group_id for u in User.query.with_entities(User.id, User.group_id).all()}
        group_names = {g.id: g.name for g in Group.query.all()}
        groups = {}
        for u in users_data:
            gid = group_of.get(u['user_id'])
            g = groups.setdefault(gid, {'name': group_names.get(gid, 'No group'), 'users': 0, 'requests': 0, 'total_tokens': 0, 'cost': 0.0, 'unpriced': 0})
            g['users'] += 1
            g['requests'] += u['requests']
            g['total_tokens'] += u['total_tokens']
            g['cost'] += u['cost']
            g['unpriced'] += u['unpriced']
        groups_data = sorted(groups.values(), key=lambda g: -g['cost'])

    # --- Recent queries (within the selected range; ?limit= selectable) ---
    # Default stays 100; the UI exposes a selector up to 1000. Clamped 1..1000
    # server-side so a hand-edited ?limit= can't render unbounded rows.
    try:
        recent_limit = min(max(int(request.args.get('limit', 100)), 1), 1000)
    except (TypeError, ValueError):
        recent_limit = 100
    recent = base_q.order_by(UsageRecord.created_at.desc()).limit(recent_limit).all()
    recent_costs = {r.id: record_cost(price_table, r) for r in recent}

    # Build user map for admin view (username lookup for recent requests)
    user_map = {}
    if is_admin:
        user_ids = {r.user_id for r in recent}
        if user_ids:
            from models import User as UserModel
            for u in UserModel.query.filter(UserModel.id.in_(user_ids)).all():
                user_map[u.id] = u.username

    return render_template('usage.html',
        totals=totals, users_data=users_data, tool_usage=tool_usage,
        stop_stats=stop_stats, error_stats=error_stats,
        daily=daily, tier_perf=tier_perf,
        recent=recent, recent_limit=recent_limit, is_admin=is_admin, user_map=user_map,
        q=q_text,
        cost_total=cost_total, model_costs=model_costs, groups_data=groups_data,
        recent_costs=recent_costs, usd=format_usd,
        preset=preset, start_val=start_val, end_val=end_val, date_kwargs=date_kwargs,
    )


def _record_cost_usd(record):
    from pricing import get_price_table, record_cost
    return record_cost(get_price_table(), record)


@api_bp.route('/request/<int:request_id>')
@login_required
def request_detail(request_id):
    """Return JSON details for a single usage record."""
    from models import User as UserModel

    record = UsageRecord.query.get_or_404(request_id)

    # Authorization: admin can see any, regular users only their own
    if not current_user.has_permission('view_usage') and record.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    user = UserModel.query.get(record.user_id)

    return jsonify({
        'id': record.id,
        'user': user.username if user else f'user-{record.user_id}',
        'model': record.model,
        'tier': record.tier,
        'status': 'error' if record.error else 'success',
        'error': record.error,
        'endpoint': record.endpoint,
        'timestamp': utc_iso(record.created_at),
        'prompt_tokens': record.prompt_tokens,
        'completion_tokens': record.completion_tokens,
        'total_tokens': record.total_tokens,
        'cost_usd': _record_cost_usd(record),
        'duration': record.duration_ms,
        'messages_sent': record.messages_sent,
        'budget_dropped': record.prompt_budget_dropped,
        'tool_round': record.tool_round,
        'stop_reason': record.stop_reason,
        'salvaged': bool(record.salvaged),
        'salvaged_tools': (record.salvaged_tools or '').split(',') if record.salvaged_tools else [],
        'raw_text': record.raw_text or '',
        'tools_used': (record.tool_names or '').split(',') if record.tool_names else [],
        'tools_available': (record.tools_available or '').split(',') if record.tools_available else [],
        'query': record.query_summary or '',
        'tool_calls': [
            {
                'name': tc.name,
                'action': tc.action,
                'target': tc.target,
                'command': tc.command,
                'old_text': tc.old_text,
                'new_text': tc.new_text,
                'content': tc.content,
                'bytes': tc.bytes,
                'result_content': tc.result_content,
                'result_is_error': bool(tc.result_is_error),
            }
            for tc in record.tool_calls.order_by(ToolCall.seq).all()
        ],
    })


@api_bp.route('/usage/user/<int:user_id>')
@login_required
def user_usage(user_id):
    """Per-user detailed usage view. Admin or self only. Filterable by date
    range (?preset= or ?start=&end=), same scheme as /usage and /admin/insights."""
    from sqlalchemy import func, case
    from models import User
    from datetime import timedelta

    if not current_user.has_permission('view_usage') and current_user.id != user_id:
        flash('Not authorized.', 'danger')
        return redirect(url_for('api.usage'))

    user = User.query.get_or_404(user_id)
    now = datetime.now(timezone.utc)
    start_dt, end_dt, preset = _insights_date_range(now)
    start_val = start_dt.strftime('%Y-%m-%d') if (start_dt and preset == 'custom') else ''
    end_val = end_dt.strftime('%Y-%m-%d') if (end_dt and preset == 'custom') else ''
    if preset == 'custom':
        date_kwargs = {'start': start_val, 'end': end_val}
    elif preset == 'all':
        date_kwargs = {'preset': 'all'}
    else:
        date_kwargs = {'preset': preset}

    def _range(q):
        if start_dt is not None:
            q = q.filter(UsageRecord.created_at >= start_dt)
        if end_dt is not None:
            q = q.filter(UsageRecord.created_at <= end_dt)
        return q

    base_q = _range(UsageRecord.query.filter_by(user_id=user_id))

    # Summary
    totals = _range(db.session.query(
        func.count(UsageRecord.id).label('requests'),
        func.coalesce(func.sum(UsageRecord.total_tokens), 0).label('total'),
        func.coalesce(func.sum(case((UsageRecord.error != None, 1), else_=0)), 0).label('errors'),
        func.coalesce(func.sum(UsageRecord.duration_ms), 0).label('total_duration_ms'),
        func.min(UsageRecord.created_at).label('first_seen'),
        func.max(UsageRecord.created_at).label('last_seen'),
    ).filter(UsageRecord.user_id == user_id)).first()

    # Tool usage
    all_records = base_q.filter(UsageRecord.tool_names != None).all()
    tool_counts = {}
    for r in all_records:
        if r.tool_names:
            for t in r.tool_names.split(','):
                t = t.strip()
                if t:
                    tool_counts[t] = tool_counts.get(t, 0) + 1
    tool_usage = sorted(tool_counts.items(), key=lambda x: -x[1])

    # Reconstruct sessions — group requests within 5min gaps
    all_req = base_q.order_by(UsageRecord.created_at.asc()).all()
    sessions = []
    current_session = []
    for r in all_req:
        if current_session and r.created_at and current_session[-1].created_at:
            gap = (r.created_at - current_session[-1].created_at).total_seconds()
            if gap > 300:  # 5 min gap = new session
                sessions.append(current_session)
                current_session = []
        current_session.append(r)
    if current_session:
        sessions.append(current_session)

    from pricing import CostTotals, format_usd, get_price_table, off_peak_sql, record_cost
    price_table = get_price_table()

    session_summaries = []
    for s in sessions[-20:]:  # last 20 sessions
        queries = [r.query_summary for r in s if r.query_summary]
        errors = sum(1 for r in s if r.error)
        tokens = sum(r.total_tokens or 0 for r in s)
        duration = sum(r.duration_ms or 0 for r in s)
        session_summaries.append({
            'start': s[0].created_at,
            'end': s[-1].created_at,
            'requests': len(s),
            'tokens': tokens,
            'errors': errors,
            'duration_ms': duration,
            'queries': queries[:5],  # first 5 unique queries
            'cost': sum(c for c in (record_cost(price_table, r) for r in s) if c is not None),
        })
    session_summaries.reverse()

    # Recent requests — ?limit= selectable (default 100, clamped 1..1000).
    try:
        recent_limit = min(max(int(request.args.get('limit', 100)), 1), 1000)
    except (TypeError, ValueError):
        recent_limit = 100
    recent = base_q.order_by(UsageRecord.created_at.desc()).limit(recent_limit).all()
    recent_costs = {r.id: record_cost(price_table, r) for r in recent}

    off_expr = off_peak_sql(UsageRecord.created_at)
    cost_total = CostTotals()
    model_costs = {}
    for row in _range(db.session.query(
        UsageRecord.model,
        off_expr.label('off'),
        func.coalesce(func.sum(UsageRecord.prompt_tokens), 0).label('prompt'),
        func.coalesce(func.sum(UsageRecord.completion_tokens), 0).label('completion'),
        func.count(UsageRecord.id).label('n'),
    ).filter(UsageRecord.user_id == user_id)).group_by(UsageRecord.model, off_expr).all():
        args = (price_table, row.model, row.off, row.prompt, row.completion, row.n)
        cost_total.add(*args)
        m = model_costs.setdefault(row.model, {'model': row.model, 'requests': 0, 'prompt': 0, 'completion': 0, 'cost': CostTotals()})
        m['requests'] += row.n
        m['prompt'] += row.prompt
        m['completion'] += row.completion
        m['cost'].add(*args)
    model_costs = sorted(model_costs.values(), key=lambda m: (-m['cost'].usd, -m['requests']))

    return render_template('user_usage.html',
        user=user, totals=totals, tool_usage=tool_usage,
        sessions=session_summaries, recent=recent, recent_limit=recent_limit,
        cost_total=cost_total, model_costs=model_costs, recent_costs=recent_costs, usd=format_usd,
        preset=preset, start_val=start_val, end_val=end_val, date_kwargs=date_kwargs,
    )


# ---------------------------------------------------------------------------
# Admin — user management
# ---------------------------------------------------------------------------

@api_bp.route('/admin/users')
@login_required
def admin_users():
    if not current_user.has_permission('manage_users'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    from models import User
    users = User.query.order_by(User.created_at.desc()).all()
    groups = Group.query.order_by(Group.name.asc()).all()
    return render_template(
        'admin_users.html',
        users=users,
        groups=groups,
    )


@api_bp.route('/admin/users/<int:user_id>/toggle', methods=['POST'])
@login_required
def toggle_user(user_id):
    if not current_user.has_permission('manage_users'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    from models import User
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        flash('Cannot disable yourself.', 'danger')
        return redirect(url_for('api.admin_users'))
    user.is_active_user = not user.is_active_user
    db.session.commit()
    status = 'enabled' if user.is_active_user else 'disabled'
    flash(f'User "{user.username}" {status}.', 'info')
    return redirect(url_for('api.admin_users'))


@api_bp.route('/admin/users/create', methods=['POST'])
@login_required
def create_user():
    if not current_user.has_permission('manage_users'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    from models import User

    username = request.form.get('username', '').strip()
    email = request.form.get('email', '').strip()
    password = request.form.get('password', '')
    # Granting superadmin (is_admin) is restricted to existing superadmins —
    # a user holding only the delegated 'manage_users' capability must not be
    # able to mint a brand-new superadmin account via this checkbox.
    is_admin = current_user.is_admin and 'is_admin' in request.form

    errors = []
    if not username or len(username) < 3:
        errors.append('Username must be at least 3 characters.')
    if not email or '@' not in email:
        errors.append('A valid email is required.')
    if len(password) < 8:
        errors.append('Password must be at least 8 characters.')
    if User.query.filter_by(username=username).first():
        errors.append('Username already taken.')
    if User.query.filter_by(email=email).first():
        errors.append('Email already registered.')

    if errors:
        for e in errors:
            flash(e, 'danger')
    else:
        user = User(username=username, email=email, is_admin=is_admin)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        flash(f'User "{username}" created.', 'success')
    return redirect(url_for('api.admin_users'))


@api_bp.route('/admin/users/<int:user_id>/group', methods=['POST'])
@login_required
def assign_user_group(user_id):
    """Assign (or clear) a user's group. The group's agent-model config +
    feature flags are delivered to that user's CLI on next launch."""
    if not current_user.has_permission('manage_users'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    from models import User
    user = User.query.get_or_404(user_id)
    raw = (request.form.get('group_id') or '').strip()
    if not raw:
        user.group_id = None
        msg = f'Cleared group for "{user.username}".'
    else:
        group = Group.query.get(int(raw)) if raw.isdigit() else None
        if not group:
            flash('Unknown group.', 'danger')
            return redirect(url_for('api.admin_users'))
        user.group_id = group.id
        msg = f'Assigned "{user.username}" to group "{group.name}".'
    db.session.commit()
    flash(msg, 'info')
    return redirect(url_for('api.admin_users'))


# ---------------------------------------------------------------------------
# Admin — group configuration profiles
# ---------------------------------------------------------------------------

@api_bp.route('/admin/groups')
@login_required
def admin_groups():
    if not current_user.has_permission('manage_groups'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    groups = Group.query.order_by(Group.name.asc()).all()
    return render_template('admin_groups.html', groups=groups)


@api_bp.route('/admin/groups/create', methods=['POST'])
@login_required
def create_group():
    if not current_user.has_permission('manage_groups'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    name = (request.form.get('name') or '').strip()
    description = (request.form.get('description') or '').strip() or None
    if not name:
        flash('Group name is required.', 'danger')
        return redirect(url_for('api.admin_groups'))
    if Group.query.filter_by(name=name).first():
        flash('A group with that name already exists.', 'danger')
        return redirect(url_for('api.admin_groups'))
    group = Group(name=name, description=description, agent_models={}, feature_flags={})
    db.session.add(group)
    db.session.commit()
    flash(f'Group "{name}" created.', 'success')
    return redirect(url_for('api.edit_group', group_id=group.id))


@api_bp.route('/admin/groups/<int:group_id>/edit')
@login_required
def edit_group(group_id):
    if not current_user.has_permission('manage_groups'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    group = Group.query.get_or_404(group_id)
    installed_models, cloud_addable_models = _model_choices()
    return render_template(
        'admin_group_edit.html',
        group=group,
        agent_types=KNOWN_AGENT_TYPES,
        available_models=installed_models,
        installed_models=installed_models,
        cloud_addable_models=cloud_addable_models,
        cloud_subagent_models=_cloud_model_names(),
        cloud_subagent_flag=CLOUD_SUBAGENT_FLAG,
        default_model_flag=DEFAULT_MODEL_FLAG,
        group_capabilities=GROUP_CAPABILITIES,
    )


@api_bp.route('/admin/groups/<int:group_id>/update', methods=['POST'])
@login_required
def update_group(group_id):
    if not current_user.has_permission('manage_groups'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    from sqlalchemy.orm.attributes import flag_modified
    group = Group.query.get_or_404(group_id)

    name = (request.form.get('name') or '').strip()
    if name and name != group.name:
        if Group.query.filter(Group.name == name, Group.id != group.id).first():
            flash('Another group already uses that name.', 'danger')
            return redirect(url_for('api.edit_group', group_id=group.id))
        group.name = name
    group.description = (request.form.get('description') or '').strip() or None

    # Per-agent models: a form field `agent__<type>` for each known agent type.
    # Empty value = unset (CLI uses its baked default). 'inherit' = parent model.
    agent_models = {}
    for agent_type, _label, _default in KNOWN_AGENT_TYPES:
        val = (request.form.get(f'agent__{agent_type}') or '').strip()
        if val:
            agent_models[agent_type] = val
    group.agent_models = agent_models
    flag_modified(group, 'agent_models')

    # Optional group-level cloud-subagent default (applies when an agent type
    # has no explicit mapping and the CLI falls through to the global flag).
    flags = dict(group.feature_flags or {})
    cloud_model = (request.form.get('cloud_subagent_model') or '').strip()
    if cloud_model:
        flags[CLOUD_SUBAGENT_FLAG] = cloud_model
    else:
        flags.pop(CLOUD_SUBAGENT_FLAG, None)
    # Optional group default main model (blank = CLI fallback). 'inherit' means
    # nothing for the main model, so it's rejected rather than stored.
    default_model = (request.form.get('default_model') or '').strip()
    if default_model.lower() == 'inherit' or len(default_model) > 200:
        flash('Default model must be a model name (not "inherit").', 'danger')
        return redirect(url_for('api.edit_group', group_id=group.id))
    if default_model:
        flags[DEFAULT_MODEL_FLAG] = default_model
    else:
        flags.pop(DEFAULT_MODEL_FLAG, None)
    group.feature_flags = flags
    flag_modified(group, 'feature_flags')

    # Selected Ollama Cloud models that aren't on the box yet are added now, so
    # members' requests don't fall back to the proxy's default model.
    pulled, failed = _pull_missing_cloud_models(
        list(agent_models.values()) + [default_model, cloud_model])
    if pulled:
        flash(f'Added to Ollama: {", ".join(pulled)}.', 'info')
    for model, reason in failed:
        flash(f'Could not add {model} to Ollama ({reason}); requests for it will fall back to the default model.', 'warning')

    # Portal-access permissions (GROUP_CAPABILITIES). Restricted to real
    # superadmins even though 'manage_groups' can reach this route \u2014
    # otherwise a delegated (non-superadmin) group manager could grant their
    # own group manage_users/manage_settings/manage_groups and escalate to a
    # full admin. A manage_groups-only user can still edit everything else
    # above (name, agent models, cloud-subagent default); the permission
    # checkboxes are silently ignored for them instead of erroring, since the
    # template only renders that section for current_user.is_admin anyway.
    if current_user.is_admin:
        permissions = {}
        for cap_key, _label, _desc in GROUP_CAPABILITIES:
            # Always store an explicit True/False (not just omitting unchecked
            # boxes) — manage_models defaults True when a key is ABSENT (see
            # _CAPABILITY_DEFAULTS), so an unchecked box must write False
            # explicitly or unchecking it would silently have no effect.
            permissions[cap_key] = bool(request.form.get(f'perm__{cap_key}'))
        group.permissions = permissions
        flag_modified(group, 'permissions')

    db.session.commit()
    flash(f'Group "{group.name}" saved.', 'success')
    return redirect(url_for('api.edit_group', group_id=group.id))


@api_bp.route('/admin/groups/<int:group_id>/delete', methods=['POST'])
@login_required
def delete_group(group_id):
    if not current_user.has_permission('manage_groups'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))
    group = Group.query.get_or_404(group_id)
    # Detach members (set group_id NULL) before delete.
    for member in group.members.all():
        member.group_id = None
    name = group.name
    db.session.delete(group)
    db.session.commit()
    flash(f'Group "{name}" deleted.', 'info')
    return redirect(url_for('api.admin_groups'))


# ---------------------------------------------------------------------------
# Account — profile settings + password change (any logged-in user, own account)
# ---------------------------------------------------------------------------

@api_bp.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        action = request.form.get('action', '')

        if action == 'update_profile':
            email = (request.form.get('email') or '').strip()
            if not email or '@' not in email:
                flash('A valid email is required.', 'danger')
            elif User.query.filter(User.email == email, User.id != current_user.id).first():
                flash('That email is already in use by another account.', 'danger')
            else:
                current_user.email = email
                db.session.commit()
                flash('Profile updated.', 'success')

        elif action == 'change_password':
            current_password = request.form.get('current_password', '')
            new_password = request.form.get('new_password', '')
            confirm_password = request.form.get('confirm_password', '')
            if not current_user.check_password(current_password):
                flash('Current password is incorrect.', 'danger')
            elif len(new_password) < 8:
                flash('New password must be at least 8 characters.', 'danger')
            elif new_password != confirm_password:
                flash('New passwords do not match.', 'danger')
            else:
                current_user.set_password(new_password)
                db.session.commit()
                flash('Password changed.', 'success')

        return redirect(url_for('api.profile'))

    return render_template('profile.html')


# ---------------------------------------------------------------------------
# Admin — site settings + cloud providers
# ---------------------------------------------------------------------------

@api_bp.route('/admin/settings', methods=['GET', 'POST'])
@login_required
def admin_settings():
    if not current_user.has_permission('manage_settings'):
        flash('Admin access required.', 'danger')
        return redirect(url_for('index'))

    if request.method == 'POST':
        action = request.form.get('action', '')

        if action == 'save_settings':
            signup_enabled = 'signup_enabled' in request.form
            SiteSettings.set('signup_enabled', 'true' if signup_enabled else 'false')
            flash('Settings saved.', 'success')

        elif action == 'save_ollama_token':
            token = request.form.get('ollama_token', '').strip()
            if token:
                SiteSettings.set('ollama_token', token)
                flash('Ollama token saved.', 'success')
            else:
                # Clear the token
                from models import SiteSettings as SS
                row = SS.query.get('ollama_token')
                if row:
                    db.session.delete(row)
                    db.session.commit()
                flash('Ollama token cleared.', 'info')

        return redirect(url_for('api.admin_settings'))

    signup_enabled = SiteSettings.get('signup_enabled', 'true') == 'true'
    ollama_token = SiteSettings.get('ollama_token')
    return render_template('settings.html', signup_enabled=signup_enabled, ollama_token=ollama_token)


# ---------------------------------------------------------------------------
# OAuth 2.0 — token exchange & CLI key provisioning (machine-facing)
# ---------------------------------------------------------------------------
# These are called by the Vivus CLI (not a browser), so they live on the
# CSRF-exempt api blueprint. The browser-facing consent + callback pages are
# in oauth_routes.py.

def _bearer_token():
    auth = request.headers.get('Authorization', '')
    if auth.startswith('Bearer '):
        return auth[7:].strip()
    return ''


def _oauth_user_from_bearer():
    """Resolve the active OAuth access token to a live user, or None."""
    token = OAuthToken.lookup_access(_bearer_token())
    if token is None:
        return None
    user = token.user
    if user is None or not user.is_active:
        return None
    return user


@api_bp.route('/v1/oauth/token', methods=['POST'])
def oauth_token():
    """Exchange a PKCE authorization code (or refresh token) for tokens."""
    data = request.get_json(silent=True) or request.form.to_dict() or {}
    grant_type = data.get('grant_type', '')
    client_id = data.get('client_id', '')

    if client_id and client_id not in OAUTH_ALLOWED_CLIENT_IDS:
        return jsonify({'error': 'invalid_client'}), 401

    if grant_type == 'authorization_code':
        row, err = OAuthAuthCode.consume(
            data.get('code', ''),
            data.get('redirect_uri', ''),
            data.get('code_verifier', ''),
        )
        if err:
            return jsonify({'error': err}), 401
        token = OAuthToken.issue(row.user_id, row.client_id, row.scope or OAUTH_GRANTED_SCOPE)
    elif grant_type == 'refresh_token':
        existing = OAuthToken.lookup_refresh(data.get('refresh_token', ''))
        if existing is None:
            return jsonify({'error': 'invalid_grant'}), 401
        requested = data.get('scope') or existing.scope or OAUTH_GRANTED_SCOPE
        # Never grant inference scope — keep the CLI on the API-key path.
        scope = ' '.join(s for s in requested.split() if s != 'user:inference')
        token = OAuthToken.issue(existing.user_id, existing.client_id, scope)
    else:
        return jsonify({'error': 'unsupported_grant_type'}), 400

    user = token.user
    return jsonify({
        'token_type': 'Bearer',
        'access_token': token.access_token,
        'refresh_token': token.refresh_token,
        'expires_in': token.expires_in,
        'scope': token.scope,
        'account': {
            'uuid': user.account_uuid,
            'email_address': user.email,
        },
        'organization': {
            'uuid': user.org_uuid,
        },
    })


@api_bp.route('/api/oauth/vivus_cli/create_api_key', methods=['POST'])
def oauth_create_api_key():
    """Mint a per-user API key for the authenticated CLI session."""
    user = _oauth_user_from_bearer()
    if user is None:
        return jsonify({'error': 'unauthorized'}), 401
    raw_key, key_hash, key_prefix = ApiKey.generate_key()
    api_key = ApiKey(user_id=user.id, name='vivus-cli', key_hash=key_hash, key_prefix=key_prefix)
    db.session.add(api_key)
    db.session.commit()
    return jsonify({
        'raw_key': raw_key,
        'key_id': api_key.id,
        'key_prefix': key_prefix,
    })


@api_bp.route('/api/oauth/vivus_cli/roles', methods=['GET'])
def oauth_roles():
    """Best-effort roles for the signed-in user (non-fatal in the CLI)."""
    user = _oauth_user_from_bearer()
    if user is None:
        return jsonify({'error': 'unauthorized'}), 401
    role = 'admin' if user.is_admin else 'member'
    return jsonify({
        'organization_role': role,
        'workspace_role': role,
        'organization_name': 'Vivus',
    })


def _profile_payload(user):
    """Build the OAuth profile shape the CLI expects (installOAuthTokens reads
    account.uuid/email/created_at and organization.uuid).

    organization_type is intentionally left null so the CLI does NOT classify
    the user as a subscription (vivus_pro/max/...) — that keeps it on the
    x-api-key inference path the proxy authenticates, rather than sending an
    OAuth bearer the proxy can't validate.
    """
    created = user.created_at.isoformat() if getattr(user, 'created_at', None) else None
    return {
        'account': {
            'uuid': user.account_uuid,
            'email': user.email,
            'email_address': user.email,
            'display_name': user.username,
            'full_name': user.username,
            'created_at': created,
            'has_verified_email': True,
        },
        'organization': {
            'uuid': user.org_uuid,
            'name': 'Vivus',
            'organization_type': None,
            'rate_limit_tier': None,
            'has_extra_usage_enabled': False,
            'billing_type': None,
            'subscription_created_at': None,
        },
    }


@api_bp.route('/api/oauth/profile', methods=['GET'])
def oauth_profile():
    """OAuth profile for a bearer-authenticated CLI session."""
    user = _oauth_user_from_bearer()
    if user is None:
        return jsonify({'error': 'unauthorized'}), 401
    return jsonify(_profile_payload(user))


@api_bp.route('/api/vivus_cli_profile', methods=['GET'])
def vivus_cli_profile():
    """Profile lookup for API-key (Console) sessions. Resolves the x-api-key
    header (or Bearer) to a user and returns the same profile shape."""
    user = None
    raw_key = request.headers.get('x-api-key') or ''
    if raw_key:
        api_key_obj = ApiKey.lookup(raw_key)
        user = api_key_obj.user if api_key_obj else None
    if user is None:
        user = _oauth_user_from_bearer()
    if user is None:
        return jsonify({'error': 'unauthorized'}), 401
    return jsonify(_profile_payload(user))


# ---------------------------------------------------------------------------
# Session bundles — backs the CLI's /cloud push|list|pull
# ---------------------------------------------------------------------------
# The CLI encrypts each bundle client-side (scrypt -> AES-256-GCM) before
# upload, so what lands here is opaque bytes: never parse it, never try to
# render it. Blobs are multi-MB, so they live on disk under
# instance/session-bundles/<user_id>/<session_id>.bin and the table holds only
# the metadata needed to list and locate them.

# session_id is interpolated into a path, so only a literal UUID is accepted —
# anything else could escape the per-user directory.
_SESSION_ID_RE = re.compile(r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$')

# Matches MAX_UPLOAD_BYTES in the CLI (ts/src/services/api/sessionSyncApi.ts).
MAX_BUNDLE_BYTES = 32 * 1024 * 1024


def _bundle_dir(user_id):
    return os.path.join(current_app.instance_path, 'session-bundles', str(int(user_id)))


def _bundle_path(user_id, session_id):
    return os.path.join(_bundle_dir(user_id), f'{session_id}.bin')


def _session_caller():
    """(user, error_response) — session routes require a real, enabled user."""
    user = _user_from_request()
    if user is None:
        return None, (jsonify({'error': 'unauthorized'}), 401)
    if not user.is_active_user:
        return None, (jsonify({'error': 'user disabled'}), 403)
    return user, None


@api_bp.route('/api/v1/sessions', methods=['POST'])
def session_bundle_upload():
    user, err = _session_caller()
    if err:
        return err

    data = request.get_json(silent=True) or {}
    session_id = str(data.get('session_id') or '')
    if not _SESSION_ID_RE.match(session_id):
        return jsonify({'error': 'session_id must be a UUID'}), 400

    try:
        blob = base64.b64decode(data.get('blob') or '', validate=True)
    except (binascii.Error, ValueError):
        return jsonify({'error': 'blob is not valid base64'}), 400
    if not blob:
        return jsonify({'error': 'blob is empty'}), 400
    if len(blob) > MAX_BUNDLE_BYTES:
        return jsonify({'error': 'bundle too large'}), 413

    directory = _bundle_dir(user.id)
    os.makedirs(directory, exist_ok=True)
    path = _bundle_path(user.id, session_id)
    # Write-then-rename: a half-written bundle must never replace a good one,
    # since the client has no way to tell a truncated blob from a corrupt key.
    tmp = f'{path}.tmp'
    with open(tmp, 'wb') as fh:
        fh.write(blob)
    os.replace(tmp, path)

    now = datetime.now(timezone.utc)
    row = SessionBundle.query.filter_by(user_id=user.id, session_id=session_id).first()
    if row is None:
        row = SessionBundle(user_id=user.id, session_id=session_id, created_at=now)
        db.session.add(row)
    row.source_host = (str(data.get('source_host') or '') or None)
    if row.source_host:
        row.source_host = row.source_host[:255]
    row.size_bytes = len(blob)
    row.updated_at = now
    db.session.commit()

    # The CLI rejects any response without session_id — that is what stops the
    # proxy's catch-all {"ok":true} being mistaken for a successful upload.
    return jsonify({'session_id': session_id, 'size_bytes': len(blob)})


@api_bp.route('/api/v1/sessions', methods=['GET'])
def session_bundle_list():
    user, err = _session_caller()
    if err:
        return err
    rows = (SessionBundle.query
            .filter_by(user_id=user.id)
            .order_by(SessionBundle.updated_at.desc())
            .all())
    return jsonify({'sessions': [{
        'session_id': r.session_id,
        'source_host': r.source_host,
        'size_bytes': r.size_bytes or 0,
        'updated_at': utc_iso(r.updated_at),
    } for r in rows]})


@api_bp.route('/api/v1/sessions/<session_id>', methods=['GET'])
def session_bundle_fetch(session_id):
    user, err = _session_caller()
    if err:
        return err
    if not _SESSION_ID_RE.match(session_id or ''):
        return jsonify({'error': 'session_id must be a UUID'}), 400
    row = SessionBundle.query.filter_by(user_id=user.id, session_id=session_id).first()
    if row is None:
        return jsonify({'error': 'not found'}), 404
    path = _bundle_path(user.id, session_id)
    try:
        with open(path, 'rb') as fh:
            blob = fh.read()
    except OSError:
        current_app.logger.warning('session bundle row %s has no file on disk', row.id)
        return jsonify({'error': 'not found'}), 404
    return jsonify({
        'session_id': session_id,
        'blob': base64.b64encode(blob).decode('ascii'),
    })


@api_bp.route('/api/v1/model-visibility', methods=['GET'])
def model_visibility():
    """Models the operator has unlisted. Read by the proxy to filter /v1/models.

    Localhost only: the whole point of unlisting is that these names aren't
    advertised, so serving the list publicly would defeat it. The proxy shares
    a host with the portal (PORTAL_URL defaults to 127.0.0.1:5050).
    """
    if request.remote_addr not in ('127.0.0.1', '::1', 'localhost'):
        return jsonify({'error': 'not found'}), 404
    raw = SiteSettings.get('unlisted_models', '[]')
    try:
        import json as _json
        unlisted = _json.loads(raw)
        if not isinstance(unlisted, list):
            unlisted = []
    except (ValueError, TypeError):
        unlisted = []
    return jsonify({
        'unlisted': unlisted,
        'display_metadata': SiteSettings.get_model_display_metadata(),
    })
