"""Site-facing user sync + per-user key issuance for the Vivus portal.

The website (Appwrite) is the authoritative source of a member's tier and role:
those come from trusted account labels (`roleProfessional` etc., see
lib/userRoleCore.js on the site). The portal does NOT invent permissions of its
own; it mirrors them.

Two endpoints, both authenticated with a shared service token rather than a
user session:

  POST /api/v1/site/sync
      Body: {"appwriteId": "...", "email": "...", "name": "...",
             "role": "free|starter|professional|enterprise|admin"}
      Creates or updates the portal user for that Appwrite account, places it in
      the group that matches the role, and returns a raw API key.

  POST /api/v1/site/keys/revoke
      Body: {"appwriteId": "...", "keyId": 123}
      Revokes one of that user's site-issued keys (used when the site rotates).

Why the key is returned here and not by the proxy: the site has to *use* the
key, and it can only use a key it received. The proxy validates keys against
this portal on every request (server.mjs validateApiKey -> /api/v1/keys/validate),
so a key minted here is immediately authoritative on the proxy without any
extra propagation step.

Auth: a constant-time comparison against SITE_SYNC_TOKEN. The token lives only
in mode-0600 .env files on both hosts; it is never sent by a browser.
"""

import hashlib
import hmac
import os

from flask import Blueprint, jsonify, request

from models import ApiKey, Group, User, db

site_sync_bp = Blueprint('site_sync', __name__, url_prefix='/api/v1/site')

# Portal roles are derived from the site's trusted account labels. The site sends
# the normalized role; anything unknown is treated as 'free' rather than rejected,
# so a new site tier cannot lock an existing member out of inference.
ROLE_TO_GROUP = {
    'free': 'vivus-free',
    'starter': 'vivus-starter',
    'professional': 'vivus-professional',
    'premium': 'vivus-professional',
    'enterprise': 'vivus-enterprise',
    'admin': 'vivus-admin',
}

# What each role may reach. `models` is the allowlist the proxy enforces;
# `capabilities` maps onto the portal's existing GROUP_CAPABILITIES so the
# portal UI, usage pages and admin screens keep working unchanged.
ROLE_PERMISSIONS = {
    # Free keeps the local models plus the cheap cloud tier (flash/small variants).
    # Patterns without a tag match any tag of that family, so 'glm-5.3-flash'
    # covers 'glm-5.3-flash:cloud'. Adjust this one table to change a tier's
    # reach; it is redeployed to the portal by services/portal-user-sync.
    'free': {
        'models': ['*local', 'glm-5.3-flash', 'deepseek-v4.1-flash', 'minimax-m3.1-flash', 'inkling-2-small'],
        'capabilities': {'manage_models': False, 'view_usage': False},
    },
    'starter': {
        'models': ['*local', 'glm-5.3-flash', 'deepseek-v4.1-flash', 'minimax-m3.1-flash', 'inkling-2-small'],
        'capabilities': {'manage_models': False, 'view_usage': True},
    },
    'professional': {
        'models': ['*'],
        'capabilities': {'manage_models': True, 'view_usage': True},
    },
    'enterprise': {
        'models': ['*'],
        'capabilities': {
            'manage_models': True, 'view_usage': True, 'manage_users': True,
            'view_events': True, 'view_insights': True, 'view_traces': True,
        },
    },
    'admin': {
        'models': ['*'],
        'capabilities': {
            'manage_models': True, 'view_usage': True, 'manage_users': True,
            'manage_groups': True, 'view_feedback': True, 'view_events': True,
            'view_insights': True, 'view_traces': True, 'manage_settings': True,
        },
    },
}


def _service_token():
    return os.getenv('SITE_SYNC_TOKEN', '')


def _authorized():
    expected = _service_token()
    if not expected:
        # Fail closed: an unconfigured token must not become an open endpoint.
        return False
    presented = request.headers.get('x-vivus-sync-token', '')
    return hmac.compare_digest(expected, presented)


def _normalize_role(value):
    role = str(value or '').strip().lower()
    return role if role in ROLE_PERMISSIONS else 'free'


def _ensure_group(role):
    """Create/refresh the group that carries this role's permissions.

    The group is the enforcement unit the proxy reads (via the key's user), so
    its permissions JSON is rewritten from ROLE_PERMISSIONS on every sync. That
    keeps the site's tier table the single source of truth: an admin editing a
    group in the portal UI would be overwritten on the next sync, which is the
    intended direction of authority.
    """
    name = ROLE_TO_GROUP[role]
    permissions = dict(ROLE_PERMISSIONS[role]['capabilities'])
    group = Group.query.filter_by(name=name).first()
    if group is None:
        group = Group(name=name, description=f'Site-synced {role} tier', permissions=permissions)
        db.session.add(group)
        db.session.flush()
    else:
        group.permissions = permissions
    return group


def _username_for(appwrite_id, email):
    """Stable, collision-free portal username for an Appwrite account.

    The Appwrite user id is the durable identity (emails can change); the
    username is derived from it so re-syncing never renames an account and two
    accounts can never collapse onto one row.
    """
    digest = hashlib.sha256(f'vivus-site-{appwrite_id}'.encode()).hexdigest()[:12]
    return f'site-{digest}'


def _sync_user(payload):
    appwrite_id = str(payload.get('appwriteId') or '').strip()
    if not appwrite_id:
        return None, (jsonify({'error': 'appwriteId is required'}), 400)

    email = str(payload.get('email') or '').strip().lower()
    role = _normalize_role(payload.get('role'))
    group = _ensure_group(role)

    user = User.query.filter_by(username=_username_for(appwrite_id, email)).first()
    created = user is None
    if created:
        user = User(
            username=_username_for(appwrite_id, email),
            email=email or f'{appwrite_id}@users.vivus.local',
            is_admin=(role == 'admin'),
            is_active_user=True,
            group_id=group.id,
        )
        # Site-managed accounts have no portal password: a random hash means the
        # login form can never be satisfied, so these users are API-only.
        user.set_password(os.urandom(32).hex())
        db.session.add(user)
    else:
        user.group_id = group.id
        user.is_active_user = True
        if email:
            existing = User.query.filter_by(email=email).first()
            if existing is None or existing.id != user.id:
                # Keep the row unique without silently stealing another account's
                # email; the Appwrite id stays the identity either way.
                user.email = f'{appwrite_id}@users.vivus.local'

    db.session.commit()

    raw_key, key_hash, key_prefix = ApiKey.generate_key()
    api_key = ApiKey(
        user_id=user.id,
        name=f'site:{appwrite_id}',
        key_hash=key_hash,
        key_prefix=key_prefix,
    )
    db.session.add(api_key)
    db.session.commit()

    return {
        'userId': user.id,
        'username': user.username,
        'role': role,
        'group': group.name,
        'created': created,
        'apiKey': raw_key,
        'keyId': api_key.id,
        'keyPrefix': key_prefix,
    }, None


@site_sync_bp.route('/sync', methods=['POST'])
def sync():
    if not _authorized():
        return jsonify({'error': 'unauthorized'}), 401
    payload = request.get_json(silent=True) or {}
    result, error_response = _sync_user(payload)
    if result is None:
        return error_response
    # The raw key is included once, for the caller to store encrypted.
    return jsonify({
        'ok': True,
        'user': {
            'userId': result['userId'],
            'username': result['username'],
            'role': result['role'],
            'group': result['group'],
            'created': result['created'],
            'keyPrefix': result['keyPrefix'],
        },
        'apiKey': result['apiKey'],
        'keyId': result['keyId'],
    }), 200


@site_sync_bp.route('/policy', methods=['POST'])
def policy():
    """Resolve the model allowlist for a raw API key.

    Called by the proxy (server.mjs resolveCallerPolicy) on a cache miss. The
    proxy caches the answer for VIVUS_PERMISSION_TTL_MS, so a revoked or
    downgraded key stops working within that window rather than instantly.

    Body: {"key": "sk-vivus-..."}
    Returns 200 {"ok": true, "policy": {"allowed": [...]}} or 401.
    """
    if not _authorized():
        return jsonify({'error': 'unauthorized'}), 401
    payload = request.get_json(silent=True) or {}
    raw_key = str(payload.get('key') or '')
    if not raw_key:
        return jsonify({'error': 'key is required'}), 400

    api_key = ApiKey.lookup(raw_key)
    if api_key is None:
        return jsonify({'error': 'invalid or revoked key'}), 401
    user = api_key.user
    if not user.is_active:
        return jsonify({'error': 'user disabled'}), 401

    # The portal is shared with the vivus-agent CLI and the VS Code extension,
    # which authenticate through OAuth PKCE (/v1/oauth/token -> create_api_key)
    # and hold keys predating this feature. Those keys must keep working exactly
    # as they do today, so enforcement is scoped to site-issued keys only:
    #
    #   - site-issued keys (name 'site:<appwriteId>') get the tier allowlist
    #     derived from the website's trusted account labels;
    #   - every other key (CLI, VS Code, manually created, the site's shared
    #     fallback key) is unrestricted, preserving current behaviour.
    #
    # Set SITE_SYNC_ENFORCE_ALL=1 to enforce the tier allowlist for every key
    # once the CLI/extension have been migrated onto site-issued keys.
    enforce_all = os.getenv('SITE_SYNC_ENFORCE_ALL', '0') == '1'
    site_issued = str(api_key.name or '').startswith('site:')
    if not (enforce_all or site_issued):
        return jsonify({'ok': True, 'policy': {'allowed': ['*'], 'role': 'unrestricted', 'enforced': False}})

    role = _role_for_user(user)
    allowed = list(ROLE_PERMISSIONS[role]['models'])
    return jsonify({'ok': True, 'policy': {'allowed': allowed, 'role': role, 'enforced': True}})


def _role_for_user(user):
    """Recover the role a synced user was given, from their portal group.

    The site sends the role on every sync and the group is rewritten to match, so
    the group name is the durable record of the role. An unsynced (manually
    created) user has no site group and is treated as 'free'.
    """
    if user.is_admin:
        return 'admin'
    group = user.group
    if group is None:
        return 'free'
    for role, name in ROLE_TO_GROUP.items():
        if group.name == name:
            return role
    return 'free'


@site_sync_bp.route('/keys/revoke', methods=['POST'])
def revoke_key():
    if not _authorized():
        return jsonify({'error': 'unauthorized'}), 401
    payload = request.get_json(silent=True) or {}
    appwrite_id = str(payload.get('appwriteId') or '').strip()
    key_id = payload.get('keyId')
    if not appwrite_id or not isinstance(key_id, int):
        return jsonify({'error': 'appwriteId and integer keyId are required'}), 400

    user = User.query.filter_by(username=_username_for(appwrite_id, '')).first()
    if user is None:
        return jsonify({'error': 'unknown account'}), 404
    api_key = ApiKey.query.get(key_id)
    if api_key is None or api_key.user_id != user.id:
        return jsonify({'error': 'key not owned by this account'}), 404
    api_key.is_active = False
    db.session.commit()
    return jsonify({'ok': True, 'revoked': key_id})