"""Dynamic tenant discovery for weather-map scheduled jobs.

Resolution order: env override → module_installations (active-tenant
registry; tenant_limits was retired) → empty (NEVER 'default'). Keeps
weather-map multitenant and hermetic: callers loop per tenant with
NGSILD-Tenant scoping.
"""
from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)

# The job's pod can start before the database or its own network is up.
CONNECT_RETRY_DELAYS_S = (2, 5, 10, 20)


def _postgres_url() -> str:
    url = os.getenv("POSTGRES_URL", "").strip()
    if url:
        return url
    host = os.getenv("POSTGRES_HOST", "postgresql-service")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "nekazari")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "")
    if not password:
        return ""
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


class TenantDiscoveryError(RuntimeError):
    """The tenant list could not be read. Never means "no tenants"."""


def _connect(url: str):
    """Connect, waiting out a database or a pod network that is not up yet."""
    import psycopg2

    for delay in CONNECT_RETRY_DELAYS_S:
        try:
            return psycopg2.connect(url)
        except psycopg2.OperationalError as exc:
            logger.warning("tenants: database not reachable, next attempt in %s s: %s", delay, exc)
            time.sleep(delay)
    return psycopg2.connect(url)


def _discover_from_db() -> list[str]:
    url = _postgres_url()
    if not url:
        raise TenantDiscoveryError("no POSTGRES credentials")
    try:
        conn = _connect(url)
        try:
            cur = conn.cursor()
            # Canonical active-tenant registry (tenant_limits was retired).
            # 'platform' is a system pseudo-tenant with no agronomic parcels.
            cur.execute(
                "SELECT DISTINCT tenant_id FROM module_installations "
                "WHERE tenant_id IS NOT NULL AND tenant_id != '' "
                "AND tenant_id <> 'platform' "
                "ORDER BY tenant_id"
            )
            rows = [r[0] for r in cur.fetchall()]
            cur.close()
            return rows
        finally:
            conn.close()
    except Exception as exc:
        raise TenantDiscoveryError(f"database read failed: {exc}") from exc


def discover_tenants(env_override_var: str) -> list[str]:
    """Active tenants for a scheduled job.

    1. env override (``env_override_var``, comma-separated) — escape hatch.
    2. module_installations (active-tenant registry).
    3. [] — skip and warn (never 'default').

    Raises TenantDiscoveryError when the registry cannot be read.
    """
    override = os.getenv(env_override_var, "").strip()
    if override:
        return [t.strip() for t in override.split(",") if t.strip()]
    found = _discover_from_db()
    if found:
        logger.info("tenants: discovered %d from module_installations: %s", len(found), found)
        return found
    logger.warning("tenants: none discovered (no override, empty DB) — skipping run")
    return []
