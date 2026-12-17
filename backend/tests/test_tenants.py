import pytest

from app import tenants


def test_env_override_wins(monkeypatch):
    monkeypatch.setenv("MONITORED_TENANTS", "a, b ,c")
    assert tenants.discover_tenants("MONITORED_TENANTS") == ["a", "b", "c"]


def test_db_discovery_when_no_override(monkeypatch):
    monkeypatch.delenv("MONITORED_TENANTS", raising=False)
    monkeypatch.setattr(tenants, "_discover_from_db", lambda: ["t1", "t2"])
    assert tenants.discover_tenants("MONITORED_TENANTS") == ["t1", "t2"]


def test_empty_fallback_never_default(monkeypatch):
    monkeypatch.delenv("COG_TENANTS", raising=False)
    monkeypatch.setattr(tenants, "_discover_from_db", lambda: [])
    assert tenants.discover_tenants("COG_TENANTS") == []


def test_postgres_url_built_from_parts(monkeypatch):
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "h")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "d")
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p")
    assert tenants._postgres_url() == "postgresql://u:p@h:5432/d"


def test_postgres_url_empty_without_password(monkeypatch):
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    assert tenants._postgres_url() == ""


def test_db_discovery_reads_the_installations_view(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    conn = MagicMock()
    cur = conn.cursor.return_value
    cur.fetchall.return_value = [("tenant-a",)]
    fake_psycopg2 = MagicMock()
    fake_psycopg2.connect.return_value = conn
    monkeypatch.setitem(sys.modules, "psycopg2", fake_psycopg2)
    monkeypatch.setenv("POSTGRES_URL", "postgresql://u:p@db:5432/x")

    assert tenants._discover_from_db() == ["tenant-a"]
    assert "FROM module_installations" in cur.execute.call_args.args[0]


def _fake_psycopg2(monkeypatch, connect):
    import sys
    from types import SimpleNamespace

    class OperationalError(Exception):
        pass

    fake = SimpleNamespace(OperationalError=OperationalError, connect=lambda url: connect(OperationalError))
    monkeypatch.setitem(sys.modules, "psycopg2", fake)
    monkeypatch.setenv("POSTGRES_URL", "postgresql://u:p@db:5432/x")
    monkeypatch.delenv("COG_TENANTS", raising=False)
    monkeypatch.setattr(tenants, "CONNECT_RETRY_DELAYS_S", (0, 0))


def test_unreachable_database_is_not_an_empty_platform(monkeypatch):
    calls = []

    def refuse(error):
        calls.append(1)
        raise error("connection refused")

    _fake_psycopg2(monkeypatch, refuse)
    with pytest.raises(tenants.TenantDiscoveryError):
        tenants.discover_tenants("COG_TENANTS")
    assert len(calls) == 3


def test_database_that_comes_up_late_is_read(monkeypatch):
    from unittest.mock import MagicMock

    conn = MagicMock()
    conn.cursor.return_value.fetchall.return_value = [("tenant-a",)]
    outcomes = ["refused", conn]

    def connect(error):
        outcome = outcomes.pop(0)
        if outcome == "refused":
            raise error("connection refused")
        return outcome

    _fake_psycopg2(monkeypatch, connect)
    assert tenants.discover_tenants("COG_TENANTS") == ["tenant-a"]


def test_missing_credentials_are_an_error(monkeypatch):
    for name in ("COG_TENANTS", "POSTGRES_URL", "POSTGRES_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(tenants.TenantDiscoveryError):
        tenants.discover_tenants("COG_TENANTS")
