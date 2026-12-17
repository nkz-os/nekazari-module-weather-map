"""The two nightly jobs: one tenant's failure neither stops the others nor passes as success."""
import importlib.util
from pathlib import Path

import pytest

import app.zone_accumulator as za
from app.sources import ParcelListingError

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_cog_generator.py"


@pytest.fixture
def cog():
    spec = importlib.util.spec_from_file_location("run_cog_generator", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _parcels(tenant_id):
    if tenant_id == "tenant-a":
        raise ParcelListingError("broker unreachable")
    return [{"id": "urn:ngsi-ld:AgriParcel:p1"}]


@pytest.mark.asyncio
async def test_cog_job_never_generates_for_a_tenant_it_could_not_read(cog, monkeypatch):
    """With no parcels the generator clears the tenant's raster pointers."""
    ran = []

    async def run(tenant_id, *_):
        ran.append(tenant_id)

    monkeypatch.setattr(cog, "discover_tenants", lambda _: ["tenant-a", "tenant-b"])
    monkeypatch.setattr(cog, "fetch_tenant_parcels", _parcels)
    monkeypatch.setattr(cog, "run_for_tenant", run)
    assert await cog.main() == 1
    assert ran == ["tenant-b"]


@pytest.mark.asyncio
async def test_zone_job_reports_a_failed_tenant(monkeypatch):
    ran = []

    async def run(tenant_id):
        await _parcels(tenant_id)
        ran.append(tenant_id)

    monkeypatch.setattr(za, "discover_tenants", lambda _: ["tenant-a", "tenant-b"])
    monkeypatch.setattr(za, "run_for_tenant", run)
    assert await za.main() == 1
    assert ran == ["tenant-b"]


@pytest.mark.asyncio
async def test_no_tenants_is_a_clean_run(cog, monkeypatch):
    monkeypatch.setattr(cog, "discover_tenants", lambda _: [])
    monkeypatch.setattr(za, "discover_tenants", lambda _: [])
    assert await cog.main() == 0
    assert await za.main() == 0


def _record(observed_at, **kwargs):
    from app.records import build_agri_parcel_record

    return build_agri_parcel_record(
        tenant_id="tenant-a", parcel_id="urn:ngsi-ld:AgriParcel:p1",
        geometry={"type": "Point", "coordinates": [0, 0]}, metrics={}, observed_at=observed_at, **kwargs)


@pytest.mark.asyncio
async def test_repeated_nightly_run_writes_one_record_per_parcel(monkeypatch):
    """Kubernetes repeats the whole job when one tenant fails."""
    from unittest.mock import AsyncMock

    from app import cog_generator as cg

    written = []

    async def write(_tenant, record):
        written.append(record)

    clock = iter(["2026-12-17T03:10:00+00:00", "2026-12-17T03:10:00+00:00",
                  "2026-12-17T03:40:00+00:00", "2026-12-17T03:40:00+00:00"])

    class Clock(cg.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(next(clock))

    monkeypatch.setattr(cg, "datetime", Clock)
    monkeypatch.setattr(cg, "_generate_and_upload_cogs", AsyncMock())
    monkeypatch.setattr(cg, "compute_zonal_stats", lambda *_: {"date": "2026-12-17", "metrics": {}})
    monkeypatch.setattr(cg, "guard_frozen_metrics", AsyncMock())
    monkeypatch.setattr(cg, "upsert_record", write)
    square = {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]}
    parcels = [{"id": "urn:ngsi-ld:AgriParcel:p1", "location": square}]
    for _ in range(2):
        await cg.run_for_tenant("tenant-a", parcels, "2026-12-17", "2026-12-17")

    assert len(written) == 2
    assert written[0]["id"] == written[1]["id"]
    assert written[1]["dateObserved"]["value"]["@value"] == "2026-12-17T03:40:00Z"


def test_daily_ids_still_sort_by_day_among_timed_ones():
    from app.sources import _record_timestamp

    before = _record("2026-12-16T23:59:59Z")["id"]
    daily = _record("2026-12-17T03:10:00Z", one_per_day=True)["id"]
    later = _record("2026-12-17T09:00:00Z")["id"]
    stamps = [_record_timestamp(i) for i in (before, daily, later)]
    assert None not in stamps and stamps == sorted(stamps)
