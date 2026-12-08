"""The live page's option to alert on destinations a device never used."""
import asyncio

import pytest

from live import lab_engine

pytestmark = pytest.mark.skipif(not (lab_engine.PROFILES.exists() and (lab_engine.AE_LAB / "model.npz").exists()), reason="the lab model or profiles are not built")


def run(scenario: str, new_destinations: bool) -> lab_engine.LabEngine:
    async def go():
        engine = lab_engine.LabEngine()
        engine.configure(scenario=scenario, speed=40, federate=False, new_destinations=new_destinations)
        engine.start()
        await engine.task
        return engine

    return asyncio.run(go())


def share(engine, family):
    flagged, total = engine.by_family[family]
    return flagged / total


def test_quiet_attacks_on_new_hosts_are_caught_only_with_the_option():
    plain, with_it = run("lab_attacks", False), run("lab_attacks", True)
    assert share(plain, "gafgyt_junk") < 0.05 and share(with_it, "gafgyt_junk") > 0.95
    assert with_it.counters["fp"] <= plain.counters["fp"] * 1.1


def test_it_is_off_by_default_and_needs_the_profiles(monkeypatch, tmp_path):
    assert lab_engine.LabEngine().status()["new_destinations"] is False
    monkeypatch.setattr(lab_engine, "PROFILES", tmp_path / "missing.json")
    with pytest.raises(ValueError, match="lab_profile"):
        lab_engine.LabEngine().configure(new_destinations=True)


def test_confirmed_destinations_stop_raising_alerts():
    engine = lab_engine.LabEngine()
    engine.devices = [1]
    engine.configure(scenario="lab_change", new_destinations=True)
    engine._build((120.0, None), 120.0)
    agent = engine.agents[1]
    new = 12345 * 65536 + 443
    assert agent.profile.novel([new])[0]
    engine.confirm_at = 10.0
    agent.train_meta.append((11.0, new, 0))
    engine._accept_destinations()
    assert not agent.profile.novel([new])[0]
