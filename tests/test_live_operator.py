"""The live page's open-ended scenarios: the operator's confirmation, the re-training and the extra rules."""
import asyncio

import numpy as np
import pytest

from live import operator_demo
from live.lab_engine import AE_LAB, OPEN_SCENARIOS, LabEngine
from live.sources import EndlessSource


def test_change_starts_in_the_middle_of_a_chunk():
    plain = EndlessSource(2, seed=1, attack_prob=0.0)
    changed = EndlessSource(2, seed=1, attack_prob=0.0)
    plain.pop(100.0), changed.pop(100.0)
    changed.change_now(100.0)
    a, _ = plain.pop(400.0)
    b, y = changed.pop(400.0)
    assert len(b) == len(y)
    assert [p.t for p in b] == sorted(p.t for p in b) and min(p.t for p in b) >= 100.0
    new = [p for p in b if 8443 in (p.sport, p.dport)]
    assert new and min(p.t for p in new) >= 100.0 and max(p.t for p in new) > 300.0      # rest of this chunk and the next
    assert len(b) - len(new) == len(a)                                                    # the other traffic is unchanged


def test_buttons_are_refused_out_of_order():
    eng = LabEngine()
    with pytest.raises(ValueError):
        eng.request_change()
    eng.running, eng.scenario = True, "lab_change"
    with pytest.raises(ValueError):
        eng.request_confirm()
    eng.request_change()
    with pytest.raises(ValueError):
        eng.request_change()
    eng.change_at = 10.0
    eng.request_confirm(True)
    assert eng.mistakes
    with pytest.raises(ValueError):
        eng.request_confirm()


def test_configure_accepts_open_scenarios_and_extra_rules():
    eng = LabEngine()
    for name in OPEN_SCENARIOS:
        eng.configure(scenario=name, extra_rules=True)
        assert eng.scenario == name and eng.extra_rules


@pytest.mark.skipif(not AE_LAB.exists(), reason="lab model not trained")
def test_change_confirm_retrain_end_to_end(monkeypatch):
    monkeypatch.setattr(operator_demo, "COLLECT_SECONDS", 200.0)
    eng = LabEngine()
    eng.devices = [2, 9]
    eng.configure(scenario="lab_change", speed=40)
    seen = []

    class Page:
        async def send_text(self, text):
            seen.append(text)
            if eng.change_at is None and not eng._want_change:
                eng.request_change()
            elif eng.change_at is not None and eng.confirm_at is None and not eng._want_confirm:
                eng.request_confirm()
            if eng.retrain is not None and eng.now > eng.confirm_at + 240.0:
                eng.running = False

    async def go():
        eng.listeners.add(Page())
        eng.start()
        await asyncio.wait_for(eng.task, 240)

    asyncio.run(go())
    assert sorted(eng.retrain["retrained"]) == [2, 9]
    assert eng.operator_state()["stage"] == "done"
    assert {ag.scorer.version for ag in eng.agents.values()} != {1}
    assert eng.agents[2].threshold != eng.agents[9].threshold
    assert np.isfinite(eng.threshold)
