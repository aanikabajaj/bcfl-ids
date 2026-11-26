"""Live federated rounds get the safeguards by default, and only an explicit choice removes them."""
from argparse import Namespace

import pytest

from live.lab_engine import LabEngine
from live.rebaseline import apply_profile, rounds_held


def _args(**kw):
    base = dict(profile="", federate=True, no_safeguards=False, update_rows=0, anchor_rows=0, anchor_own=False, rank_min=None,
                anchor_primary=False, drift_min=0.0)
    return Namespace(**{**base, **kw})


def test_federated_runs_are_guarded_by_default():
    a = _args()
    apply_profile(a)
    assert (a.update_rows, a.anchor_rows, a.anchor_own, a.rank_min, a.anchor_primary, a.drift_min) == (1500, 300, True, 0.3, True, 0.05)
    explicit = _args(update_rows=3000, drift_min=0.2)
    apply_profile(explicit)
    assert (explicit.update_rows, explicit.drift_min) == (3000, 0.2)          # explicit values win


def test_safeguards_are_left_out_only_when_asked_or_not_federating():
    for a in (_args(no_safeguards=True), _args(federate=False)):
        apply_profile(a)
        assert (a.update_rows, a.anchor_rows, a.drift_min, a.anchor_primary) == (0, 0, 0.0, False)


def test_live_page_engine_defaults_to_safeguards_on():
    engine = LabEngine()
    assert engine.status()["safeguards"] == "on"
    engine.configure(safeguards="off")
    assert engine.safeguards == "off"
    with pytest.raises(ValueError):
        engine.configure(safeguards="maybe")


def test_guarded_runs_never_run_rounds():
    a = _args(operator_confirm_after=0.0, rebaseline="")
    apply_profile(a)
    assert rounds_held(a, False) and rounds_held(a, True) and a.profile == ""


def test_a_confirmation_gives_the_local_rebaseline_not_rounds():
    a = _args(operator_confirm_after=600.0, rebaseline="", rebaseline_crossfit=False, rebaseline_adaptive=False, rebaseline_confirmed_only=None,
              rebaseline_novel_persist=None, rebaseline_novel_burst=None, min_rows=None)
    apply_profile(a)
    assert (a.profile, a.rebaseline, a.min_rows) == ("drift-repair", "local", 100)
    assert rounds_held(a, True)                # still off after the re-baseline


def test_rounds_run_only_when_asked_or_without_safeguards():
    for a in (_args(allow_rounds=True), _args(no_safeguards=True), _args(federate=False)):
        apply_profile(a)
        assert not rounds_held(a, False)
    held = _args(allow_rounds=True, hold_rounds=True)     # the older option keeps its meaning: held until the re-baseline only
    apply_profile(held)
    assert rounds_held(held, False) and not rounds_held(held, True)


def test_live_page_runs_rounds_only_when_forced_or_unsafe():
    engine = LabEngine()
    engine.configure(federate=True)
    assert engine.rounds_held and engine.status()["rounds_held"]
    for mode in ("forced", "off"):
        engine.configure(safeguards=mode)
        assert not engine.rounds_held
