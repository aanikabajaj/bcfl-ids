"""What the live page needs for its two open-ended scenarios: the operator's local re-baseline and the extra rules for quiet attackers.

The re-baseline is the one the experiments measured (live.lab_run, --profile drift-repair), called on the page's agents, so the page does not
have its own version of it.
"""
from __future__ import annotations

from argparse import Namespace

from .edge import EdgeAgent
from .lab_run import Run
from .profile import NewServerVote, ServerVolumeVote
from .rebaseline import SHAPE_LIMIT

COLLECT_SECONDS = 900.0        # stream seconds of confirmed traffic before the re-baseline, as measured
LEARN_SECONDS = 960.0          # lead-in needed by the extra rules (the volume rule learns for 900 s)
SLOW_DEVICES = (2, 3, 5)       # which devices carry the slow attacker in the lab_slow scenario
SLOW_PER_MINUTE = 30.0


def add_extra_rules(agent: EdgeAgent) -> None:
    """The three optional rules for quiet attackers (docs/SLOW_ATTACKER.md, docs/KNOWN_SERVER.md)."""
    agent.set_slow_vote(10.0, 20)
    agent.new_server_vote = NewServerVote()
    agent.server_volume_vote = ServerVolumeVote()


class _Holder:
    """The few attributes Run._rebaseline reads."""

    def __init__(self, agents: dict, confirmed_at: float, seed: int) -> None:
        self.agents = agents
        self.a = Namespace(drift_at=0.0, operator_confirm_after=confirmed_at, seed=seed, rebaseline_confirmed_only=True, rebaseline_novel_persist=0.2,
                           rebaseline_novel_burst=0.0, rebaseline_novel_shape=SHAPE_LIMIT, rebaseline_crossfit=True, rebaseline_adaptive=True,
                           rebaseline_folds=5, rebaseline_q=0.99, rebaseline_q_lo=0.97, rebaseline_tail_ratio=3.0)


def rebaseline(agents: dict, confirmed_at: float, seed: int = 0) -> dict:
    """Re-train every device on the traffic confirmed since `confirmed_at` and install its own model and threshold. Nothing is shared.
    Returns per device the rows used; a device with too little confirmed traffic keeps its model."""
    info = Run._rebaseline(_Holder(agents, confirmed_at, seed), "local")
    done = info.get("threshold_before_after", {})
    return {"retrained": {int(d): v[2] for d, v in done.items()}, "kept_old_model": [d for d in agents if str(d) not in done]}
