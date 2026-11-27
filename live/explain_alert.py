"""Why did this alert start? Names the rule that raised it and says what that rule saw.

The model's "worst features" only explain alerts that rest on the model's flags. The volume and new-endpoint rules do not use the model, so
showing features for them would explain something else.
"""
from __future__ import annotations

import socket
import struct

import numpy as np

from .edge import EdgeAgent

NAMES = {"model": "the model's vote", "slow": "the slow vote", "new_server": "the unfamiliar-server vote", "server_volume": "the server volume rule",
         "new_endpoint": "the new-endpoint count"}
USES_FLAGS = ("model", "slow", "new_server")          # rules built on the model's flagged rows


def endpoint_name(key: int) -> str:
    addr, port = divmod(int(key), 65536)
    return f"{socket.inet_ntoa(struct.pack('!I', addr))}:{port}" if addr < (1 << 32) else f"(non-IPv4):{port}"


def _detail(agent: EdgeAgent, rule: str) -> str:
    if rule == "model":
        return f"more than half of the rows of the last {agent.vote.seconds:g} s were flagged" if hasattr(agent.vote, "seconds") else "most recent rows were flagged"
    if rule == "slow":
        return f"more than half of the rows of the last {agent.slow_vote.seconds:g} s were flagged, too few for the model's vote"
    if rule == "new_server":
        return (f"flagged traffic to servers this device did not use while learning: at least {agent.new_server_vote.minimum} rows "
                f"in {agent.new_server_vote.seconds:g} s")
    if rule == "server_volume":
        o = agent.server_volume_vote.last_over
        if o is None:
            return "a familiar server was sent far more than before"
        return (f"{o['packets']} packets / {o['bytes']:,} bytes to {endpoint_name(o['endpoint'])} in {agent.server_volume_vote.seconds:g} s; "
                f"the limit is {o['packet_limit']} / {o['byte_limit']:,}")
    return f"at least {agent.novelty_k} packets to endpoints outside the learned profile in {agent.novelty_seconds:g} s"


def explain_alert(agent: EdgeAgent, res: dict, j: int) -> dict:
    """For the alert that is on at row `j` of `res` (the result of agent.process): the rules that raised it, what each saw, and, only when a
    rule rests on the model's flags, the worst features of the latest flagged row up to `j`."""
    fired = [name for name, rows in res["rules"].items() if rows[j]]
    if not fired:           # a delayed confirmation: the alert shows later than the vote that raised it
        fired = [name for name, rows in res["rules"].items() if rows[: j + 1].any()] or ["model"]
    out = {"rules": [{"rule": r, "name": NAMES[r], "detail": _detail(agent, r)} for r in fired], "top_features": []}
    if any(r in USES_FLAGS for r in fired):
        flagged = np.flatnonzero(res["flag"][: j + 1])
        row = int(flagged[-1]) if len(flagged) else j
        out["top_features"] = agent.scorer.top_features(res["x"][row])
    return out
