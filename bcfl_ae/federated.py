"""Federated training of the benign-only autoencoder, with the same attacks, trust gate, reputation and
aggregation rules as the classifier simulator (imported, not copied), plus a ledger record per verdict.

Attacks that need labels have no labels to flip here, so they become data poisoning: the attacker trains
the autoencoder on attack traffic as if it were normal (label_flip, scaling) or slips one family into
its "normal" data (targeted_evasion). Update-level and statistics attacks carry over unchanged.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

from bcfl_ids import attacks as atk
from bcfl_ids.config import DEFENCES, DEVICE_IDS, REP_PROBATION, SimConfig, TARGET_FAMILY
from bcfl_ids.defences import GateVerdict, aggregate, score_updates
from bcfl_ids.ledger import InMemoryLedger, canonical_hash
from bcfl_ids.model import load_flat, to_flat
from bcfl_ids.scaler import Scale, aggregate_pooled, aggregate_robust, client_stats, poison_stats
from bcfl_ids.simulator import choose_attackers, weights_hash

from .data import AEClient
from .detect import DetectParams, agree_threshold, client_error_stats, evaluate
from .model import Autoencoder, initial_weights, row_errors

AE_LR = 1e-3
AE_BATCH = 128


def ae_config(**kw) -> SimConfig:
    kw.setdefault("lr", AE_LR)
    kw.setdefault("batch_size", AE_BATCH)
    return SimConfig(**kw)


def shared_scale(clients: list[AEClient], cfg: SimConfig, attackers: list[int]) -> Scale:
    stats = []
    for c in clients:
        s = client_stats(c.x_train)
        if cfg.attack == "scaler_poison" and c.device in attackers:
            s = poison_stats(s)
        stats.append(s)
    return aggregate_robust(stats, cfg.trim) if DEFENCES[cfg.defence].robust_scaler else aggregate_pooled(stats)


def poisoned_training_set(c: AEClient, attack: str, scale: Scale) -> torch.Tensor:
    """What a data-poisoning attacker feeds its autoencoder as 'normal' traffic."""
    if attack == "targeted_evasion":
        x = c.x_train
        target = c.x_attack[c.y_attack == TARGET_FAMILY]
        reps = max(1, (len(x) // 2) // max(1, len(target)))
        x = np.concatenate([x, np.tile(target, (reps, 1))])
    else:  # label_flip, scaling, and the poison half of the adaptive attacker
        x = c.x_attack
    return torch.from_numpy(scale.apply(x))


def local_train(model, w: torch.Tensor, x: torch.Tensor, cfg: SimConfig, generator: torch.Generator) -> torch.Tensor:
    load_flat(model, w.clone())
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for _ in range(cfg.local_epochs):
        order = torch.randperm(len(x), generator=generator)
        for s in range(0, len(x), cfg.batch_size):
            xb = x[order[s : s + cfg.batch_size]]
            opt.zero_grad(set_to_none=True)
            ((model(xb) - xb) ** 2).mean().backward()
            opt.step()
    return to_flat(model) - w


def run_ae_simulation(
    clients: list[AEClient],
    cfg: SimConfig,
    params: DetectParams | None = None,
    ledger=None,
    on_round: Callable[[dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    eval_split: str | None = "test",
    eval_frac: float = 1.0,
    eval_at_end: bool = True,
    trusted_cfg: dict | None = None,
) -> dict:
    """`trusted_cfg` (optional, off by default): enables the coordinator's trusted-data check (bcfl_ae/trusted.py); keys per_device, max_ratio,
    use_attack, attack_per_device, attack_drop, seed. An update it rejects is excluded exactly like one the trust gate rejected."""
    params = params or DetectParams()
    started = time.time()
    defence = DEFENCES[cfg.defence]
    if defence.fog:
        raise ValueError("fog gating is only implemented for the dataset classifier (bcfl_ids), not for the autoencoder")
    attackers = choose_attackers(cfg)
    ledger = ledger if ledger is not None else InMemoryLedger()
    for c in clients:
        ledger.register(c.device)

    scale = shared_scale(clients, cfg, attackers)
    train_x = {c.device: torch.from_numpy(scale.apply(c.x_train)) for c in clients}
    val_x = {c.device: torch.from_numpy(scale.apply(c.x_val_benign)) for c in clients}
    poison_x = {c.device: poisoned_training_set(c, cfg.attack, scale) for c in clients if c.device in attackers and cfg.attack in atk.DATA_ATTACKS}

    torch.manual_seed(cfg.seed)
    model = Autoencoder()
    w = initial_weights(cfg.seed)
    trusted = None
    if trusted_cfg:
        from .trusted import build_trusted
        trusted = build_trusted(clients, scale, **trusted_cfg)
    sizes = torch.tensor([float(len(train_x[c.device])) for c in clients])
    history, records = [], []
    false_rejects = attacker_rejects = attacker_rounds = honest_rounds = 0

    for round_no in range(1, cfg.rounds + 1):
        if should_stop and should_stop():
            break
        attack_gen = torch.Generator().manual_seed(cfg.seed * 7919 + round_no)
        updates, poison_updates = {}, []
        for c in clients:
            gen = torch.Generator().manual_seed(cfg.seed * 1000 + round_no * 10 + c.device)
            malicious = c.device in attackers
            x = poison_x[c.device] if malicious and cfg.attack in atk.DATA_ATTACKS else train_x[c.device]
            update = local_train(model, w, x, cfg, gen)
            if malicious and cfg.attack not in atk.CRAFTED_ATTACKS:
                update = atk.post_train_update(cfg.attack, update, w, attack_gen)
            updates[c.device] = update
            if malicious and cfg.attack == "adaptive_gate":
                px = torch.from_numpy(scale.apply(c.x_attack))
                poison_updates.append(local_train(model, w, px, cfg, gen))

        if attackers and cfg.attack in atk.CRAFTED_ATTACKS:
            honest = torch.stack([updates[c.device] for c in clients if c.device not in attackers])
            poison = torch.stack(poison_updates).mean(0) if poison_updates else honest.mean(0)
            crafted = atk.craft_update(cfg.attack, honest, len(attackers), len(clients), poison, cfg.cos_min, cfg.ratio_max, attack_gen)
            for a in attackers:
                updates[a] = crafted

        stack = torch.stack([updates[c.device] for c in clients])
        verdicts = score_updates(stack, cfg.cos_min, cfg.ratio_max)
        if not defence.gate:
            verdicts = [GateVerdict(v.cosine, v.norm_ratio, True, max(v.score, 50), "gate disabled") for v in verdicts]

        t_verdicts = trusted.verdicts(model, w, stack, [c.device for c in clients]) if trusted is not None else None
        keep, round_records = [], []
        for i, c in enumerate(clients):
            v = verdicts[i]
            if t_verdicts is not None and not t_verdicts[i]["ok"] and v.passed:
                v = GateVerdict(v.cosine, v.norm_ratio, False, min(v.score, 0), f"trusted-data check: error on normal rows x{t_verdicts[i]['ratio']:.2f}"
                                + (f", on known attacks x{t_verdicts[i]['attack_ratio']:.2f}" if t_verdicts[i]["attack_ratio"] is not None else ""))
            rep_before = ledger.reputation(c.device)
            on_probation = defence.reputation and rep_before < REP_PROBATION
            included = v.passed and not on_probation
            record = {
                "round": round_no, "client": c.device, "cosine": v.cosine, "norm_ratio": v.norm_ratio, "score": v.score,
                "gate_passed": v.passed, "on_probation": on_probation, "included": included,
                "reason": v.reason if not on_probation or not v.passed else "passed the gate, but on probation",
                "update_hash": weights_hash(updates[c.device]),
            }
            record_hash = canonical_hash(record)
            entry = ledger.submit(round_no, c.device, v.score, record["update_hash"], record_hash)
            record = {**record, "record_hash": record_hash, "rep_before": entry["rep_before"], "rep_after": entry["rep_after"], "malicious": c.device in attackers}
            round_records.append(record)
            if included:
                keep.append(i)
            if c.device in attackers:
                attacker_rounds += 1
                attacker_rejects += not v.passed
            else:
                honest_rounds += 1
                false_rejects += not v.passed
        step = torch.zeros_like(w) if not keep else aggregate(stack[keep], sizes[keep], defence.agg, cfg.trim, cfg.krum_f)
        w = w + step
        if not torch.isfinite(w).all():
            w = torch.nan_to_num(w, nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)
        model_hash = weights_hash(w)
        ledger.anchor_model(round_no, model_hash)
        records.extend(round_records)

        load_flat(model, w)
        honest_val = [val_x[c.device] for c in clients if c.device not in attackers]
        val_error = float(np.mean([row_errors(model, v.numpy()).mean() for v in honest_val]))
        row = {"round": round_no, "accepted": len(keep), "model_hash": model_hash, "clients": round_records, "attackers": attackers, "val_error": val_error}
        history.append(row)
        if on_round:
            on_round(row)

    load_flat(model, w)
    model.eval()
    trim = cfg.trim if defence.robust_scaler else None
    stats = [client_error_stats(model, scale, c.x_val_benign) for c in clients]
    threshold = agree_threshold(stats, params, trim)
    final = evaluate(model, scale, threshold, clients, params, eval_split, eval_frac, attackers) if eval_split and eval_at_end else None
    return {
        "config": {**cfg.to_dict(), "attacker_ids": attackers}, "params": params.__dict__, "final": final, "history": history, "records": records,
        "reputation": {c.device: ledger.reputation(c.device) for c in clients},
        "false_reject_rate": false_rejects / max(1, honest_rounds),
        "attacker_reject_rate": attacker_rejects / attacker_rounds if attacker_rounds else None,
        "weights": w, "scale": scale, "threshold": threshold, "error_stats": stats,
        "elapsed_s": time.time() - started, "ledger_backend": ledger.backend,
    }
