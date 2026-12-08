"""The same defended aggregation over a real network protocol, using Flower client and server processes.

Optional: install requirements-flower.txt. The experiments and dashboard use the in-process
simulator because it is exactly repeatable; this module shows the logic runs over gRPC too.

    python -m bcfl_ids.flower_app --rounds 3            # starts a server and 9 client processes
    python -m bcfl_ids.flower_app --rounds 3 --verify [--ipfs] [--chain http://127.0.0.1:8545]

With --verify (off by default) each client process makes its own key and signs its statistics and updates, the server
stores them by hash and refuses what is unsigned, and the run is re-checked at the end with the same code as the
dashboard's, using the addresses the clients published themselves.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from . import zk
from .chain import ChainLedger, audit
from .config import DEFENCES, DEMO_DIR, RUNTIME_DIR, SimConfig
from .defences import aggregate, score_updates
from .ledger import InMemoryLedger, canonical_hash, sha256_hex
from .metrics import summarise
from .model import Detector, initial_weights, load_flat
from .reverify import recheck_run
from .storage import DEFAULT_IPFS_API, IpfsClient, UpdateStore
from .scaler import ClientStats, aggregate_robust, client_stats, scale_bytes, stats_bytes, stats_from_bytes
from .signing import KIND_STATS, KIND_UPDATE, DeviceKey, signed_by
from .simulator import ClientData, evaluate_cube, local_train, update_bytes, weights_hash

ADDRESS = "127.0.0.1:8088"


def _shapes() -> list[tuple[int, ...]]:
    return [tuple(p.shape) for p in Detector().parameters()]


def to_arrays(w: torch.Tensor) -> list[np.ndarray]:
    out, start = [], 0
    for shape in _shapes():
        size = int(np.prod(shape))
        out.append(w[start : start + size].reshape(shape).numpy())
        start += size
    return out


def to_flat(arrays: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([np.asarray(a).ravel() for a in arrays]).astype(np.float32))


def load_demo_clients() -> dict[int, ClientData]:
    data = np.load(DEMO_DIR / "demo_data.npz")
    return {int(d): ClientData(int(d), data[f"x_train_{d}"], data[f"y_train_{d}"], data[f"x_test_{d}"], data[f"y_test_{d}"]) for d in data["devices"]}


def run_client(device: int, address: str = ADDRESS, verify_dir: str | None = None) -> None:
    import flwr as fl

    torch.set_num_threads(1)
    client = load_demo_clients()[device]
    cfg = SimConfig(batch_size=128)
    model = Detector()
    key = None
    if verify_dir:  # made in this process; only the address is published, by the device itself
        key = DeviceKey()
        published = Path(verify_dir) / "published"
        published.mkdir(parents=True, exist_ok=True)
        (published / f"{device}.json").write_text(json.dumps({"device": device, "address": key.address}))

    class Client(fl.client.NumPyClient):
        scaled = None
        signed_update = None

        def get_properties(self, config):
            if "announce" in config:   # prove the update this client signed for that round
                from distributed.zkphase import answer, keep_proofs

                announce = json.loads(config["announce"])
                if key is None or self.signed_update is None or self.signed_update[0] != announce["round"]:
                    return {}
                reply = answer(self.signed_update[1], announce, config["payload"], key, config["domain"], device, announce.get("prover", "snarkjs"))
                keep_proofs(published, reply)
                return {"answer": json.dumps(reply)}
            s = client_stats(client.x_train)
            if key is not None:
                data = stats_bytes(s)
                signature = key.sign(config["domain"], KIND_STATS, 0, device, sha256_hex(data))
                return {"stats": data, "signature": signature, "address": key.address, "device": device}
            return {"n": s.n, "s": s.s.astype(np.float64).tobytes(), "q": s.q.astype(np.float64).tobytes(), "device": device}

        def fit(self, parameters, config):
            # The server sends the agreed scale with the first round; raw records never move.
            if self.scaled is None:
                mean, std = np.frombuffer(config["mean"], dtype=np.float64), np.frombuffer(config["std"], dtype=np.float64)
                self.scaled = torch.from_numpy(np.clip((np.asarray(client.x_train) - mean) / std, -10, 10).astype(np.float32))
                self.labels = torch.from_numpy(np.asarray(client.y_train).astype(np.int64))
            w = to_flat(parameters)
            gen = torch.Generator().manual_seed(1000 * int(config["round"]) + device)
            update = local_train(model, w, self.scaled, self.labels, cfg, gen)
            if key is not None:  # the change itself, so the signed bytes are not altered by adding and subtracting the model
                from distributed.zkphase import keep_update

                digest = sha256_hex(update_bytes(update))
                signature = key.sign(config["domain"], KIND_UPDATE, int(config["round"]), device, digest)
                keep_update(published, device, int(config["round"]), digest, signature)
                self.signed_update = (int(config["round"]), update.numpy().copy())
                return to_arrays(update), len(self.labels), {"device": device, "signature": signature}
            return to_arrays(w + update), len(self.labels), {"device": device}

    fl.client.start_client(server_address=address, client=Client().to_client())


def run_server(rounds: int, n_clients: int = 9, address: str = ADDRESS, ledger=None, store=None, proofs: dict | None = None, drop: int = 0) -> dict:
    """With a `store`, clients must sign: the run is recorded so that bcfl_ids.reverify can replay it."""
    import flwr as fl
    from flwr.common import FitIns, GetPropertiesIns, ndarrays_to_parameters, parameters_to_ndarrays

    clients = load_demo_clients()
    cfg = SimConfig(defence="proposed", rounds=rounds)
    defence = DEFENCES[cfg.defence]
    ledger = ledger if ledger is not None else InMemoryLedger()
    verify = store is not None
    outcome: dict = {"rounds": []}
    addresses: dict[int, str] = {}
    records: list[dict] = []
    prover = None
    if proofs:   # {"mode", "enforce", "prover", "chain_rpc"}
        if not verify:
            raise ValueError("zero-knowledge proofs need a store (--verify)")
        from distributed.zkphase import RoundProofs, chain_registry

        registry = chain_registry(proofs["chain_rpc"], proofs["mode"]) if proofs.get("chain_rpc") else None
        prover = RoundProofs(proofs["mode"], proofs.get("enforce", "off"), store, cfg.ratio_max ** 2, cfg.cos_min, registry, proofs.get("prover", "snarkjs"))

    class TrustStrategy(fl.server.strategy.Strategy):
        scale_sent: dict | None = None
        w = initial_weights(cfg.seed)

        def initialize_parameters(self, client_manager):
            return ndarrays_to_parameters(to_arrays(self.w))

        def _agree_scale(self, proxies):
            stats = []
            if verify:
                sent = {}
                for proxy in proxies:
                    props = proxy.get_properties(GetPropertiesIns({"domain": ledger.domain}), timeout=60, group_id="scale").properties
                    sent[int(props["device"])] = props
                for device in sorted(sent):
                    addresses[device] = sent[device]["address"]
                    ledger.register(device, addresses[device])
                    store.put(sent[device]["stats"])
                stats = [stats_from_bytes(sent[d]["stats"]) for d in sorted(sent)]
            else:
                for proxy in proxies:
                    props = proxy.get_properties(GetPropertiesIns({}), timeout=60, group_id="scale").properties
                    stats.append(ClientStats(props["n"], np.frombuffer(props["s"], dtype=np.float64), np.frombuffer(props["q"], dtype=np.float64)))
                    ledger.register(int(props["device"]))
            self.scale = aggregate_robust(stats, cfg.trim)
            if verify:  # the ledger checks each signature before accepting the scale
                store.put(scale_bytes(self.scale))
                ledger.anchor_scale({d: sha256_hex(sent[d]["stats"]) for d in sorted(sent)}, sha256_hex(scale_bytes(self.scale)), {d: bytes(sent[d]["signature"]) for d in sorted(sent)})
            self.scale_sent = {"mean": self.scale.mean.astype(np.float64).tobytes(), "std": self.scale.std.astype(np.float64).tobytes()}

        def configure_fit(self, server_round, parameters, client_manager):
            proxies = client_manager.sample(num_clients=n_clients, min_num_clients=n_clients)
            if self.scale_sent is None:
                self._agree_scale(proxies)
            signing = {"domain": ledger.domain} if verify else {}
            return [(p, FitIns(parameters, {"round": server_round, **self.scale_sent, **signing})) for p in proxies]

        def aggregate_fit(self, server_round, results, failures):
            results = sorted(results, key=lambda r: r[1].metrics["device"])
            results = [r for r in results if int(r[1].metrics["device"]) != drop]   # `drop` is for tests: a server that throws an update away
            if verify:  # an update without its device's signature never reaches the gate
                signed = []
                for r in results:
                    d = int(r[1].metrics["device"])
                    data = update_bytes(to_flat(parameters_to_ndarrays(r[1].parameters)))
                    if signed_by(addresses[d], r[1].metrics.get("signature"), ledger.domain, KIND_UPDATE, server_round, d, sha256_hex(data)):
                        signed.append(r)
                    else:
                        print(f"round {server_round}: device {d} left out: update not signed with its key", flush=True)
                results = signed
                if not results:
                    return ndarrays_to_parameters(to_arrays(self.w)), {}
            devices = [int(r[1].metrics["device"]) for r in results]
            if verify:
                updates = torch.stack([to_flat(parameters_to_ndarrays(r[1].parameters)) for r in results])
            else:
                updates = torch.stack([to_flat(parameters_to_ndarrays(r[1].parameters)) - self.w for r in results])
            verdicts = score_updates(updates, cfg.cos_min, cfg.ratio_max)
            fields = None
            if prover is not None:
                proxies = {int(r[1].metrics["device"]): r[0] for r in results}

                def ask(d, announce, payload):
                    config = {"announce": json.dumps(announce), "payload": payload, "domain": ledger.domain}
                    told = proxies[d].get_properties(GetPropertiesIns(config), timeout=900, group_id="zk").properties
                    return json.loads(told["answer"]) if told.get("answer") else None

                fields = prover.round(server_round, devices, updates.numpy(), (ledger.domain, addresses), ask)
            keep = []
            for i, (device, v) in enumerate(zip(devices, verdicts)):
                admitted, why = zk.admits(prover.enforce, fields[device]) if fields is not None else (True, "")
                on_probation = ledger.on_probation(device)
                record = {"round": server_round, "client": device, "cosine": v.cosine, "norm_ratio": v.norm_ratio, "score": v.score, "gate_passed": v.passed, "on_probation": on_probation}
                if verify:
                    included = v.passed and not on_probation
                    record |= {"fog": None, "included": included, "reason": v.reason if not on_probation or not v.passed else "passed the gate, but on probation",
                               "update_hash": weights_hash(updates[i])}
                    if fields is not None:
                        if included and not admitted:
                            record["included"] = False
                            record["reason"] += f"; left out by the zero-knowledge enforcement: {why}"
                        record["zk"] = fields[device]
                    record_hash = canonical_hash(record)
                    store.put(update_bytes(updates[i]))
                    ledger.submit(server_round, device, v.score, record["update_hash"], record_hash, bytes(results[i][1].metrics["signature"]))
                    records.append({**record, "record_hash": record_hash})
                else:
                    ledger.submit(server_round, device, v.score, weights_hash(updates[i]), canonical_hash(record))
                if v.passed and not on_probation and admitted:
                    keep.append(i)
            sizes = torch.tensor([float(r[1].num_examples) for r in results])
            if keep:
                self.w = self.w + aggregate(updates[keep], sizes[keep], defence.agg, cfg.trim, cfg.krum_f)
            if verify:
                store.put(update_bytes(self.w))
                ledger.anchor_model(server_round, weights_hash(self.w))
                outcome["sizes"] = outcome.get("sizes", {}) | {int(r[1].metrics["device"]): int(r[1].num_examples) for r in results}
            model = Detector()
            load_flat(model, self.w)
            metrics = summarise(evaluate_cube(model, list(clients.values()), self.scale))
            outcome["rounds"].append({"round": server_round, "accepted": len(keep), "macro_f1": metrics["macro_f1"], "failures": len(failures)})
            print(f"round {server_round}: accepted {len(keep)} of {len(results)}, macro F1 {metrics['macro_f1']:.3f}", flush=True)
            return ndarrays_to_parameters(to_arrays(self.w)), {}

        def configure_evaluate(self, server_round, parameters, client_manager):
            return []

        def aggregate_evaluate(self, server_round, results, failures):
            return None, {}

        def evaluate(self, server_round, parameters):
            return None

    fl.server.start_server(server_address=address, config=fl.server.ServerConfig(num_rounds=rounds), strategy=TrustStrategy())
    outcome["reputation"] = {d: ledger.reputation(d) for d in sorted(clients)}
    if verify:
        outcome |= {"config": cfg.to_dict(), "records": records, "domain": ledger.domain}
    if prover is not None:
        outcome["zk"] = prover.summary()
    return outcome


def check_run(outcome: dict, ledger, store, run_dir: Path, zk_chain: str = "") -> dict:
    """Re-check from the ledger and the store, with the addresses the devices published (not the server's)."""
    published = {}
    for f in (Path(run_dir) / "published").glob("*.json"):
        told = json.loads(f.read_text())
        published[told["device"]] = told["address"]
    proved = outcome.get("zk")
    excluded = set()
    if proved and proved["enforce"] != "off":
        excluded = {(r["round"], r["client"]) for r in outcome["records"] if not zk.admits(proved["enforce"], r.get("zk"))[0]}
    result = recheck_run(outcome["config"], ledger.entries, ledger.models, outcome["sizes"], store, ledger.scale, ledger.device_keys, published, also_excluded=excluded)
    result["records_match_ledger"] = audit(outcome["records"], ledger.entries)["valid"]
    if proved:
        from distributed.run import audit_zk
        from distributed.zkphase import chain_account

        layout, key_set, key_problem = zk.audit_layout(zk.LAYOUTS[proved["layout"]], proved["keys"])
        checked = audit_zk(None, outcome, store, chain_account(zk_chain) if zk_chain else None, layout)
        result["zk"] = {**checked, "key_set": key_set}
        problems = ([{"round": 0, "client": 0, "problem": key_problem}] if key_problem else []) + checked["problems"]
        if problems:
            result["problems"] += [{**p, "problem": "zero-knowledge: " + p["problem"]} for p in problems]
            result["valid"] = False
    from live.audit import check_copies

    check_copies(result, run_dir, outcome["domain"], ledger.entries, published, store, outcome["records"], proved)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--port", type=int, default=int(ADDRESS.split(":")[1]))
    parser.add_argument("--verify", action="store_true", help="sign, store and re-check the run")
    parser.add_argument("--ipfs", action="store_true", help="with --verify: store on the private IPFS node (a local folder if it is down)")
    parser.add_argument("--chain", default="", help="with --verify: RPC address of a local chain; without it the ledger is kept in memory")
    parser.add_argument("--zk", choices=sorted(zk.LAYOUTS), default="", help="with --verify: clients prove their updates in zero knowledge")
    parser.add_argument("--zk-enforce", choices=zk.ENFORCE_MODES, default="off")
    parser.add_argument("--zk-prover", choices=zk.PROVERS, default="snarkjs")
    parser.add_argument("--zk-chain", action="store_true", help="with --zk and --chain: a contract verifies the proofs too")
    parser.add_argument("--drop", type=int, default=0, help="for tests: the server throws this device's updates away")
    parser.add_argument("--run-dir", type=Path, default=RUNTIME_DIR / "flower")
    args = parser.parse_args()
    address = f"127.0.0.1:{args.port}"
    ledger = store = proofs = None
    if args.zk and not args.verify:
        raise SystemExit("--zk needs --verify")
    if args.zk_chain and not (args.zk and args.chain):
        raise SystemExit("--zk-chain needs --zk and --chain")
    if args.zk:
        proofs = {"mode": args.zk, "enforce": args.zk_enforce, "prover": args.zk_prover, "chain_rpc": args.chain if args.zk_chain else ""}
    if args.verify:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        from distributed.zkphase import clear_copies

        for old in args.run_dir.glob("published/*.json"):
            old.unlink()
        clear_copies(args.run_dir / "published")
        ledger = ChainLedger(args.chain) if args.chain else InMemoryLedger()
        store = UpdateStore(args.run_dir / "store", IpfsClient(DEFAULT_IPFS_API) if args.ipfs else None)
    ctx = mp.get_context("spawn")
    workers = [ctx.Process(target=run_client, args=(d, address, str(args.run_dir) if args.verify else None), daemon=True) for d in load_demo_clients()]

    def launch() -> None:
        time.sleep(3)
        for w in workers:
            w.start()

    import threading

    threading.Thread(target=launch, daemon=True).start()
    outcome = run_server(args.rounds, address=address, ledger=ledger, store=store, proofs=proofs, drop=args.drop)
    print("final:", {k: v for k, v in outcome.items() if k not in ("records", "config", "sizes")})
    if args.verify:
        result = check_run(outcome, ledger, store, args.run_dir, args.chain if args.zk_chain else "")
        print(f"re-check valid: {result['valid']} | records match the ledger: {result['records_match_ledger']} | rounds: {result['rounds_checked']} | scale: {result['scale']} | "
              f"signatures: {result['signatures']} | files: {result['files_checked']} | on IPFS: {store.ipfs_files} | ledger: {ledger.backend}")
        print(f"devices' own copies: {result['sent']['notes']} updates, {len(result['sent']['dropped'])} not on the ledger")
        if args.zk:
            z = result["zk"]
            print(f"zero knowledge: {z['chunks_verified']} proofs verified, unproven {len(z['unproven'])}, enforcement {args.zk_enforce}")
        for problem in result["problems"][:5]:
            print("  problem:", problem)
    for w in workers:
        w.join(timeout=10)


if __name__ == "__main__":
    main()
