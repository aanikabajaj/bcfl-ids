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

        def get_properties(self, config):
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
                signature = key.sign(config["domain"], KIND_UPDATE, int(config["round"]), device, sha256_hex(update_bytes(update)))
                return to_arrays(update), len(self.labels), {"device": device, "signature": signature}
            return to_arrays(w + update), len(self.labels), {"device": device}

    fl.client.start_client(server_address=address, client=Client().to_client())


def run_server(rounds: int, n_clients: int = 9, address: str = ADDRESS, ledger=None, store=None) -> dict:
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
            keep = []
            for i, (device, v) in enumerate(zip(devices, verdicts)):
                on_probation = ledger.on_probation(device)
                record = {"round": server_round, "client": device, "cosine": v.cosine, "norm_ratio": v.norm_ratio, "score": v.score, "gate_passed": v.passed, "on_probation": on_probation}
                if verify:
                    included = v.passed and not on_probation
                    record |= {"fog": None, "included": included, "reason": v.reason if not on_probation or not v.passed else "passed the gate, but on probation",
                               "update_hash": weights_hash(updates[i])}
                    record_hash = canonical_hash(record)
                    store.put(update_bytes(updates[i]))
                    ledger.submit(server_round, device, v.score, record["update_hash"], record_hash, bytes(results[i][1].metrics["signature"]))
                    records.append({**record, "record_hash": record_hash})
                else:
                    ledger.submit(server_round, device, v.score, weights_hash(updates[i]), canonical_hash(record))
                if v.passed and not on_probation:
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
        outcome |= {"config": cfg.to_dict(), "records": records}
    return outcome


def check_run(outcome: dict, ledger, store, run_dir: Path) -> dict:
    """Re-check from the ledger and the store, with the addresses the devices published (not the server's)."""
    published = {}
    for f in (Path(run_dir) / "published").glob("*.json"):
        told = json.loads(f.read_text())
        published[told["device"]] = told["address"]
    result = recheck_run(outcome["config"], ledger.entries, ledger.models, outcome["sizes"], store, ledger.scale, ledger.device_keys, published)
    result["records_match_ledger"] = audit(outcome["records"], ledger.entries)["valid"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--port", type=int, default=int(ADDRESS.split(":")[1]))
    parser.add_argument("--verify", action="store_true", help="sign, store and re-check the run")
    parser.add_argument("--ipfs", action="store_true", help="with --verify: store on the private IPFS node (a local folder if it is down)")
    parser.add_argument("--chain", default="", help="with --verify: RPC address of a local chain; without it the ledger is kept in memory")
    parser.add_argument("--run-dir", type=Path, default=RUNTIME_DIR / "flower")
    args = parser.parse_args()
    address = f"127.0.0.1:{args.port}"
    ledger = store = None
    if args.verify:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        for old in args.run_dir.glob("published/*.json"):
            old.unlink()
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
    outcome = run_server(args.rounds, address=address, ledger=ledger, store=store)
    print("final:", {k: v for k, v in outcome.items() if k not in ("records", "config", "sizes")})
    if args.verify:
        result = check_run(outcome, ledger, store, args.run_dir)
        print(f"re-check valid: {result['valid']} | records match the ledger: {result['records_match_ledger']} | rounds: {result['rounds_checked']} | scale: {result['scale']} | "
              f"signatures: {result['signatures']} | files: {result['files_checked']} | on IPFS: {store.ipfs_files} | ledger: {ledger.backend}")
        for problem in result["problems"][:5]:
            print("  problem:", problem)
    for w in workers:
        w.join(timeout=10)


if __name__ == "__main__":
    main()
