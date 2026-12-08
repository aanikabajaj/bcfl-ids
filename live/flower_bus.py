"""Federated rounds over Flower (gRPC) between the coordinator and the edge agents.

Each agent runs a Flower client in its own thread and connects to a Flower server on localhost. The server's strategy
does not choose its own schedule: `FlowerBus.run_round(n)` asks for one round, the strategy asks every connected agent for an
update (the Flower `fit` message), hands the updates to the Coordinator (gate, reputation, trimmed mean), sends the candidate
back for error statistics (the `evaluate` message), and the Coordinator publishes the new model. `LiveFederation` falls back to
direct in-process calls whenever this bus cannot complete a round, so losing the network never stops learning.

The agents never depend on the bus to detect attacks: scoring is local, the bus only moves model updates.
"""
from __future__ import annotations

import json
import queue
import threading
import time

import numpy as np
import torch

from .edge import ClientUpdate


class FlowerBus:
    def __init__(self, coord, agents: dict, port: int = 8089, round_timeout: float = 60.0) -> None:
        self.coord, self.agents, self.port, self.round_timeout = coord, agents, port, round_timeout
        self.request = threading.Event()
        self.results: queue.Queue = queue.Queue()
        self.round_no = 0
        self.proof_timeout = 900.0   # how long one device may take to prove; only used with coord.proofs
        self.closing = False
        self.started = False
        self._server_error: str | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self, connect_timeout: float = 30.0) -> None:
        import flwr as fl

        bus = self

        class Strategy(fl.server.strategy.Strategy):
            def __init__(self) -> None:
                self.candidate = None
                self.proxies: dict = {}
                self.participants: list[int] = []
                self.n = 0

            def initialize_parameters(self, client_manager):
                from flwr.common import ndarrays_to_parameters
                bus.client_manager = client_manager
                return ndarrays_to_parameters([bus.coord.w.numpy()])

            def configure_fit(self, server_round, parameters, client_manager):
                from flwr.common import FitIns, ndarrays_to_parameters
                while not bus.request.wait(0.5):          # idle until the coordinator asks for a round
                    if bus.closing:
                        time.sleep(3600)
                bus.request.clear()
                self.n, self.candidate = bus.round_no, None
                proxies = list(client_manager.all().values())
                if not proxies:
                    bus.results.put({"round": self.n, "error": "no agent is connected to the bus", "version": None, "records": [], "skipped": True})
                    return []
                p = ndarrays_to_parameters([bus.coord.w.numpy()])
                config = {"round": self.n}
                if bus.coord.audit is not None:  # what a device signs for: this run, and the number the ledger will record
                    config |= {"domain": bus.coord.audit.domain, "sign_round": bus.coord.round_no + 1}
                return [(c, FitIns(p, config)) for c in proxies]

            def aggregate_fit(self, server_round, results, failures):
                from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
                updates, self.proxies = [], {}
                for proxy, res in results:
                    if res.metrics.get("skipped"):
                        continue
                    d = int(res.metrics["device"])
                    new = torch.from_numpy(np.asarray(parameters_to_ndarrays(res.parameters)[0], dtype=np.float32).copy())
                    # A signing device sends the change itself: adding and subtracting the model would alter the signed bytes.
                    signature = res.metrics.get("signature")
                    delta = new if signature else new - bus.coord.w
                    updates.append(ClientUpdate(d, delta, int(res.num_examples), bytes(signature) if signature else None))
                    self.proxies[d] = proxy
                self.participants = [u.device for u in updates]
                if not updates:
                    bus.results.put({"round": self.n, "skipped": "no agent could contribute", "version": None, "records": [], "failed_agents": len(failures)})
                    return None, {}
                ask = None
                if bus.coord.proofs is not None:   # the proof is asked for over the same connection, as a property of the device
                    proxies = self.proxies

                    def ask(d, announce, payload):
                        from flwr.common import GetPropertiesIns

                        config = {"announce": json.dumps(announce), "payload": payload, "domain": bus.coord.audit.domain}
                        told = proxies[d].get_properties(GetPropertiesIns(config), timeout=bus.proof_timeout, group_id="zk").properties
                        return json.loads(told["answer"]) if told.get("answer") else None
                self.candidate = bus.coord.begin_round(updates, ask)
                if self.candidate is None:
                    rec = bus.coord.finish_round([])
                    rec["participants"] = self.participants
                    bus.results.put(rec)
                    return None, {}
                return ndarrays_to_parameters([self.candidate.numpy()]), {}

            def configure_evaluate(self, server_round, parameters, client_manager):
                from flwr.common import EvaluateIns, ndarrays_to_parameters
                if self.candidate is None:
                    return []
                p = ndarrays_to_parameters([self.candidate.numpy()])
                return [(proxy, EvaluateIns(p, {"round": self.n})) for proxy in self.proxies.values()]

            def aggregate_evaluate(self, server_round, results, failures):
                answered = [(int(res.metrics["device"]), json.loads(res.metrics["stats"]), res.metrics.get("signature")) for _, res in results if res.metrics.get("stats")]
                rec = bus.coord.finish_round(bus.coord.check_reports(answered))
                rec["participants"] = self.participants
                rec["failed_agents"] = len(failures)
                bus.results.put(rec)
                return None, {}

            def evaluate(self, server_round, parameters):
                return None

        def serve() -> None:
            # Flower's start_server installs signal handlers, which Python only allows on the main thread. Skip that
            # during start-up; the handlers are only there for Ctrl-C, which the host process already handles.
            import signal

            real = signal.signal
            signal.signal = lambda *a, **k: None
            threading.Timer(5.0, lambda: setattr(signal, "signal", real)).start()
            try:
                fl.server.start_server(server_address=f"127.0.0.1:{self.port}", config=fl.server.ServerConfig(num_rounds=10**9, round_timeout=self.round_timeout), strategy=Strategy())
            except Exception as exc:                          # the bus is optional: LiveFederation falls back to direct calls
                self._server_error = f"{type(exc).__name__}: {exc}"

        threading.Thread(target=serve, name="flower-server", daemon=True).start()
        time.sleep(1.5)
        for d in list(self.agents):
            threading.Thread(target=self._client_main, args=(d,), name=f"flower-client-{d}", daemon=True).start()
        deadline = time.time() + connect_timeout
        while time.time() < deadline and not self._server_error:
            time.sleep(0.3)
            if self._connected() >= len(self.agents):
                break
        if self._server_error:
            raise ConnectionError(self._server_error)
        self.started = True

    def _connected(self) -> int:
        cm = getattr(self, "client_manager", None)
        return len(cm.all()) if cm is not None else 0

    def _client_main(self, device: int) -> None:
        import flwr as fl

        bus = self

        class AgentClient(fl.client.NumPyClient):
            def get_properties(self, config):
                if "announce" not in config:
                    return {}
                reply = bus.agents[device].prove_update(json.loads(config["announce"]), config["payload"], str(config["domain"]))
                return {"answer": json.dumps(reply)} if reply else {}

            def fit(self, parameters, config):
                agent = bus.agents[device]                  # looked up each round: the agent may have been restarted
                if not agent.ready():
                    return parameters, 0, {"skipped": True, "device": device}
                w = torch.from_numpy(np.asarray(parameters[0], dtype=np.float32))
                u = agent.make_update(w, bus.coord.cfg, int(config["round"]))
                if "domain" in config:
                    agent.sign_update(u, str(config["domain"]), int(config["sign_round"]))
                    if u.signature:
                        return [u.delta.numpy()], u.n, {"device": device, "signature": u.signature}
                return [(w + u.delta).numpy()], u.n, {"device": device}

            def evaluate(self, parameters, config):
                agent = bus.agents[device]
                s = agent.error_stats(torch.from_numpy(np.asarray(parameters[0], dtype=np.float32)))
                metrics = {"stats": json.dumps(s), "device": device}
                if bus.coord.audit is not None:
                    signature = agent.sign_report(s, bus.coord.audit.domain, bus.coord.round_no)
                    if signature:
                        metrics["signature"] = signature
                return 0.0, int(s["n"]), metrics

        try:
            fl.client.start_client(server_address=f"127.0.0.1:{self.port}", client=AgentClient().to_client())
        except Exception:
            pass                                             # the server went away; the agent keeps detecting on its own

    # ------------------------------------------------------------------ rounds
    def run_round(self, n: int) -> dict:
        if not self.started:
            raise ConnectionError("the Flower bus is not running")
        while not self.results.empty():                      # a late answer from an abandoned round
            self.results.get_nowait()
        self.round_no = n
        self.request.set()
        try:
            extra = self.proof_timeout * len(self.agents) if self.coord.proofs is not None else 0
            rec = self.results.get(timeout=self.round_timeout + 15 + extra)
        except queue.Empty:
            raise TimeoutError(f"no answer from the Flower bus within {self.round_timeout + 15:g} s") from None
        if rec.get("error"):
            raise ConnectionError(rec["error"])
        return rec

    def close(self) -> None:
        self.closing = True
        self.started = False
