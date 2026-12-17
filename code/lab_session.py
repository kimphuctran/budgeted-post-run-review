"""Local laboratory integration of frozen chart execution and review decisions.

This is a single-writer, file-backed reference component, not a process controller.
It consumes one complete observation at a time, recomputes the frozen detector
from the persisted run prefix, and commits the alarm and decision together.
Full-prefix recomputation prioritises auditability over streaming throughput.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from charts import task_from_id, parameters, chart_names, score_paths, model_fingerprint
from rl import (load_model, choose_chart, outcome_bin, automatic_posterior,
                reviewed_posterior, predict, query_advantage)

ROOT = Path(__file__).resolve().parents[1]
QUERY_TOLERANCE = 1e-12


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schema_declaration(task_id: str) -> dict[str, Any]:
    task = task_from_id(task_id)
    par = parameters(task)
    multivariate = task.schema.endswith("multivariate")
    attribute = task.schema.startswith(("binomial", "poisson", "multinomial"))
    return {"schema": task.schema,
            "data_kind": "attribute" if attribute else "continuous",
            "dimension": 4 if multivariate else 1,
            "subgroup_n": par.get("n"),
            "exposure": 1 if task.schema == "poisson_univariate" else None,
            "variable_order": (["category0", "category1", "category2", "category3"]
                               if task.schema == "multinomial_multivariate"
                               else [f"x{j}" for j in range(4 if multivariate else 1)]),
            "missing_observation_policy": "reject"}


def make_contract(root: Path, task_id: str) -> dict[str, Any]:
    """Bind existing model/reference/Monte Carlo certificate, without refitting."""
    root = Path(root).resolve()
    model_rel = f"results/grid/models/{task_id}_g81.npz"
    bank_rel = f"data/banks/{task_id}.npz"
    certificate_rel = f"data/banks/{task_id}.json"
    paths = [model_rel, bank_rel, certificate_rel, "code/charts.py", "code/rl.py",
             "code/lab_session.py"]
    meta = json.loads((root / certificate_rel).read_text())
    model, plans, cfg = load_model(root / model_rel)
    if "selective" not in plans:
        raise ValueError("Selective policy is missing")
    embedded = json.loads(str(model["meta_json"]))
    if embedded != meta or meta["task_id"] != task_id:
        raise ValueError("Model and chart certificate refer to different configurations")
    if sha(root / bank_rel) != meta["npz_sha256"]:
        raise ValueError("Chart-bank hash differs from the certificate")
    if sha(root / "code/charts.py") != meta["source_sha256"]["charts.py"]:
        raise ValueError("Frozen detector implementation differs from certification")
    feasible = np.asarray(model["feasible"], dtype=bool)
    certified = np.asarray(meta["certified"], dtype=bool)
    if not feasible.any() or not np.array_equal(feasible, certified):
        raise ValueError("Planner eligibility is inconsistent with the certificate")
    if not np.all(np.asarray(meta["lcb"])[feasible] >= meta["gamma"]):
        raise ValueError("An eligible chart fails the requested ARL lower bound")
    if meta["schema"] != task_from_id(task_id).schema:
        raise ValueError("Task schema does not match the frozen certificate")
    with np.load(root / bank_rel, allow_pickle=False) as bank:
        if not np.array_equal(bank["thresholds"], np.asarray(meta["thresholds"])):
            raise ValueError("Threshold artifacts disagree")
        fit = {key[6:]: bank[key] for key in bank.files if key.startswith("model_")}
    if model_fingerprint(fit) != meta["model_sha256"]:
        raise ValueError("Reference fit differs from the certificate")
    return {"version": 1, "task_id": task_id, "schema": schema_declaration(task_id),
            "gamma": int(meta["gamma"]), "H": int(model["H"]),
            "campaign_horizon": cfg.horizon, "budget": cfg.budget,
            "model": model_rel, "bank": bank_rel, "certificate": certificate_rel,
            "query_tolerance": QUERY_TOLERANCE,
            "artifacts": {p: sha(root / p) for p in paths},
            "certificate_scope": "Original conditional Monte Carlo null certificate; no industrial-law validation",
            "runtime_scope": "Local serial observation input with synchronous review barrier"}


class LabSession:
    def __init__(self, path: Path, root: Path, state: dict[str, Any]):
        self.path, self.root = Path(path), Path(root).resolve()
        self.state = copy.deepcopy(state)
        self.expected_revision = state["revision"]
        self.contract = state["contract"]
        if state["contract_sha256"] != digest(self.contract):
            raise ValueError("Contract digest mismatch")
        self._artifact_stat: dict[str, tuple[int, int, int]] = {}
        self._check_artifacts(force=True)
        self.model, self.plans, self.cfg = load_model(self.root / self.contract["model"])
        self.meta = json.loads((self.root / self.contract["certificate"]).read_text())
        if json.loads(str(self.model["meta_json"])) != self.meta:
            raise ValueError("Embedded certificate mismatch")
        with np.load(self.root / self.contract["bank"], allow_pickle=False) as bank:
            self.fit = {key[6:]: bank[key] for key in bank.files if key.startswith("model_")}
            self.thresholds = bank["thresholds"].copy()
        self.task = task_from_id(self.contract["task_id"])
        if self.contract["schema"] != schema_declaration(self.task.task_id):
            raise ValueError("Unsupported schema declaration")
        self._assert_state(self.state)
        self._interrupt_before_replace = False  # fault injection used by the laboratory audit

    @classmethod
    def create(cls, path: Path, root: Path, contract: dict[str, Any],
               declared_schema: dict[str, Any]):
        path, root = Path(path), Path(root).resolve()
        if declared_schema != contract["schema"]:
            raise ValueError("Declared schema/subgroup/exposure/order does not match the contract")
        if make_contract(root, contract["task_id"]) != contract:
            raise ValueError("Contract is not the current frozen configuration")
        model, _, cfg = load_model(root / contract["model"])
        state = {"version": 1, "revision": 0, "contract": copy.deepcopy(contract),
                 "contract_sha256": digest(contract), "phase": "ready", "episode": 1,
                 "belief": cfg.initial_belief, "previous_chart": len(model["feasible"]),
                 "budget": cfg.budget, "pending": None, "history": [], "events": []}
        obj = cls(path, root, state)
        path.parent.mkdir(parents=True, exist_ok=True)
        with obj._lock():
            if path.exists():
                raise FileExistsError(path)
            obj._write(state)
        return obj

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        envelope = json.loads(Path(path).read_text())
        state = envelope["state"]
        if envelope["state_sha256"] != digest(state):
            raise ValueError("Persisted state digest mismatch")
        return state

    @classmethod
    def load(cls, path: Path, root: Path = ROOT):
        return cls(Path(path), Path(root), cls._read(Path(path)))

    def _lock(self):
        class Lock:
            def __init__(self, p): self.p = p
            def __enter__(self):
                self.p.parent.mkdir(parents=True, exist_ok=True)
                self.f = open(self.p, "a+")
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
                return self
            def __exit__(self, *args):
                fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
                self.f.close()
        return Lock(self.path.with_suffix(self.path.suffix + ".lock"))

    def _check_artifacts(self, force=False):
        # Full hashes on load and whenever file metadata changes. This detects
        # accidental changes; it is not an adversarial integrity/authentication claim.
        for rel, expected in self.contract["artifacts"].items():
            p = self.root / rel
            st = p.stat()
            stamp = (st.st_size, st.st_mtime_ns, st.st_ino)
            if force or self._artifact_stat.get(rel) != stamp:
                if sha(p) != expected:
                    raise ValueError(f"Frozen artifact changed: {rel}")
                self._artifact_stat[rel] = stamp

    def _write(self, state):
        payload = canonical({"state": state, "state_sha256": digest(state)}) + b"\n"
        fd, temp = tempfile.mkstemp(prefix=".lab_commit_", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            if self._interrupt_before_replace:
                self._interrupt_before_replace = False
                raise RuntimeError("Injected interruption before atomic replacement")
            os.replace(temp, self.path)
            dfd = os.open(self.path.parent, os.O_RDONLY)
            try: os.fsync(dfd)
            finally: os.close(dfd)
        finally:
            if os.path.exists(temp): os.unlink(temp)

    def _mutate(self, action, transform):
        with self._lock():
            self._check_artifacts()
            disk = self._read(self.path)
            if disk["revision"] != self.expected_revision:
                raise RuntimeError("Stale writer; reload the persisted session")
            if disk != self.state:
                raise RuntimeError("In-memory state differs from the persisted session")
            new = copy.deepcopy(disk)
            result = transform(new)
            new["revision"] += 1
            event = {"revision": new["revision"], "action": action,
                     "episode": new["episode"], "phase": new["phase"],
                     "previous_event_sha256": (new["events"][-1]["sha256"]
                                                if new["events"] else "0" * 64),
                     "result": result}
            event["sha256"] = digest(event)
            new["events"].append(event)
            self._assert_state(new, full=False)
            self._write(new)
            self.state = new
            self.expected_revision = new["revision"]
            return copy.deepcopy(result)

    def _assert_state(self, state, full=True):
        if state["version"] != 1 or state["phase"] not in ("ready", "running", "awaiting_review", "complete"):
            raise ValueError("Invalid session version or phase")
        if len(state["history"]) != state["episode"] - 1:
            raise ValueError("Episode/history mismatch")
        if not 0 <= state["belief"] <= 1 or not np.isfinite(state["belief"]):
            raise ValueError("Invalid belief")
        if not 0 <= state["budget"] <= self.cfg.budget:
            raise ValueError("Invalid review budget")
        used = sum(int(h["review_requested"]) for h in state["history"])
        if state["phase"] == "awaiting_review": used += 1
        if self.cfg.budget - state["budget"] != used:
            raise ValueError("Review budget accounting mismatch")
        if (state["pending"] is None) != (state["phase"] in ("ready", "complete")):
            raise ValueError("Pending run/phase mismatch")
        if state["phase"] == "complete" and state["episode"] != self.cfg.horizon + 1:
            raise ValueError("Premature completion")
        if state["phase"] != "complete" and not 1 <= state["episode"] <= self.cfg.horizon:
            raise ValueError("Invalid episode")
        for record in state["history"] + ([state["pending"]] if state["pending"] else []):
            c = record["chart_id"]
            if not 0 <= c < len(self.model["feasible"]) or not self.model["feasible"][c]:
                raise ValueError("Ineligible monitoring configuration")
            if record["threshold"] != float(self.thresholds[c]):
                raise ValueError("Frozen threshold changed")
            if record["contract_sha256"] != state["contract_sha256"]:
                raise ValueError("Run configuration changed")
        previous_hash = ("0" * 64 if full or len(state["events"]) < 2
                         else state["events"][-2]["sha256"])
        events = state["events"] if full else state["events"][-1:]
        for event in events:
            without_hash = {k: v for k, v in event.items() if k != "sha256"}
            if event["previous_event_sha256"] != previous_hash or event["sha256"] != digest(without_hash):
                raise ValueError("Event-chain mismatch")
            previous_hash = event["sha256"]

    def choose(self):
        def operation(s):
            if s["phase"] != "ready":
                raise ValueError("A new chart requires the preceding run and requested review to finish")
            n = self.cfg.horizon - s["episode"] + 1
            c = int(choose_chart(self.model, self.plans["selective"], n,
                                 s["budget"], s["previous_chart"], s["belief"])[0])
            pending = {"episode_id": f"{self.task.task_id}:{s['episode']:03d}",
                       "episode": s["episode"], "chart_id": c,
                       "chart_name": chart_names(self.task)[c], "threshold": float(self.thresholds[c]),
                       "contract_sha256": s["contract_sha256"],
                       "belief_before": s["belief"], "budget_before": s["budget"],
                       "observations": [], "scores": [], "alarm": None}
            s["pending"], s["phase"] = pending, "running"
            return {k: pending[k] for k in ("episode_id", "chart_id", "chart_name", "threshold", "belief_before")}
        return self._mutate("choose", operation)

    def _check_episode(self, s, episode_id):
        if not s["pending"] or episode_id != s["pending"]["episode_id"]:
            raise ValueError("Wrong, stale or already completed episode identifier")

    def _observation(self, value):
        if ((isinstance(value, (list, tuple)) or
             (isinstance(value, np.ndarray) and value.ndim == 1)) and
            any(isinstance(v, (bool, np.bool_)) or
                (isinstance(v, np.ndarray) and v.shape == () and v.dtype.kind == "b")
                for v in value)):
            raise ValueError("Boolean observation values are not count or continuous measurements")
        a = np.asarray(value)
        d = self.contract["schema"]["dimension"]
        if a.shape != (d,) or a.dtype.kind not in "iuf":
            raise ValueError("Observation must be a numeric vector in the declared variable order and dimension")
        x = a.astype(float)
        if not np.all(np.isfinite(x)):
            raise ValueError("Missing or nonfinite observation")
        par = parameters(self.task)
        if self.contract["schema"]["data_kind"] == "attribute":
            if not np.all(x >= 0) or not np.all(x == np.floor(x)):
                raise ValueError("Attribute observations must be nonnegative integer counts")
            if self.task.schema == "binomial_univariate" and x[0] > par["n"]:
                raise ValueError("Binomial count exceeds the fixed subgroup size")
            if self.task.schema == "multinomial_multivariate" and x.sum() != par["n"]:
                raise ValueError("Multinomial row total differs from the fixed subgroup size")
            if np.any(x > 2**53 - 1):
                raise ValueError("Count exceeds the exact numeric representation")
            return x.astype(np.int64).tolist()
        return x.tolist()

    def observe(self, episode_id: str, sequence: int, value):
        observation = self._observation(value)
        def operation(s):
            if s["phase"] != "running":
                raise ValueError("No active monitoring run accepts this observation")
            self._check_episode(s, episode_id)
            p = s["pending"]
            if isinstance(sequence, bool) or not isinstance(sequence, (int, np.integer)) or sequence != len(p["observations"]) + 1:
                raise ValueError("Observation sequence is duplicated or out of order")
            if sequence > self.contract["H"]:
                raise ValueError("Observation exceeds the declared run horizon")
            p["observations"].append(observation)
            prefix = np.asarray(p["observations"])[None, :, :]
            scores = score_paths(self.task, self.fit, prefix)[p["chart_id"], 0]
            if not np.isfinite(scores).all():
                raise ValueError("Detector produced a nonfinite score")
            if p["scores"] and not np.allclose(scores[:-1], p["scores"], rtol=2e-13, atol=2e-13):
                raise RuntimeError("Frozen detector changed an already committed prefix score")
            p["scores"] = scores.tolist()
            score = float(scores[-1])
            alarmed = score > p["threshold"]
            result = {"episode_id": episode_id, "sequence": int(sequence),
                      "score": score, "alarm": alarmed, "run_complete": False}
            if alarmed:
                p["alarm"] = {"time": int(sequence), "score": score,
                              "threshold": p["threshold"], "chart_id": p["chart_id"],
                              "prefix_sha256": digest(p["observations"])}
                p["alarm_sha256"] = digest(p["alarm"])
            if alarmed or sequence == self.contract["H"]:
                t = int(sequence) if alarmed else self.contract["H"] + 1
                result.update(self._finish_run(s, t))
                result["run_complete"] = True
            return result
        return self._mutate("observe", operation)

    def _finish_run(self, s, t):
        p = s["pending"]
        c, b = p["chart_id"], p["belief_before"]
        o = int(outcome_bin(t, self.contract["H"]))
        auto = float(automatic_posterior(self.model, b, c, o))
        n = self.cfg.horizon - s["episode"] + 1
        advantage = float(query_advantage(self.model, self.plans["selective"], self.cfg,
                                         n, s["budget"], c, o, b)[0])
        request = advantage > self.contract["query_tolerance"]
        p.update(run_length=t, outcome_bin=o, automatic_posterior=auto,
                 review_requested=bool(request),
                 query_advantage=advantage if np.isfinite(advantage) else None)
        if request:
            s["budget"] -= 1
            s["phase"] = "awaiting_review"
        else:
            self._advance(s, auto)
        return {"run_length": t, "review_requested": bool(request),
                "query_advantage": advantage if np.isfinite(advantage) else None,
                "phase": s["phase"], "budget_remaining": s["budget"]}

    def _advance(self, s, posterior):
        p = s["pending"]
        p["posterior"] = float(posterior)
        p["next_belief"] = float(predict(posterior, self.cfg.stay))
        p["budget_after"] = s["budget"]
        s["belief"], s["previous_chart"] = p["next_belief"], p["chart_id"]
        s["history"].append(p)
        s["pending"] = None
        s["episode"] += 1
        s["phase"] = "complete" if s["episode"] > self.cfg.horizon else "ready"

    def respond(self, episode_id: str, answer: str | None):
        def operation(s):
            if s["phase"] != "awaiting_review":
                raise ValueError("No requested review is pending; late or duplicate response")
            self._check_episode(s, episode_id)
            labels = self.meta["scenarios"]
            if answer is None: y = len(labels)
            elif isinstance(answer, str) and answer in labels: y = labels.index(answer)
            else: raise ValueError("Response is not an allowed scenario label or explicit missing answer")
            p = s["pending"]
            post = float(reviewed_posterior(self.model, p["belief_before"], p["chart_id"], p["outcome_bin"], y))
            alarm_hash = p.get("alarm_sha256")
            p["answer"] = answer
            self._advance(s, post)
            if alarm_hash != s["history"][-1].get("alarm_sha256"):
                raise RuntimeError("A response changed the issued alarm")
            return {"phase": s["phase"], "belief": s["belief"], "budget_remaining": s["budget"],
                    "issued_alarm_sha256": alarm_hash}
        return self._mutate("respond", operation)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", required=True)
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    session = LabSession.load(Path(args.state), Path(args.root))
    print(json.dumps({"phase": session.state["phase"], "episode": session.state["episode"],
                      "budget": session.state["budget"], "revision": session.state["revision"]}, indent=2))
