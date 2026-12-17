"""Prespecified deterministic laboratory integration audit; no efficacy trial.

Freeze with --freeze, then execute with --execute. The audit regenerates known
assessment paths, compares batch and sequential decisions, injects interface
faults, and records every failure. It never refits a detector or an RL policy.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from charts import SCHEMAS, generate_paths, rng_for, score_paths, run_lengths, task_from_id
from rl import load_model, choose_chart, outcome_bin, automatic_posterior, reviewed_posterior, predict, query_advantage
from lab_session import LabSession, make_contract, schema_declaration, sha, digest, canonical, QUERY_TOLERANCE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/lab_validation"
PROTOCOL = ROOT / "protocol_lab_validation.json"


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def definition():
    return {"study": "Frozen-detector laboratory integration audit", "version": 2,
            "tasks": [s + "_000" for s in SCHEMAS], "gamma": 100,
            "campaigns_per_schema": 2, "runs_per_campaign": 24,
            "scenario_schedules": [[3] * 12 + [0] * 12, [0] * 12 + [3] * 12],
            "assessment_path_indices": "campaign_index*24 + run_index; first regenerated assessment block",
            "assessment_regeneration": "Original SeedSequence phase5, first256 paths for each of4 scenarios",
            "responses": "Known generating scenario label when requested; every third request explicitly missing",
            "response_status": "Scripted annotations, not human participants or human accuracy estimates",
            "variants": ["stateless batch reference", "uninterrupted durable session", "restart every17 observations and all run/review boundaries"],
            "restart_interval": 17, "query_tolerance": QUERY_TOLERANCE,
            "detector": "Original frozen chart score and strict threshold, recomputed from persisted full prefix",
            "certificate": "Original conditional Monte Carlo certificate; no new ARL or policy certificate",
            "faults": ["schema declaration mismatch", "wrong dimension", "nonfinite value", "boolean value",
                       "negative/fractional attribute", "invalid binomial subgroup count", "invalid multinomial total",
                       "wrong episode", "out-of-order observation", "duplicate observation", "choose within run",
                       "respond before request", "pending-review choice barrier", "invalid review label",
                       "wrong review episode", "duplicate/late response", "stale writer", "concurrent stale writers",
                       "state corruption", "frozen artifact modification", "interruption before atomic replacement"],
            "acceptance": {"bank_run_lengths": "Exact equality for all16 charts*4scenarios*256paths",
                           "policy_traces": "Exact chart/query/run-length equality and posterior absolute error<=2e-12",
                           "prefix_scores": "Maximum absolute error<=1e-10 vs original batched scores",
                           "restart": "Final persisted state/events byte-for-byte equivalent to uninterrupted execution",
                           "rejected_events": "Disk bytes unchanged", "reviews": "At most4 and none after final run",
                           "alarms": "Original alarm digest unchanged by responses and restarts"},
            "limits": "Local Linux file-backed component audit; no network, sensor integration, asynchronous review, real-time throughput, user or factory validation",
            "storage_policy": "Live mutable state is isolated in a fresh temporary directory; completed evidence is published only after validation",
            "amendment": "Storage-only amendment after observing stale final persisted snapshot; original failure/source/protocol retained in research/v5_readiness/failure_v1",
            "sources": {p: sha(ROOT / p) for p in ["code/lab_session.py", "code/lab_validation.py", "code/charts.py", "code/rl.py"]}}


def freeze():
    obj = definition()
    if PROTOCOL.exists() and json.loads(PROTOCOL.read_text()) != obj:
        raise RuntimeError("Existing laboratory protocol differs; retain its history before changing the design")
    dump(PROTOCOL, obj)
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = {"protocol_sha256": sha(PROTOCOL), "source_sha256": obj["sources"],
              "contracts": {tid: make_contract(ROOT, tid) for tid in obj["tasks"]},
              "execution_started": False}
    marker = OUT / "protocol_frozen.json"
    if marker.exists() and json.loads(marker.read_text()) != frozen:
        raise RuntimeError("Laboratory freeze already differs")
    dump(marker, frozen)
    print(json.dumps({"frozen": str(marker), "protocol_sha256": frozen["protocol_sha256"]}), flush=True)


def raw_paths(task_id):
    task = task_from_id(task_id)
    with np.load(ROOT / f"data/banks/{task_id}.npz", allow_pickle=False) as bank:
        fit = {k[6:]: bank[k] for k in bank.files if k.startswith("model_")}
        thresholds, stored = bank["thresholds"], bank["test_T"]
    pieces, scorepieces = [], []
    for s in range(4):
        x = generate_paths(task, 256, 300, rng_for(task, 5, s), s)
        scores = score_paths(task, fit, x)
        t = run_lengths(scores, thresholds)
        if not np.array_equal(t, stored[s, :, :256]):
            raise AssertionError(f"Regenerated original assessment bank differs: {task_id}, scenario{s}")
        pieces.append(x)
        scorepieces.append(scores)
    return np.stack(pieces), np.stack(scorepieces), stored


def reference(model, plans, cfg, raw, scores, scenarios, campaign_index):
    b, previous, budget, reviews = cfg.initial_belief, len(model["feasible"]), cfg.budget, 0
    meta = json.loads(str(model["meta_json"]))
    thresholds = np.asarray(meta["thresholds"])
    records = []
    for k, scenario in enumerate(scenarios):
        n = cfg.horizon - k
        c = int(choose_chart(model, plans["selective"], n, budget, previous, b)[0])
        row = campaign_index * 24 + k
        sc = scores[scenario, c, row]
        mask = sc > thresholds[c]
        t = int(mask.argmax() + 1) if mask.any() else int(model["H"]) + 1
        o = int(outcome_bin(t, int(model["H"])))
        adv = float(query_advantage(model, plans["selective"], cfg, n, budget, c, o, b)[0])
        ask = adv > QUERY_TOLERANCE
        auto = float(automatic_posterior(model, b, c, o))
        label = None
        if ask:
            reviews += 1
            budget -= 1
            label = None if reviews % 3 == 0 else meta["scenarios"][scenario]
            y = len(meta["scenarios"]) if label is None else meta["scenarios"].index(label)
            posterior = float(reviewed_posterior(model, b, c, o, y))
        else:
            posterior = auto
        records.append({"episode": k + 1, "chart_id": c, "run_length": t,
                        "review_requested": bool(ask), "answer": label,
                        "belief_before": b, "posterior": posterior,
                        "next_belief": float(predict(posterior, cfg.stay)),
                        "budget_after": budget, "scenario": int(scenario), "path_index": row})
        b, previous = records[-1]["next_belief"], c
    return records


def rejection(log, name, session, fn):
    before = session.path.read_bytes()
    try:
        fn()
    except (ValueError, RuntimeError, TypeError, FileNotFoundError) as exc:
        after = session.path.read_bytes()
        if after != before:
            raise AssertionError(f"Rejected operation changed disk state: {name}")
        log.append({"case": name, "task_id": session.task.task_id,
                    "rejected": True, "disk_unchanged": True, "exception": type(exc).__name__, "reason": str(exc)})
    else:
        raise AssertionError(f"Invalid operation accepted: {name}")


def run_session(path, contract, raw, scores, reference_records, restart, fault_log):
    session = LabSession.create(path, ROOT, contract, contract["schema"])
    maximum_score_error = maximum_belief_error = 0.0
    reloads, observations = 0, 0
    first_review_checked = False
    if restart:
        bad_schema = copy.deepcopy(contract["schema"])
        bad_schema["dimension"] += 1
        try:
            LabSession.create(path.with_name("schema_rejected.json"), ROOT, contract, bad_schema)
        except ValueError as exc:
            fault_log.append({"case": "schema declaration mismatch", "task_id": contract["task_id"],
                              "rejected": True, "disk_unchanged": not path.with_name("schema_rejected.json").exists(), "reason": str(exc)})
        else: raise AssertionError("Mismatched declaration accepted")
    for k, ref in enumerate(reference_records):
        if restart:
            session = LabSession.load(path, ROOT); reloads += 1
        chosen = session.choose()
        if chosen["chart_id"] != ref["chart_id"]: raise AssertionError("Choice mismatch")
        episode_id = chosen["episode_id"]
        scenario, row = ref["scenario"], ref["path_index"]
        x = raw[scenario, row]
        if restart and k == 0:
            d = contract["schema"]["dimension"]
            rejection(fault_log, "choose within run", session, lambda: session.choose())
            rejection(fault_log, "respond before request", session, lambda: session.respond(episode_id, None))
            rejection(fault_log, "wrong episode", session, lambda: session.observe("wrong", 1, x[0]))
            rejection(fault_log, "out-of-order observation", session, lambda: session.observe(episode_id, 2, x[0]))
            rejection(fault_log, "wrong dimension", session, lambda: session.observe(episode_id, 1, np.zeros(d + 1)))
            rejection(fault_log, "nonfinite value", session, lambda: session.observe(episode_id, 1, np.full(d, np.nan)))
            rejection(fault_log, "boolean value", session, lambda: session.observe(episode_id, 1, np.zeros(d, dtype=bool)))
            if contract["schema"]["data_kind"] == "attribute":
                invalid = np.asarray(x[0], dtype=float).copy(); invalid[0] = -1
                rejection(fault_log, "negative attribute", session, lambda: session.observe(episode_id, 1, invalid))
                fractional = np.asarray(x[0], dtype=float).copy(); fractional[0] += .5
                rejection(fault_log, "fractional attribute", session, lambda: session.observe(episode_id, 1, fractional))
            if contract["schema"]["schema"] == "binomial_univariate":
                rejection(fault_log, "invalid binomial subgroup count", session,
                          lambda: session.observe(episode_id, 1, [contract["schema"]["subgroup_n"] + 1]))
            if contract["schema"]["schema"] == "multinomial_multivariate":
                invalid_total = np.asarray(x[0]).copy(); invalid_total[0] += 1
                rejection(fault_log, "invalid multinomial total", session,
                          lambda: session.observe(episode_id, 1, invalid_total))
            before = path.read_bytes()
            session._interrupt_before_replace = True
            rejection(fault_log, "interruption before atomic replacement", session,
                      lambda: session.observe(episode_id, 1, x[0]))
            if path.read_bytes() != before: raise AssertionError("Interrupted write changed state")
            session = LabSession.load(path, ROOT); reloads += 1
        for j, observation in enumerate(x, 1):
            result = session.observe(episode_id, j, observation)
            observations += 1
            expected_score = float(scores[scenario, ref["chart_id"], row, j - 1])
            maximum_score_error = max(maximum_score_error, abs(result["score"] - expected_score))
            if restart and k == 0 and j == 1:
                rejection(fault_log, "duplicate observation", session,
                          lambda: session.observe(episode_id, j, observation))
            if restart and j % 17 == 0:
                session = LabSession.load(path, ROOT); reloads += 1
            if result["run_complete"]: break
        if result["run_length"] != ref["run_length"] or result["review_requested"] != ref["review_requested"]:
            raise AssertionError("Run stopping/review decision mismatch")
        if result["review_requested"]:
            alarm_before = copy.deepcopy(session.state["pending"]["alarm"])
            if restart:
                session = LabSession.load(path, ROOT); reloads += 1
                if not first_review_checked:
                    rejection(fault_log, "pending-review choice barrier", session, lambda: session.choose())
                    rejection(fault_log, "invalid review label", session, lambda: session.respond(episode_id, "not_an_allowed_label"))
                    rejection(fault_log, "wrong review episode", session, lambda: session.respond("old", None))
                    first_review_checked = True
            session.respond(episode_id, ref["answer"])
            if session.state["history"][-1]["alarm"] != alarm_before:
                raise AssertionError("Review changed an issued alarm")
            if restart:
                rejection(fault_log, "duplicate/late response", session, lambda: session.respond(episode_id, ref["answer"]))
        record = session.state["history"][-1]
        for key in ("belief_before", "posterior", "next_belief"):
            maximum_belief_error = max(maximum_belief_error, abs(record[key] - ref[key]))
        if record["budget_after"] != ref["budget_after"]: raise AssertionError("Budget mismatch")
        if record["alarm"] is not None and record["alarm_sha256"] != digest(record["alarm"]):
            raise AssertionError("Alarm digest mismatch")
    if session.state["phase"] != "complete": raise AssertionError("Campaign not complete")
    if sum(r["review_requested"] for r in session.state["history"]) > contract["budget"]:
        raise AssertionError("Exceeded review budget")
    if session.state["history"][-1]["review_requested"]:
        raise AssertionError("Final run requested a review")
    if maximum_score_error > 1e-10 or maximum_belief_error > 2e-12:
        raise AssertionError("Numerical fidelity tolerance exceeded")
    return session, {"observations": observations, "reloads": reloads,
                     "max_score_error": maximum_score_error, "max_belief_error": maximum_belief_error,
                     "reviews": sum(r["review_requested"] for r in session.state["history"]),
                     "missing_reviews": sum(r["review_requested"] and r.get("answer") is None for r in session.state["history"]),
                     "alarms": sum(r["alarm"] is not None for r in session.state["history"]),
                     "charts_selected": sorted({r["chart_id"] for r in session.state["history"]})}


def race_worker(path, root, barrier, queue):
    try:
        obj = LabSession.load(Path(path), Path(root))
        barrier.wait(timeout=20)
        obj.choose()
        queue.put("committed")
    except RuntimeError as exc:
        queue.put("stale" if "Stale writer" in str(exc) else str(exc))
    except Exception as exc:
        queue.put(type(exc).__name__ + ":" + str(exc))


def infrastructure_faults(contract, fault_log):
    fixture = OUT / "fault_fixture"
    fixture.mkdir(exist_ok=True)
    path = fixture / "stale.json"
    obj = LabSession.create(path, ROOT, contract, contract["schema"])
    stale = LabSession.load(path, ROOT)
    obj.choose()
    rejection(fault_log, "stale writer", stale, lambda: stale.choose())
    # A second process loading the same revision cannot overwrite a committed choice.
    race = fixture / "race.json"
    LabSession.create(race, ROOT, contract, contract["schema"])
    context = mp.get_context("fork")
    barrier, queue = context.Barrier(2), context.Queue()
    workers = [context.Process(target=race_worker, args=(str(race), str(ROOT), barrier, queue)) for _ in range(2)]
    for p in workers: p.start()
    for p in workers:
        p.join(30)
        if p.is_alive(): p.terminate(); p.join(); raise AssertionError("Concurrent writer test timed out")
        if p.exitcode != 0: raise AssertionError("Concurrent writer process failed")
    statuses = sorted(queue.get(timeout=2) for _ in workers)
    if statuses != ["committed", "stale"]: raise AssertionError(statuses)
    fault_log.append({"case": "concurrent stale writers", "task_id": contract["task_id"],
                      "rejected": True, "disk_unchanged": True, "statuses": statuses,
                      "interpretation": "One revision committed, one stale revision rejected; no overwrite"})
    # Corrupt a copy, leaving the authoritative state and original artifacts untouched.
    corrupt = fixture / "corrupt.json"
    state = json.loads(path.read_text()); state["state"]["budget"] = 999
    dump(corrupt, state)
    try: LabSession.load(corrupt, ROOT)
    except ValueError as exc:
        fault_log.append({"case": "state corruption", "task_id": contract["task_id"], "rejected": True,
                          "disk_unchanged": True, "reason": str(exc)})
    else: raise AssertionError("Corrupt state accepted")
    # Replicate the bound artifacts into an isolated project and mutate each kind.
    clone = fixture / "isolated_project"
    for rel in contract["artifacts"]:
        dest = clone / rel; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)
    cloned_state = fixture / "artifact_session.json"
    LabSession.create(cloned_state, clone, contract, contract["schema"])
    for rel in [contract["model"], contract["bank"], contract["certificate"], "code/charts.py", "code/rl.py"]:
        target = clone / rel
        original = target.read_bytes()
        target.write_bytes(original + b"\n")
        try: LabSession.load(cloned_state, clone)
        except ValueError as exc:
            fault_log.append({"case": "frozen artifact modification", "task_id": contract["task_id"],
                              "artifact": rel, "rejected": True, "disk_unchanged": True, "reason": str(exc)})
        else: raise AssertionError("Changed artifact accepted")
        finally: target.write_bytes(original)
    # Copies used solely for fault injection are not scientific output artifacts.
    shutil.rmtree(fixture)


def execute():
    global OUT
    frozen_path = OUT / "protocol_frozen.json"
    if not frozen_path.exists(): raise RuntimeError("Freeze protocol before executing")
    frozen = json.loads(frozen_path.read_text())
    if frozen["protocol_sha256"] != sha(PROTOCOL) or json.loads(PROTOCOL.read_text()) != definition():
        raise RuntimeError("Protocol or code changed after freeze")
    if (OUT / "summary.json").exists(): raise RuntimeError("Audit already complete; do not overwrite")
    prot = json.loads(PROTOCOL.read_text())
    publication_directory = OUT
    # Mutable transactional states must be isolated from concurrent artifact
    # publication or copying. The same LabSession code and endpoints are used.
    OUT = Path(tempfile.mkdtemp(prefix="qrei_lab_validation_"))
    shutil.copyfile(frozen_path, OUT / "protocol_frozen.json")
    start = time.perf_counter()
    fault_log, rows, manifests, traces = [], [], [], []
    comparisons = 0
    for tid in prot["tasks"]:
        contract = frozen["contracts"][tid]
        if make_contract(ROOT, tid) != contract: raise AssertionError("Frozen contract changed")
        raw, scores, stored = raw_paths(tid)
        comparisons += 4 * scores.shape[1] * 256
        model, plans, cfg = load_model(ROOT / contract["model"])
        selected_raw = []
        for campaign_index, schedule in enumerate(prot["scenario_schedules"]):
            refs = reference(model, plans, cfg, raw, scores, schedule, campaign_index)
            traces.extend({"task_id": tid, "campaign": campaign_index, **r} for r in refs)
            selected_raw.append(np.stack([raw[r["scenario"], r["path_index"]] for r in refs]))
            paths = [OUT / "sessions" / f"{tid}_c{campaign_index}_{name}.json" for name in ("continuous", "restarted")]
            a, qa = run_session(paths[0], contract, raw, scores, refs, False, fault_log)
            b, qb = run_session(paths[1], contract, raw, scores, refs, True, fault_log)
            if a.state != b.state or paths[0].read_bytes() != paths[1].read_bytes():
                raise AssertionError("Restart changed persisted decisions, observations, alarms or events")
            rows.append({"task_id": tid, "campaign": campaign_index, "runs": 24,
                         "observations_one_execution": qa["observations"], "restart_loads": qb["reloads"],
                         "max_score_error": max(qa["max_score_error"], qb["max_score_error"]),
                         "max_belief_error": max(qa["max_belief_error"], qb["max_belief_error"]),
                         "reviews": qa["reviews"], "missing_reviews": qa["missing_reviews"],
                         "alarms": qa["alarms"], "charts_selected": qa["charts_selected"],
                         "byte_identical_restart": True, "state_sha256": sha(paths[0])})
            # The two final files are identical; retain only one plus its paired hash.
            paths[1].unlink()
            paths[1].with_suffix(".json.lock").unlink(missing_ok=True)
            paths[0].with_suffix(".json.lock").unlink(missing_ok=True)
            print(json.dumps({"task": tid, "campaign": campaign_index,
                              "observations": qa["observations"], "reviews": qa["reviews"],
                              "reloads": qb["reloads"], "matched": True}), flush=True)
        target = OUT / f"{tid}_raw_paths.npz"
        np.savez_compressed(target, raw=np.stack(selected_raw), scenarios=np.asarray(prot["scenario_schedules"]))
        manifests.append({"task_id": tid, "raw_file": target.name, "sha256": sha(target),
                          "shape": list(np.stack(selected_raw).shape), "contract_sha256": digest(contract)})
    infrastructure_faults(frozen["contracts"][prot["tasks"][0]], fault_log)
    if not all(f["rejected"] and f["disk_unchanged"] for f in fault_log):
        raise AssertionError("A fault guard failed")
    summary = {"status": "passed", "study_type": "Deterministic laboratory software integration audit",
               "protocol_sha256": sha(PROTOCOL), "schemas": 5, "campaigns": len(rows),
               "unique_monitoring_runs": sum(r["runs"] for r in rows),
               "session_run_executions": 2 * sum(r["runs"] for r in rows),
               "raw_bank_path_regenerations": 5 * 4 * 256,
               "bank_chart_run_length_comparisons": comparisons,
               "unique_consumed_observations": sum(r["observations_one_execution"] for r in rows),
               "session_observation_commits": 2 * sum(r["observations_one_execution"] for r in rows),
               "restart_loads": sum(r["restart_loads"] for r in rows),
               "scripted_review_requests_unique": sum(r["reviews"] for r in rows),
               "scripted_missing_reviews_unique": sum(r["missing_reviews"] for r in rows),
               "issued_alarms_unique": sum(r["alarms"] for r in rows),
               "max_score_error": max(r["max_score_error"] for r in rows),
               "max_belief_error": max(r["max_belief_error"] for r in rows),
               "byte_identical_campaigns": sum(r["byte_identical_restart"] for r in rows),
               "fault_rejections": len(fault_log), "fault_types": sorted({f["case"] for f in fault_log}),
               "elapsed_seconds": time.perf_counter() - start,
               "scope": "Original reference fits, thresholds and MC certificates; local file-backed Linux integration; scripted labels; no deployment effectiveness or human validation"}
    dump(OUT / "campaign_results.json", rows)
    dump(OUT / "reference_traces.json", traces)
    dump(OUT / "fault_results.json", fault_log)
    dump(OUT / "raw_manifest.json", manifests)
    dump(OUT / "summary.json", summary)
    files = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob("*"))
             if p.is_file() and p.name != "execution_manifest.json"}
    dump(OUT / "execution_manifest.json", {"files": files, "protocol_sha256": sha(PROTOCOL),
                                           "source_sha256": prot["sources"], "status": "complete"})
    shutil.copytree(OUT, publication_directory, dirs_exist_ok=True)
    print(json.dumps({"completed_working_directory": str(OUT), "published_to": str(publication_directory)}), flush=True)
    # Retain the independent working results until the saved output is verified.
    for rel, expected in files.items():
        if sha(publication_directory / rel) != expected:
            raise AssertionError("Published artifact differs from completed working evidence")
    OUT = publication_directory
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if not args.freeze and not args.execute: ap.error("Choose --freeze or --execute")
    if args.freeze: freeze()
    if args.execute: execute()
