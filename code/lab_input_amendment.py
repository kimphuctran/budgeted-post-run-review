"""Focused qualification of the strict boolean-input guard after the v2 audit.

The complete v2 campaign results retain their original source identifiers.
This amendment checks exact source-level preservation of the numeric transition
code, old/new normalization of all archived raw vectors, and a bounded durable
replay plus malformed-input checks under the amended source.
"""
from __future__ import annotations
import argparse
import ast
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
from charts import SCHEMAS, task_from_id
from lab_session import LabSession, make_contract, schema_declaration, sha, digest

ROOT = Path(__file__).resolve().parents[1]
OLD_SOURCE = ROOT / "research/v5_readiness/session_v2/lab_session.py"
BASE = ROOT / "results/lab_validation"
OUT = ROOT / "results/lab_input_amendment"
PROTOCOL = ROOT / "protocol_lab_input_amendment.json"


def dump(p, x):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(x, indent=2, sort_keys=True, allow_nan=False) + "\n")


def definition():
    base = json.loads((BASE / "execution_manifest.json").read_text())
    assert sha(OLD_SOURCE) == base["source_sha256"]["code/lab_session.py"]
    return {"study": "Strict input-parser amendment", "version": 1,
            "reason": "np.asarray coerces mixed boolean/numeric Python values before its dtype can be checked",
            "base_protocol_sha256": base["protocol_sha256"],
            "base_execution_manifest_sha256": sha(BASE / "execution_manifest.json"),
            "old_session_source": str(OLD_SOURCE.relative_to(ROOT)),
            "old_session_sha256": sha(OLD_SOURCE),
            "new_session_sha256": sha(ROOT / "code/lab_session.py"),
            "source_sha256": {p: sha(ROOT / p) for p in ["code/lab_input_amendment.py", "code/charts.py", "code/rl.py"]},
            "tasks": [s + "_000" for s in SCHEMAS],
            "source_equivalence": "Removing exactly the new first conditional guard from _observation makes the entire parsed module AST identical to v2",
            "numeric_inputs": "All240 archived full paths,300 vectors/path; compare ndarray and Python-list forms under old and new normalizers",
            "invalid_inputs": ["all-bool ndarray", "mixed Python bool", "mixed numpy bool", "mixed scalar boolean ndarray", "object array containing bool"],
            "durable_replay": "First run of the first archived campaign per schema, same raw path, policy and scripted response",
            "acceptance": "Exact normalized numeric values; all malformed inputs rejected before disk mutation; same chart/run length/query/response posterior as v2",
            "scope": "A parser-only amendment with a source equivalence argument and focused checks; full ten campaigns were executed under v2, not relabelled as rerun under the amended source"}


def freeze():
    obj = definition()
    if PROTOCOL.exists() and json.loads(PROTOCOL.read_text()) != obj:
        raise RuntimeError("Existing amendment protocol differs")
    dump(PROTOCOL, obj)
    dump(OUT / "protocol_frozen.json", {"protocol_sha256": sha(PROTOCOL), "definition": obj})
    print(json.dumps({"frozen": str(PROTOCOL), "sha256": sha(PROTOCOL)}), flush=True)


def source_equivalence():
    old, new = ast.parse(OLD_SOURCE.read_text()), ast.parse((ROOT / "code/lab_session.py").read_text())
    old_class = next(n for n in old.body if isinstance(n, ast.ClassDef) and n.name == "LabSession")
    new_class = next(n for n in new.body if isinstance(n, ast.ClassDef) and n.name == "LabSession")
    old_fn = next(n for n in old_class.body if isinstance(n, ast.FunctionDef) and n.name == "_observation")
    new_fn = next(n for n in new_class.body if isinstance(n, ast.FunctionDef) and n.name == "_observation")
    assert isinstance(new_fn.body[0], ast.If)
    assert len(new_fn.body) == len(old_fn.body) + 1
    new_fn.body = new_fn.body[1:]
    assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False)
    return True


def import_old():
    spec = importlib.util.spec_from_file_location("qrei_lab_session_v2", OLD_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LabSession


def normalizer(cls, tid):
    obj = object.__new__(cls)
    obj.task = task_from_id(tid)
    obj.contract = {"schema": schema_declaration(tid)}
    return obj


def execute():
    frozen = json.loads((OUT / "protocol_frozen.json").read_text())
    if frozen["protocol_sha256"] != sha(PROTOCOL) or definition() != frozen["definition"]:
        raise RuntimeError("Input-amendment source/protocol changed after freeze")
    if (OUT / "summary.json").exists(): raise RuntimeError("Completed input amendment already exists")
    source_equivalence()
    old_cls = import_old()
    refs = json.loads((BASE / "reference_traces.json").read_text())
    lookup = {(r["task_id"], r["campaign"], r["episode"]): r for r in refs}
    work = Path(tempfile.mkdtemp(prefix="qrei_lab_input_amendment_"))
    rows, faults, checks = [], [], 0
    start = time.perf_counter()
    for tid in frozen["definition"]["tasks"]:
        old, new = normalizer(old_cls, tid), normalizer(LabSession, tid)
        with np.load(BASE / f"{tid}_raw_paths.npz", allow_pickle=False) as z:
            raw = z["raw"]
        for vector in raw.reshape(-1, raw.shape[-1]):
            for value in (vector, vector.tolist()):
                assert old._observation(value) == new._observation(value)
                checks += 1
        contract = make_contract(ROOT, tid)
        p = work / f"{tid}.json"
        session = LabSession.create(p, ROOT, contract, contract["schema"])
        chosen = session.choose()
        x = raw[0, 0]
        d = x.shape[1]
        variants = {"all-bool ndarray": np.ones(d, dtype=bool)}
        for name, val in [("mixed Python bool", True), ("mixed numpy bool", np.bool_(True)),
                          ("mixed scalar boolean ndarray", np.asarray(True))]:
            vector = x[0].tolist()
            vector[0] = val
            if tid.startswith("multinomial"):
                vector[-1] = 30 - int(vector[0]) - int(vector[1]) - int(vector[2])
            variants[name] = vector
        variants["object array containing bool"] = np.asarray(variants["mixed Python bool"], dtype=object)
        old_accepts = 0
        for name, vector in variants.items():
            try:
                old._observation(vector)
                old_accepted = True
                old_accepts += 1
            except (ValueError, TypeError): old_accepted = False
            before = p.read_bytes()
            try: session.observe(chosen["episode_id"], 1, vector)
            except ValueError as exc:
                assert p.read_bytes() == before
                faults.append({"task_id": tid, "case": name, "old_accepted": old_accepted,
                               "new_rejected": True, "disk_unchanged": True, "reason": str(exc)})
            else: raise AssertionError("Boolean value was accepted")
        ref = lookup[(tid, 0, 1)]
        assert chosen["chart_id"] == ref["chart_id"]
        for j, vector in enumerate(x, 1):
            event = session.observe(chosen["episode_id"], j, vector)
            if event["run_complete"]: break
        assert event["run_length"] == ref["run_length"]
        assert event["review_requested"] == ref["review_requested"]
        if event["review_requested"]:
            session = LabSession.load(p, ROOT)
            session.respond(chosen["episode_id"], ref["answer"])
        record = session.state["history"][0]
        for key in ["belief_before", "posterior", "next_belief"]:
            assert abs(record[key] - ref[key]) <= 2e-12
        assert record["budget_after"] == ref["budget_after"]
        if record["alarm"]:
            assert record["alarm_sha256"] == digest(record["alarm"])
        rows.append({"task_id": tid, "normalization_vectors": int(raw.shape[0]*raw.shape[1]*raw.shape[2]),
                     "normalization_forms": 2, "guard_cases": len(variants), "old_acceptance_cases": old_accepts,
                     "run_length": record["run_length"], "review_requested": record["review_requested"],
                     "valid_run_matches_v2": True, "state_sha256": sha(p)})
    assert checks == 144000
    assert any(f["old_accepted"] for f in faults)
    summary = {"status": "passed", "protocol_sha256": sha(PROTOCOL),
               "old_session_sha256": sha(OLD_SOURCE), "new_session_sha256": sha(ROOT / "code/lab_session.py"),
               "module_ast_equal_after_removing_only_guard": True,
               "unique_numeric_vectors": checks // 2, "normalization_comparisons": checks,
               "malformed_boolean_cases_rejected": len(faults),
               "formerly_accepted_cases_now_rejected": sum(f["old_accepted"] for f in faults),
               "durable_valid_runs": len(rows), "valid_runs_match_v2": all(r["valid_run_matches_v2"] for r in rows),
               "elapsed_seconds": time.perf_counter() - start,
               "scope": frozen["definition"]["scope"]}
    dump(OUT / "normalization_and_run_results.json", rows)
    dump(OUT / "malformed_input_results.json", faults)
    dump(OUT / "summary.json", summary)
    for p in work.glob("*.json"):
        dest = OUT / "sessions" / p.name; dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(p, dest)
    files = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob("*"))
             if p.is_file() and p.name != "execution_manifest.json"}
    dump(OUT / "execution_manifest.json", {"files": files, "protocol_sha256": sha(PROTOCOL),
                                           "old_session_sha256": sha(OLD_SOURCE),
                                           "new_session_sha256": sha(ROOT / "code/lab_session.py")})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if not args.freeze and not args.execute: ap.error("Choose --freeze or --execute")
    if args.freeze: freeze()
    if args.execute: execute()
