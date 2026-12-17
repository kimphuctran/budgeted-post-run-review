"""Verify recorded laboratory results without replaying stored sessions."""
from pathlib import Path
import hashlib
import json
import numpy as np

from charts import score_paths, task_from_id

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/lab_validation"


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(x): return hashlib.sha256(canonical(x)).hexdigest()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


HISTORICAL = {"code/lab_session.py": ROOT / "research/v5_readiness/session_v2/lab_session.py"}


def verify_source(rel, expected):
    current = ROOT / rel
    if sha(current) == expected:
        return "current"
    if rel in HISTORICAL and sha(HISTORICAL[rel]) == expected:
        return str(HISTORICAL[rel].relative_to(ROOT))
    raise AssertionError(f"No matching frozen source artifact: {rel}")


def main():
    manifest = json.loads((OUT / "execution_manifest.json").read_text())
    for rel, expected in manifest["files"].items():
        assert sha(OUT / rel) == expected, rel
    assert sha(ROOT / "protocol_lab_validation.json") == manifest["protocol_sha256"]
    resolved_sources = {rel: verify_source(rel, expected) for rel, expected in manifest["source_sha256"].items()}
    frozen = json.loads((OUT / "protocol_frozen.json").read_text())
    traces = json.loads((OUT / "reference_traces.json").read_text())
    lookup = {(r["task_id"], r["campaign"], r["episode"]): r for r in traces}
    rows = json.loads((OUT / "campaign_results.json").read_text())
    summary = json.loads((OUT / "summary.json").read_text())
    total_runs = total_observations = total_alarms = total_reviews = 0
    max_score_difference = max_belief_difference = 0.0
    for row in rows:
        tid, campaign = row["task_id"], row["campaign"]
        p = OUT / "sessions" / f"{tid}_c{campaign}_continuous.json"
        envelope = json.loads(p.read_text())
        state = envelope["state"]
        assert digest(state) == envelope["state_sha256"]
        assert sha(p) == row["state_sha256"]
        assert state["phase"] == "complete" and len(state["history"]) == 24
        contract = state["contract"]
        assert digest(contract) == state["contract_sha256"]
        assert contract == frozen["contracts"][tid]
        for rel, expected in contract["artifacts"].items():
            verify_source(rel, expected)
        with np.load(ROOT / contract["bank"], allow_pickle=False) as bank:
            fit = {k[6:]: bank[k] for k in bank.files if k.startswith("model_")}
            thresholds = bank["thresholds"]
        with np.load(OUT / f"{tid}_raw_paths.npz", allow_pickle=False) as z:
            raw = z["raw"][campaign]
        scores = score_paths(task_from_id(tid), fit, raw)
        previous = "0" * 64
        for revision, event in enumerate(state["events"], 1):
            assert event["revision"] == revision and event["previous_event_sha256"] == previous
            assert digest({k: v for k, v in event.items() if k != "sha256"}) == event["sha256"]
            previous = event["sha256"]
        assert state["revision"] == len(state["events"])
        for i, record in enumerate(state["history"]):
            c = record["chart_id"]
            sc = scores[c, i]
            exceed = sc > thresholds[c]
            t = int(exceed.argmax()) + 1 if exceed.any() else contract["H"] + 1
            assert record["run_length"] == t
            length = min(t, contract["H"])
            assert np.array_equal(np.asarray(record["observations"]), raw[i, :length])
            error = float(np.max(np.abs(sc[:length] - record["scores"])))
            assert error <= 1e-10
            max_score_difference = max(max_score_difference, error)
            ref = lookup[(tid, campaign, i + 1)]
            for key in ["chart_id", "run_length", "review_requested", "budget_after"]:
                assert record[key] == ref[key]
            for key in ["belief_before", "posterior", "next_belief"]:
                err = abs(record[key] - ref[key]); assert err <= 2e-12
                max_belief_difference = max(max_belief_difference, err)
            if record["alarm"] is not None:
                assert t <= contract["H"]
                assert digest(record["alarm"]) == record["alarm_sha256"]
                assert record["alarm"]["prefix_sha256"] == digest(record["observations"])
                assert record["alarm"]["time"] == t
                assert record["alarm"]["score"] > record["alarm"]["threshold"]
                total_alarms += 1
            else:
                assert t == contract["H"] + 1
            total_runs += 1
            total_observations += length
            total_reviews += record["review_requested"]
        assert sum(r["review_requested"] for r in state["history"]) <= contract["budget"]
        assert not state["history"][-1]["review_requested"]
    assert total_runs == summary["unique_monitoring_runs"]
    assert total_observations == summary["unique_consumed_observations"]
    assert total_reviews == summary["scripted_review_requests_unique"]
    assert total_alarms == summary["issued_alarms_unique"]
    faults = json.loads((OUT / "fault_results.json").read_text())
    assert len(faults) == summary["fault_rejections"]
    assert all(r["rejected"] and r["disk_unchanged"] for r in faults)
    report = {"status": "passed", "files_hash_checked": len(manifest["files"]),
              "runs_independently_checked": total_runs,
              "consumed_observations_checked": total_observations,
              "issued_alarms_checked": total_alarms, "review_requests_checked": total_reviews,
              "fault_records_checked": len(faults),
              "max_batched_score_difference": max_score_difference,
              "max_belief_difference": max_belief_difference,
              "source_resolution": resolved_sources,
              "protocol_sha256": manifest["protocol_sha256"]}
    amendment_dir = ROOT / "results/lab_input_amendment"
    if (amendment_dir / "execution_manifest.json").exists():
        amendment = json.loads((amendment_dir / "execution_manifest.json").read_text())
        for rel, expected in amendment["files"].items():
            assert sha(amendment_dir / rel) == expected, rel
        assert sha(ROOT / "protocol_lab_input_amendment.json") == amendment["protocol_sha256"]
        assert sha(ROOT / "code/lab_session.py") == amendment["new_session_sha256"]
        assert sha(HISTORICAL["code/lab_session.py"]) == amendment["old_session_sha256"]
        from lab_input_amendment import source_equivalence
        assert source_equivalence()
        outcome = json.loads((amendment_dir / "summary.json").read_text())
        assert outcome["status"] == "passed" and outcome["normalization_comparisons"] == 144000
        faults2 = json.loads((amendment_dir / "malformed_input_results.json").read_text())
        assert len(faults2) == 25 and all(r["new_rejected"] and r["disk_unchanged"] for r in faults2)
        assert sum(r["old_accepted"] for r in faults2) == outcome["formerly_accepted_cases_now_rejected"]
        report["strict_input_amendment"] = {"status": "passed", "files_hash_checked": len(amendment["files"]),
            "source_ast_equivalence_verified": True,
            "numeric_vectors": outcome["unique_numeric_vectors"], "normalization_comparisons": 144000,
            "malformed_boolean_cases": 25, "durable_valid_runs": outcome["durable_valid_runs"],
            "scope": outcome["scope"]}
    target = ROOT / "audit/v5_lab_verification.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
