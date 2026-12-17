"""Generate independent calibration, null-certification and alternative banks.

Run from any directory: python qrei_rl/code/generate_banks.py --workers 3
The study protocol is written before outcomes are generated. Existing completed
task banks are rejected unless --resume is supplied. No threshold is changed in
response to certification or alternative performance.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from charts import (BASE_SEED, all_tasks, chart_names, scenario_names, parameters,
                    make_model, model_fingerprint, generate_paths, score_paths,
                    run_lengths, fit_threshold, rng_for, task_from_id)

ROOT = Path(__file__).resolve().parents[1]
N_CAL = 768
N_CERT = 4096
N_SELECT = 384
N_TEST = 768
DELTA = .05
TOTAL_CONFIGS = sum(len(chart_names(t)) for t in all_tasks())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n')
    os.replace(tmp, path)


def protocol():
    return {"seed": BASE_SEED, "task_count": len(all_tasks()), "total_candidate_configurations": TOTAL_CONFIGS,
            "n_calibration": N_CAL, "n_certification": N_CERT,
            "n_selection_per_scenario": N_SELECT, "n_assessment_per_scenario": N_TEST,
            "gamma_values": [100, 300], "null_horizon_multiplier": 4,
            "alternative_horizon_multiplier": 3, "calibration_restricted_mean_multiplier": 1.45,
            "simultaneous_delta": DELTA, "null_certification": "Hoeffding lower bound on min(T,H0), range [1,H0]",
            "alarm_rule": "score > threshold", "censor_encoding": "H+1",
            "independence": "Distinct SeedSequence phases for reference fit, calibration, certificate, selection, assessment and worked path",
            "phases": {"reference": 1, "calibration": 2, "certification": 3, "selection": 4, "assessment": 5, "worked": 6},
            "tasks": [{**asdict(t), "charts": chart_names(t), "scenarios": scenario_names(t), "parameters": parameters(t)} for t in all_tasks()]}


def generate_task(task_id: str):
    start = time.perf_counter()
    task = task_from_id(task_id)
    out = ROOT/'data'/'banks'
    h0, h = 4*task.gamma, 3*task.gamma
    names, scenarios = chart_names(task), scenario_names(task)
    model = make_model(task)
    xcal = generate_paths(task, N_CAL, h0, rng_for(task, 2))
    scal = score_paths(task, model, xcal)
    limits = np.array([fit_threshold(s, h0, 1.45*task.gamma) for s in scal])
    cal_t = run_lengths(scal, limits)
    cal_mean = np.minimum(cal_t, h0).mean(axis=1)
    del xcal, scal
    cert_t = []
    rng = rng_for(task, 3)
    for offset in range(0, N_CERT, 256):
        x = generate_paths(task, min(256, N_CERT-offset), h0, rng)
        cert_t.append(run_lengths(score_paths(task, model, x), limits))
    cert_t = np.concatenate(cert_t, axis=1)
    means = np.minimum(cert_t, h0).mean(axis=1)
    radius = (h0-1)*math.sqrt(math.log(TOTAL_CONFIGS/DELTA)/(2*N_CERT))
    lcb = np.maximum(1., means-radius)
    certified = lcb >= task.gamma
    if not np.any(certified):
        raise RuntimeError(f"No candidate passed certification for {task.task_id}; no retuning permitted")
    # Alternative records are generated only after the complete threshold/certificate stage.
    select_t = np.empty((4, len(names), N_SELECT), dtype=np.int16)
    test_t = np.empty((4, len(names), N_TEST), dtype=np.int16)
    for scenario in range(4):
        for phase, nrep, destination in [(4, N_SELECT, select_t), (5, N_TEST, test_t)]:
            rng = rng_for(task, phase, scenario)
            pieces = []
            for offset in range(0, nrep, 256):
                x = generate_paths(task, min(256, nrep-offset), h, rng, scenario)
                pieces.append(run_lengths(score_paths(task, model, x), limits))
            destination[scenario] = np.concatenate(pieces, axis=1)
    worked_x, worked_score = [], []
    for scenario in range(4):
        x = generate_paths(task, 1, h, rng_for(task, 6, scenario), scenario)
        worked_x.append(x[0]); worked_score.append(score_paths(task, model, x)[:, 0, :])
    payload = {"select_T": select_t, "test_T": test_t, "null_T": cert_t,
               "calibration_T": cal_t, "thresholds": limits,
               "worked_X": np.stack(worked_x), "worked_scores": np.stack(worked_score)}
    payload.update({f"model_{key}": value for key, value in model.items()})
    bank_path = out/f"{task.task_id}.npz"
    temp_path = out/f"{task.task_id}.tmp.npz"
    np.savez_compressed(temp_path, **payload)
    os.replace(temp_path, bank_path)
    for arr in (select_t, test_t):
        assert np.all((arr >= 1) & (arr <= h+1))
    if task.schema == "multinomial_multivariate":
        assert np.all(payload["worked_X"].sum(axis=2) == parameters(task)["n"])
        assert np.all(payload["worked_X"] >= 0)
    # Verify archive data against the in-memory source arrays once, including all keys.
    with np.load(bank_path, allow_pickle=False) as check:
        for key, value in payload.items():
            assert np.array_equal(check[key], value), key
    meta = {**asdict(task), "H": h, "H0": h0, "chart_names": names, "scenarios": scenarios,
            "parameters": parameters(task), "thresholds": limits.tolist(), "certified": certified.tolist(),
            "lcb": lcb.tolist(), "null_restricted_means": means.tolist(),
            "calibration_restricted_means": cal_mean.tolist(), "hoeffding_radius": radius,
            "null_right_censored_fraction": (cert_t > h0).mean(axis=1).tolist(),
            "certificate_delta_per_configuration": DELTA/TOTAL_CONFIGS,
            "selection_n": N_SELECT, "test_n": N_TEST,
            "model_sha256": model_fingerprint(model), "npz_sha256": sha(bank_path),
            "elapsed_seconds": time.perf_counter()-start,
            "source_sha256": {"charts.py": sha(ROOT/'code'/'charts.py'), "generate_banks.py": sha(Path(__file__))},
            "status": "complete"}
    dump_json(out/f"{task.task_id}.json", meta)
    return meta


def self_test():
    from charts import _cusum
    z = np.array([[1., -2., 4., -1., -.5], [-1., 3., -4., 2., 3.]])
    manual = np.zeros_like(z)
    for i in range(z.shape[1]):
        manual[:, i] = np.maximum(0, z[:, i]+(manual[:, i-1] if i else 0))
    assert np.allclose(_cusum(z), manual)
    records = []
    for task in all_tasks()[::8]:
        model = make_model(task)
        x = generate_paths(task, 8, 30, rng_for(task, 99))
        s = score_paths(task, model, x)
        assert s.shape == (len(chart_names(task)), 8, 30)
        assert np.all(np.isfinite(s)) and np.min(s) >= -1e-10
        a = run_lengths(s, np.ones(len(s)))
        b = run_lengths(s, np.full(len(s), 3.))
        assert np.all(a <= b)
        assert np.all(run_lengths(s, np.full(len(s), 1e20)) == 31)
        records.append({"schema": task.schema, "score_shape": list(s.shape), "monotone_thresholds": True})
    return {"status": "passed", "cusum_recursion": True, "schema_checks": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--task-ids', default='')
    args = parser.parse_args()
    (ROOT/'data'/'banks').mkdir(parents=True, exist_ok=True)
    (ROOT/'results').mkdir(exist_ok=True)
    checks = self_test()
    dump_json(ROOT/'results'/'banks_self_test.json', checks)
    if args.self_test:
        print(json.dumps(checks)); return
    prot = protocol()
    prot_path = ROOT/'results'/'banks_protocol.json'
    if prot_path.exists():
        if json.loads(prot_path.read_text()) != prot:
            raise RuntimeError('Existing protocol differs from current configuration')
    else:
        dump_json(prot_path, prot)
    tasks = all_tasks()
    if args.task_ids:
        allowed = set(args.task_ids.split(',')); tasks = [t for t in tasks if t.task_id in allowed]
    pending = []
    for task in tasks:
        jp = ROOT/'data'/'banks'/f'{task.task_id}.json'
        if jp.exists():
            if not args.resume: raise RuntimeError(f'Existing task: {task.task_id}; use --resume')
            meta = json.loads(jp.read_text())
            assert sha(jp.with_suffix('.npz')) == meta['npz_sha256']
        else: pending.append(task)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate_task, t.task_id): t.task_id for t in pending}
        for future in as_completed(futures):
            meta = future.result()
            print(json.dumps({"task": meta['task_id'], "certified": sum(meta['certified']),
                              "candidates": len(meta['certified']), "seconds": round(meta['elapsed_seconds'], 2)}), flush=True)
    metas = [json.loads((ROOT/'data'/'banks'/f'{t.task_id}.json').read_text()) for t in tasks]
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": sha(prot_path),
                "task_count": len(metas), "elapsed_seconds_this_execution": time.perf_counter()-start,
                "candidate_count": sum(len(m['chart_names']) for m in metas),
                "certified_count": sum(sum(m['certified']) for m in metas),
                "tasks": [{"task_id": m['task_id'], "npz_sha256": m['npz_sha256']} for m in metas],
                "complete": len(metas) == 40}
    dump_json(ROOT/'results'/'banks_manifest.json', manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
