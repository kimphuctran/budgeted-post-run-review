"""Reproduce the archived full laboratory audit in an isolated exact-source copy.

The current public interface includes a later strict-input guard. The ten full
campaigns were run with the archived v2 source; this helper preserves that
provenance instead of rewriting its protocol. It never changes current code.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/v5_readiness/session_v2"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(destination: Path):
    destination = Path(destination).resolve()
    if destination.exists(): raise FileExistsError("Choose a new destination; existing copies are not overwritten")
    frozen = json.loads((ROOT / "results/lab_validation/protocol_frozen.json").read_text())
    sources = {}
    for contract in frozen["contracts"].values():
        sources.update(contract["artifacts"])
    sources["code/lab_validation.py"] = frozen["source_sha256"]["code/lab_validation.py"]
    overrides = {"code/lab_session.py": ARCHIVE / "lab_session.py",
                 "code/lab_validation.py": ARCHIVE / "lab_validation.py"}
    for rel, expected in sources.items():
        origin = overrides.get(rel, ROOT / rel)
        if sha(origin) != expected: raise ValueError(f"Frozen source/data mismatch: {rel}")
    if sha(ARCHIVE / "protocol_lab_validation.json") != frozen["protocol_sha256"]:
        raise ValueError("Archived protocol hash mismatch")
    destination.mkdir(parents=True)
    for rel in sources:
        origin = overrides.get(rel, ROOT / rel)
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
    shutil.copyfile(ARCHIVE / "protocol_lab_validation.json", destination / "protocol_lab_validation.json")
    historical = ROOT / "research/v5_readiness/failure_v1"
    if historical.exists():
        shutil.copytree(historical, destination / "research/v5_readiness/failure_v1")
    (destination / "reproduction_manifest.json").write_text(json.dumps(
        {"scope": "Archived v2 laboratory audit only; current strict-input amendment is separate",
         "protocol_sha256": frozen["protocol_sha256"], "files": sources}, indent=2) + "\n")
    return destination


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--destination", help="New directory; default is a new directory below /tmp")
    ap.add_argument("--prepare-only", action="store_true", help="Materialize and verify the exact copy without rerunning campaigns")
    ap.add_argument("--strict-input-amendment", action="store_true",
                    help="Run only the current strict-input amendment in an isolated copy of the retained v2 evidence")
    args = ap.parse_args()
    if args.destination:
        destination = Path(args.destination)
    else:
        parent = Path(tempfile.mkdtemp(prefix="qrei_lab_reproduction_"))
        destination = parent / "project"
    destination = prepare(destination)
    if args.strict_input_amendment:
        for rel in ["code/lab_session.py", "code/lab_input_amendment.py", "protocol_lab_input_amendment.json"]:
            shutil.copyfile(ROOT / rel, destination / rel)
        shutil.copytree(ARCHIVE, destination / "research/v5_readiness/session_v2")
        shutil.copytree(ROOT / "results/lab_validation", destination / "results/lab_validation")
        manifest_path = destination / "reproduction_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["scope"] = "Current strict-input amendment with retained v2 full-campaign evidence"
        manifest["files"]["code/lab_session.py"] = sha(ROOT / "code/lab_session.py")
        manifest["files"]["code/lab_input_amendment.py"] = sha(ROOT / "code/lab_input_amendment.py")
        manifest["strict_input_protocol_sha256"] = sha(ROOT / "protocol_lab_input_amendment.json")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"isolated_exact_source_copy": str(destination),
                      "mode": "strict_input_amendment" if args.strict_input_amendment else "full_v2"}, indent=2), flush=True)
    if not args.prepare_only:
        script = "lab_input_amendment.py" if args.strict_input_amendment else "lab_validation.py"
        command = [sys.executable, str(destination / "code" / script)]
        subprocess.run(command + ["--freeze"], check=True, cwd=destination)
        subprocess.run(command + ["--execute"], check=True, cwd=destination)
        folder = "lab_input_amendment" if args.strict_input_amendment else "lab_validation"
        print(json.dumps({"completed_results": str(destination / "results" / folder)}), flush=True)


if __name__ == "__main__": main()
