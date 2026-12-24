"""Prepare a minimal Docker context from the performance-tested CI artifact."""

import json
import shutil
import sys
from pathlib import Path

import yaml


def package(root, dest, sha, run):
    manifest = json.loads((root / "training-manifest.json").read_text())
    name = "TelcoChurnXGBoost"
    version = manifest["registered_model_version"]
    expected = {
        "git_commit": sha,
        "run_id": run,
        "registered_model_name": name,
        "concrete_model_uri": f"models:/{name}/{version}",
        "champion_alias": "champion",
        "model_acceptance_status": "ACCEPTED",
        "promotion_status": "PROMOTED",
    }
    if (
        not run
        or not version.isdigit()
        or any(manifest.get(k) != v for k, v in expected.items())
    ):
        raise SystemExit("Invalid CI champion manifest")
    matches = []
    for path in (root / "mlartifacts").glob("*/models/*/artifacts/MLmodel"):
        data = yaml.safe_load(path.read_text())
        if data.get("run_id") == run and data.get("model_id") == path.parents[1].name:
            matches.append(path.parent)
    if len(matches) != 1:
        raise SystemExit("Expected exactly one model for the validated run")
    dest.mkdir()
    for filename in ("Dockerfile", "requirements.txt", "requirements-ui.txt"):
        shutil.copyfile(filename, dest / filename)
    shutil.copytree("src", dest / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(matches[0], dest / "model")


if __name__ == "__main__":
    package(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
