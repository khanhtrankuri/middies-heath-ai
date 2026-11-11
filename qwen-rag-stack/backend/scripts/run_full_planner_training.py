"""Run full E5D training, paired evaluation and a research gate without promotion.

Run from backend. All artifacts use a new run directory; no pilot is overwritten.
Progress: reports/<run-id>/status.json and train.log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("run-id must be a directory name")
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    report = Path("reports") / args.run_id
    output = Path("models") / args.run_id
    if report.exists() or output.exists():
        raise FileExistsError("Use a new run-id; historical outputs are immutable")
    report.mkdir(parents=True)
    status = {"run_id": args.run_id, "pid": os.getpid(), "started_at": now(),
              "report_dir": str(report.resolve()), "model_dir": str(output.resolve()),
              "state": "preflight", "clinical_approval": "NOT_EVALUATED"}

    def update(**values):
        status.update(values, updated_at=now())
        temp = report / "status.tmp"
        temp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(report / "status.json")

    def step(name, module, argv, allowed=(0,)):
        command = [sys.executable, "-u", "-m", module, *map(str, argv)]
        update(state="running", stage=name, log=str((report / f"{name}.log").resolve()))
        started = now()
        with (report / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
        log_path = report / f"{name}.log"
        receipt = {"command": command, "cwd": str(root), "started_at": started,
                   "ended_at": now(), "exit_code": result.returncode,
                   "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest()}
        (report / f"{name}.receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        if result.returncode not in allowed:
            raise RuntimeError(f"{name} exited with {result.returncode}; see {log_path}")

    update()
    try:
        import shutil
        import torch
        from training.config import load_config, validate_training_config
        from training.data.planner_validation import verify_prepared

        config_path = Path("training/configs/medical_planner_sft_v2_full.yaml")
        config = load_config(config_path)
        validate_training_config(config)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if shutil.disk_usage(root).free < 10 * 2**30:
            raise RuntimeError("At least 10 GiB free disk required")
        manifest = verify_prepared(Path(config["data"]["processed_dir"]) / "vietnamese_planner_sft_v2")
        source_files = [config_path, Path("training/trainer.py"), Path("training/train_stage1.py"),
                        Path(__file__).relative_to(root)]
        (report / "preflight.json").write_text(json.dumps({
            "gpu": torch.cuda.get_device_name(0),
            "dataset_manifest": manifest,
            "config": config,
            "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        }, indent=2), encoding="utf-8")
        step("train", "training.train_stage1", ["--config", config_path, "--output-dir", output])
        common = ["--backend", "guided", "--conversations", "100", "--max-turn", "3",
                  "--batch-size", "2", "--local-files-only", "--output-dir", report / "benchmark"]
        base = f"{args.run_id}_E5A"
        candidate = f"{args.run_id}_E5D"
        step("benchmark-base", "evals.benchmark_dialogue", [*common, "--experiment", "E5A", "--run-name", base])
        step("benchmark-adapter", "evals.benchmark_dialogue", [*common, "--experiment", "E5D", "--run-name", candidate,
                                                               "--adapter", output / "final_adapter"])
        step("comparison", "evals.compare_runs", [report / "benchmark" / base, report / "benchmark" / candidate,
                                                  "--output", report / "comparison.md"])
        step("release-gate", "evals.release_gate", ["--evidence", report / "comparison.json", "--candidate", "E5D",
                                                     "--output", report / "release_gate.json"], allowed=(0, 2))
        gate = json.loads((report / "release_gate.json").read_text(encoding="utf-8"))
        run = json.loads((output / "run_metadata/run.json").read_text(encoding="utf-8"))
        weights = output / "final_adapter/adapter_model.safetensors"
        update(state="completed", stage="finished", ended_at=now(),
               best_checkpoint=run["metrics"]["best_checkpoint"],
               best_validation_loss=run["metrics"]["best_validation_loss"],
               train_runtime_seconds=run["metrics"]["train_runtime"],
               adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
               release_gate=gate)
    except BaseException as error:
        update(state="failed", error=f"{type(error).__name__}: {error}", ended_at=now())
        raise


if __name__ == "__main__":
    main()
