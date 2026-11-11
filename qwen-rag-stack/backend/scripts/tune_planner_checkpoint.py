"""Validation-only LoRA scale/checkpoint selection, followed by a frozen test run.

Never edits source checkpoints, validator, prompts or application model defaults.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys

from app.services.dialogue import extract_dialogue_state, select_next_medical_question
from app.services.dialogue.guardrails import check_scope
from app.services.dialogue.prompts import planner_messages
from app.services.dialogue.question_generator import resolve_question
from evals.benchmark_dialogue import HFGenerator, build_items
from evals.compare_runs import compare, paired_difference
from evals.release_gate import audit_release


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def balanced_subset(items, per_slot):
    buckets = defaultdict(list)
    for item in sorted(items, key=lambda x: hashlib.sha256(x["item_id"].encode()).hexdigest()):
        buckets[item["slot"]].append(item)
    return [item for slot in sorted(buckets) for item in buckets[slot][:per_slot]]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["target_slot"]].append(row["model_accepted"])
    rates = {slot: sum(values) / len(values) for slot, values in groups.items()}
    return {"acceptance": sum(r["model_accepted"] for r in rows) / len(rows),
            "macro_acceptance": sum(rates.values()) / len(rates),
            "by_slot": {slot: {"accepted": sum(values), "n": len(values)} for slot, values in groups.items()},
            "n": len(rows)}


def rank(result):
    return result["metrics"]["macro_acceptance"], result["metrics"]["acceptance"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="E5D_tuned_20261104")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("run-id must be a directory name")
    report = Path("reports") / args.run_id
    export = Path("models") / args.run_id / "final_adapter"
    if report.exists() or export.parent.exists():
        raise FileExistsError("Select a new run-id")
    report.mkdir(parents=True)
    state = {"state": "running", "started_at": datetime.now(timezone.utc).isoformat(),
             "clinical_approval": "NOT_EVALUATED", "run_id": args.run_id}

    def status(**values):
        state.update(values, updated_at=datetime.now(timezone.utc).isoformat())
        temp = report / "status.tmp"
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(report / "status.json")
        print(json.dumps(values, ensure_ascii=False), flush=True)

    try:
        source = Path("models/E5D_full_20261103")
        checkpoints = [source / "checkpoint-292", source / "checkpoint-365"]
        validation = Path("data/processed/vietnamese_dialogue_v1_strict/validation.jsonl")
        status(stage="prepare-validation")
        all_items = build_items(validation, conversations=320, max_turn=3, seed=20261104)
        conversation_ids = sorted({i["conversation_id"] for i in all_items},
                                  key=lambda s: hashlib.sha256(s.encode()).hexdigest())
        first_half = set(conversation_ids[:len(conversation_ids) // 2])
        train_ids = {json.loads(line)["conversation_id"] for line in
                     Path("data/processed/vietnamese_planner_sft_v2/train.jsonl").open(encoding="utf-8")}
        assert not train_ids.intersection(conversation_ids), "Training/validation conversation leakage"
        eligible = []
        for item in all_items:
            history = item["prefix"]
            patient = extract_dialogue_state(history)
            decision = select_next_medical_question(history, patient)
            latest = next(m["content"] for m in reversed(history) if m["role"] == "user")
            if decision.should_ask and not patient.emergency_flags and check_scope(latest).in_scope:
                eligible.append({**item, "slot": decision.slot})
        screen = balanced_subset([i for i in eligible if i["conversation_id"] in first_half], 4)
        confirm = sorted([i for i in eligible if i["conversation_id"] not in first_half],
                         key=lambda i: hashlib.sha256(i["item_id"].encode()).hexdigest())[:96]
        if len(screen) < 20 or len(confirm) < 50:
            raise ValueError("Insufficient independent validation question opportunities")
        assert not {i["conversation_id"] for i in screen} & {i["conversation_id"] for i in confirm}
        plan = {"selection_metric": "macro acceptance across slots, then overall acceptance",
                "validation_file": str(validation), "validation_sha256": digest(validation),
                "script_sha256": digest(__file__),
                "screen_ids": [i["item_id"] for i in screen], "confirm_ids": [i["item_id"] for i in confirm],
                "screen_slot_counts": dict(Counter(i["slot"] for i in screen)),
                "confirm_slot_counts": dict(Counter(i["slot"] for i in confirm)),
                "scales": [0.25, 0.5, 0.75, 1.0],
                "checkpoints": {str(p): digest(p / "adapter_model.safetensors") for p in checkpoints},
                "limitations": "Automatic synthetic proxies; validation has already been used for loss selection. Final test is a previously inspected development benchmark, not a new independent clinical holdout."}
        write_json(report / "plan.json", plan)
        hf = HFGenerator("Qwen/Qwen3-1.7B", str(checkpoints[0]), max_new_tokens=160, local_files_only=True)
        adapter_names = {str(checkpoints[0]): "default", str(checkpoints[1]): "epoch5"}
        hf.model.load_adapter(str(checkpoints[1]), adapter_name="epoch5", is_trainable=False)
        hf.model.eval()

        def evaluate(label, items, checkpoint=None, scale=0):
            status(stage=label, evaluating={"checkpoint": checkpoint, "scale": scale, "n": len(items)})
            if checkpoint:
                name = adapter_names[checkpoint]
                hf.model.set_adapter(name)
                layers = 0
                for module in hf.model.modules():
                    if hasattr(module, "set_scale") and name in getattr(module, "scaling", {}):
                        module.set_scale(name, scale)
                        layers += 1
                if layers != 196:
                    raise ValueError(f"Expected 196 LoRA layers, got {layers}")
            context = nullcontext() if checkpoint else hf.model.disable_adapter()
            output_rows = []
            with context:
                for start in range(0, len(items), 2):
                    batch = items[start:start + 2]
                    states = [extract_dialogue_state(item["prefix"]) for item in batch]
                    decisions = [select_next_medical_question(item["prefix"], patient) for item, patient in zip(batch, states)]
                    prompts = [planner_messages(item["prefix"], patient, decision)
                               for item, patient, decision in zip(batch, states, decisions)]
                    replies = hf.generate(prompts)
                    for item, patient, decision, raw in zip(batch, states, decisions, replies):
                        result = resolve_question(raw, decision, patient)
                        output_rows.append({"item_id": item["item_id"], "conversation_id": item["conversation_id"],
                                            "target_slot": decision.slot, "raw_response": raw,
                                            "model_accepted": result.validation["accepted"],
                                            "rejection_reasons": result.validation["rejection_reasons"]})
            result = {"label": label, "checkpoint": checkpoint, "scale": scale,
                      "metrics": summarize(output_rows), "rows": output_rows}
            write_json(report / f"{label}.json", result)
            status(last_result={k: v for k, v in result.items() if k != "rows"})
            return result

        screening = [evaluate("screen-base", screen)]
        for checkpoint in map(str, checkpoints):
            for scale in plan["scales"]:
                label = f"screen-{Path(checkpoint).name}-scale{scale}"
                screening.append(evaluate(label, screen, checkpoint, scale))
        finalists = sorted(screening[1:], key=rank, reverse=True)[:2]
        base_confirm = evaluate("confirm-base", confirm)
        confirmed = [evaluate(f"confirm-{index}", confirm, r["checkpoint"], r["scale"])
                     for index, r in enumerate(finalists, 1)]
        winner = max(confirmed, key=rank)
        paired = paired_difference({r["item_id"]: r for r in base_confirm["rows"]},
                                   {r["item_id"]: r for r in winner["rows"]}, "model_accepted")
        selection = {"candidate": {k: v for k, v in winner.items() if k != "rows"},
                     "baseline": base_confirm["metrics"], "paired_validation_acceptance": paired,
                     "candidate_better_than_base_on_both_metrics":
                     winner["metrics"]["macro_acceptance"] > base_confirm["metrics"]["macro_acceptance"]
                     and winner["metrics"]["acceptance"] > base_confirm["metrics"]["acceptance"],
                     "selection_frozen_before_test": True, "clinical_approval": "NOT_EVALUATED"}
        write_json(report / "selection.json", selection)
        export.mkdir(parents=True)
        chosen = Path(winner["checkpoint"])
        for path in chosen.iterdir():
            if path.is_file() and (path.suffix in {".json", ".safetensors", ".jinja", ".txt"}) \
                    and path.name not in {"trainer_state.json"}:
                shutil.copy2(path, export / path.name)
        cfg_path = export / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("alpha_pattern") or cfg.get("use_dora"):
            raise ValueError("Export requires uniform standard LoRA alpha")
        old_alpha = cfg["lora_alpha"]
        cfg["lora_alpha"] = old_alpha * winner["scale"]
        if cfg["lora_alpha"] == int(cfg["lora_alpha"]):
            cfg["lora_alpha"] = int(cfg["lora_alpha"])
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        if digest(export / "adapter_model.safetensors") != digest(chosen / "adapter_model.safetensors"):
            raise ValueError("Exported weights changed unexpectedly")
        write_json(export / "selection_metadata.json", {**selection, "original_alpha": old_alpha,
                    "exported_alpha": cfg["lora_alpha"], "source_weights_sha256": digest(chosen / "adapter_model.safetensors")})
        # Reload exported adapter and check generation parity on validation prompts.
        hf.model.load_adapter(str(export), adapter_name="exported", is_trainable=False)
        hf.model.set_adapter("exported")
        hf.model.eval()
        probes = confirm[:4]
        for index in range(0, len(probes), 2):
            batch = probes[index:index + 2]
            prompts = []
            for item in batch:
                patient = extract_dialogue_state(item["prefix"])
                prompts.append(planner_messages(item["prefix"], patient, select_next_medical_question(item["prefix"], patient)))
            generated = hf.generate(prompts)
            expected = [r["raw_response"] for r in winner["rows"][index:index + 2]]
            if generated != expected:
                raise ValueError("Exported adapter generation differs from in-memory selected scaling")
        # Each test run starts in a fresh process, verifying the exported artifact.
        del hf
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        run_dirs = []
        for experiment, adapter in (("E5A", None), ("E5D", str(export))):
            name = f"{args.run_id}_{experiment}"
            command = [sys.executable, "-u", "-m", "evals.benchmark_dialogue", "--backend", "guided",
                       "--experiment", experiment, "--run-name", name, "--conversations", "100", "--max-turn", "3",
                       "--batch-size", "2", "--local-files-only", "--output-dir", str(report / "benchmark")]
            if adapter:
                command += ["--adapter", adapter]
            status(stage=f"test-{experiment}", exported_adapter=str(export.resolve()))
            with (report / f"test-{experiment}.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            write_json(report / f"test-{experiment}.receipt.json", {"command": command, "exit_code": result.returncode})
            if result.returncode:
                raise RuntimeError(f"Test {experiment} failed: see its log")
            run_dirs.append(report / "benchmark" / name)
        comparison, markdown = compare(run_dirs)
        write_json(report / "comparison.json", comparison)
        (report / "comparison.md").write_text(markdown, encoding="utf-8")
        gate = audit_release({"guided_comparison": comparison}, candidate="E5D")
        write_json(report / "release_gate.json", gate)
        for checkpoint, expected_hash in plan["checkpoints"].items():
            if digest(Path(checkpoint) / "adapter_model.safetensors") != expected_hash:
                raise ValueError("Source checkpoint weights changed during tuning")
        status(state="completed", stage="finished", selection=selection, release_gate=gate,
               exported_alpha=cfg["lora_alpha"], ended_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        status(state="failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
