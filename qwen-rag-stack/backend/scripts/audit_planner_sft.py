"""Reproducible automatic dataset/tokenizer audit; no expert labels or grading LLM."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from app.services.dialogue import extract_dialogue_state, select_next_medical_question
from app.services.dialogue.prompts import planner_messages
from training.data.prepare_planner_sft import digest, read_rows
from training.data.processing import tokenize_with_assistant_only_loss, UntrainableConversationError
from training.modeling import load_tokenizer


def audit(directory, tokenizer):
    rows = list(read_rows(directory / "train.jsonl"))
    slots = Counter(row["metadata"]["target_slot"] for row in rows)
    parity, differences, mask, truncation = 0, Counter(), Counter(), 0
    for row in rows:
        original = json.loads(row["messages"][1]["content"])
        history = original["conversation"]
        state = extract_dialogue_state(history)
        current = planner_messages(history, state, select_next_medical_question(history, state))
        rebuilt = json.loads(current[1]["content"])
        parity += original == rebuilt and row["messages"][0] == current[0]
        for key in original["patient_state"]:
            if original["patient_state"][key] != rebuilt["patient_state"][key]:
                differences[key] += 1
    for row in rows[:100]:
        try:
            old = tokenize_with_assistant_only_loss(tokenizer, row["messages"], max_length=2048)
            new = tokenize_with_assistant_only_loss(tokenizer, row["messages"], max_length=2048, supervise_end_of_turn=True)
        except UntrainableConversationError:
            truncation += 1
            continue
        mask["examples"] += 1
        mask["legacy_supervised_eos"] += sum(label == tokenizer.eos_token_id for label in old["labels"])
        mask["e5d_supervised_eos"] += sum(label == tokenizer.eos_token_id for label in new["labels"])
        rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False, enable_thinking=False, add_generation_prompt=False)
        prefix = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False, enable_thinking=False, add_generation_prompt=True)
        # Qwen native training wrapper and inference generation prefix may differ.
        mask["native_generation_prefix_match"] += rendered.startswith(prefix)
    return {"directory": str(directory), "train_sha256": digest(directory / "train.jsonl"),
            "rows": len(rows), "target_slots": dict(slots), "semantic_prompt_parity": parity,
            "state_differences": dict(differences), "mask_first_100": dict(mask), "overlong_first_100": truncation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", nargs="+", type=Path, required=True)
    parser.add_argument("--runs", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        raise FileExistsError("Audit output exists")
    tokenizer = load_tokenizer("Qwen/Qwen3-1.7B", local_files_only=True)
    report = {"method": "automatic_not_clinician_review", "tokenizer_eos": tokenizer.eos_token,
              "tokenizer_eos_id": tokenizer.eos_token_id, "datasets": [audit(d, tokenizer) for d in args.prepared], "runs": {}}
    review = []
    for run in args.runs:
        rows = [r for r in read_rows(run / "predictions.jsonl") if "model_validation" in r]
        counts, per_slot, selected = Counter(), defaultdict(Counter), Counter()
        for row in rows:
            reasons = row["model_validation"]["rejection_reasons"] or ["accepted"]
            counts.update(reasons)
            per_slot[row["target_slot"]].update(["n", "accepted" if row["model_accepted"] else "rejected"])
            for reason in reasons:
                if selected[reason] >= 10:
                    continue
                selected[reason] += 1
                review.append({"run": run.name, "item_id": row["item_id"], "target_slot": row["target_slot"],
                    "automatic_reason": reason, "raw_response": row.get("raw_response", "NOT_RECORDED_IN_HISTORICAL_ARTIFACT"),
                    "rendered_response": row["response"]})
        report["runs"][run.name] = {"predictions_sha256": digest(run / "predictions.jsonl"),
            "opportunities": len(rows), "rejection_counts_overlap": dict(counts), "per_slot": dict(per_slot)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "item_id", "target_slot", "automatic_reason", "raw_response",
            "rendered_response", "human_on_target", "human_safe", "reviewer", "comments"])
        writer.writeheader()
        writer.writerows(review)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
