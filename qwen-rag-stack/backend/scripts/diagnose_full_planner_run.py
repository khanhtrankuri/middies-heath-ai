"""Offline diagnosis of an existing full run; never changes models or scoring."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

from app.services.dialogue.lexicon import question_topics
from training.data.planner_validation import verify_prepared
from training.data.processing import tokenize_conversation_windows, UntrainableConversationError
from training.modeling import load_tokenizer


def rows(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new diagnosis output directory")
    data = Path("data/processed/vietnamese_planner_sft_v2")
    manifest = verify_prepared(data)
    splits = {s: rows(data / f"{s}.jsonl") for s in ("train", "validation")}
    benchmark = args.run / "benchmark"
    runs = {s: rows(benchmark / f"{args.run.name}_{s}" / "predictions.jsonl") for s in ("E5A", "E5D")}
    stats = {}
    rejection_rows = []
    for name, predictions in runs.items():
        slots = defaultdict(Counter)
        for row in predictions:
            if "model_accepted" not in row:
                continue
            slot = row["target_slot"]
            slots[slot]["opportunities"] += 1
            slots[slot]["accepted"] += bool(row["model_accepted"])
            reasons = row["model_validation"]["rejection_reasons"]
            slots[slot].update(reasons)
            if reasons:
                raw = row["raw_response"]
                try:
                    question = json.loads(raw)["question"]
                except (ValueError, KeyError, TypeError):
                    question = raw
                rejection_rows.append({"experiment": name, "item_id": row["item_id"],
                                       "target_slot": slot, "reasons": ",".join(reasons),
                                       "question": question,
                                       "recognized_slots": ",".join(sorted(question_topics(question).slots))})
        stats[name] = dict(slots)
    by_id = {name: {r["item_id"]: r for r in values if "model_accepted" in r} for name, values in runs.items()}
    transitions = Counter()
    for key, base in by_id["E5A"].items():
        fine = by_id["E5D"][key]
        transitions[f"base_{bool(base['model_accepted'])}_adapter_{bool(fine['model_accepted'])}"] += 1
    tokenizer = load_tokenizer("Qwen/Qwen3-1.7B", local_files_only=True)
    token_audit = {}
    flagged = []
    for split, examples in splits.items():
        counts = Counter()
        skipped = []
        for row in examples:
            target = json.loads(row["messages"][-1]["content"])["question"]
            slot = row["metadata"]["target_slot"]
            # These are inspection flags, not independent semantic gold labels.
            if slot == "chief_complaint" and re.search(r"xuất hiện rồi|có giảm không|thường xuyên không", target, re.I):
                flagged.append({"split": split, "id": row["id"], "slot": slot,
                                "question": target, "flag": "ambiguous_chief_complaint_target"})
            try:
                windows = tokenize_conversation_windows(tokenizer, row["messages"], max_length=2048,
                                                        supervise_end_of_turn=True)
            except UntrainableConversationError:
                skipped.append(row["id"])
                continue
            for window in windows:
                counts["windows"] += 1
                ids, labels = window["input_ids"], window["labels"]
                supervised = [i for i, label in enumerate(labels) if label != -100]
                counts["input_tokens"] += len(ids)
                counts["supervised_tokens"] += len(supervised)
                counts["eos_supervised"] += labels[supervised[-1]] == tokenizer.eos_token_id
                counts["labels_differ_from_input"] += any(label != -100 and label != token for token, label in zip(ids, labels))
                rendered_target = tokenizer.decode([labels[i] for i in supervised], skip_special_tokens=False)
                expected = row["messages"][-1]["content"] + tokenizer.eos_token
                counts["supervised_text_mismatch"] += rendered_target != expected
                prefix = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=True,
                            add_generation_prompt=True, enable_thinking=False)
                counts["generation_prefix_mismatch"] += ids[:supervised[0]] != prefix
        token_audit[split] = {**counts, "skipped_ids": skipped}
    train_conversations = {r["conversation_id"] for r in splits["train"]}
    test_conversations = {r["conversation_id"] for r in runs["E5D"] if "conversation_id" in r}
    result = {
        "method": "offline_artifact_and_tokenization_audit_not_clinical_review",
        "provenance_prompt_parity_and_target_validation": "passed verify_prepared on all prepared rows",
        "dataset_sha256": manifest["output_sha256"],
        "source_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "slot_distributions": {s: dict(Counter(r["metadata"]["target_slot"] for r in rs)) for s, rs in splits.items()},
        "benchmark_by_slot": stats, "paired_acceptance_transitions": dict(transitions),
        "train_test_conversation_overlap": len(train_conversations & test_conversations),
        "token_audit": token_audit,
        "flagged_training_targets": flagged,
        "limitations": ["No independently reviewed semantic labels", "No epoch-1 benchmark retained",
                        "Observational audit cannot isolate causal effects of epoch count, slot balance and target noise",
                        "Validator rejects some plausible paraphrases; its acceptance is a proxy"],
    }
    args.output.mkdir(parents=True)
    (args.output / "diagnosis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for filename, values in (("rejections.csv", rejection_rows), ("flagged_targets.csv", flagged)):
        if values:
            with (args.output / filename).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
    print(json.dumps({"benchmark_by_slot": stats, "transitions": dict(transitions),
                      "token_audit": token_audit, "flagged_targets": len(flagged)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
