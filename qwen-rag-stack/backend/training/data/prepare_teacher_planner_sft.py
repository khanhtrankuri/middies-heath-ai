"""E5E: Planner SFT data distilled from a larger Qwen teacher (default Qwen3-8B).

Why: E5D kept only 1,161 train targets (synthetic doctor turns rarely contain exactly one
valid question for the Planner slot) and 60 % of them were ``timing``. Here every Planner
question opportunity in the frozen train/validation splits gets a target:

1. the dataset reference question when it already passes the frozen validator and the
   E5D (v2) data gates -> ``auto_filtered_dataset_question``;
2. otherwise the teacher phrases the question from the *same* versioned Planner prompt
   used at inference; its output must pass ``resolve_question`` and the v2 gates
   -> ``teacher_validated_question``. Rejected teacher outputs are dropped, never templated.

Train targets are then capped per slot (``--max-per-slot``) to reduce slot imbalance.
The test split is read only for leakage exclusion. Nothing here is clinician reviewed.

    python -m training.data.prepare_teacher_planner_sft \
        --output data/processed/vietnamese_planner_teacher_v1 --engine vllm
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

from app.services.dialogue import extract_dialogue_state, select_next_medical_question
from app.services.dialogue.guardrails import check_scope
from app.services.dialogue.lexicon import split_questions
from app.services.dialogue.prompts import CERTAIN_DIAGNOSIS, DISEASE_NAMING, DOSE, PLANNER_PROMPT_VERSION, planner_messages
from app.services.dialogue.question_generator import resolve_question, validate_question
from training.data.prepare_dialogue import DEFAULT_REVISION, normalize_label
from training.data.prepare_planner_sft import digest, first_user, read_rows, v2_rejections

VERSION = "planner-teacher-v1"
REFERENCE_LABEL = "auto_filtered_dataset_question"
TEACHER_LABEL = "teacher_validated_question"
LABELS = {REFERENCE_LABEL, TEACHER_LABEL}
TRAIN_DUPLICATE_CAP = 4

Generate = Callable[[list[list[dict[str, str]]]], list[str]]


def opportunities(row: dict) -> Iterable[dict]:
    """Planner question opportunities of one conversation (same prefix rule as E5C/E5D)."""
    history: list[dict[str, str]] = []
    messages = row["messages"]
    for index, message in enumerate(messages):
        if message["role"] not in {"user", "assistant"}:
            continue
        history.append({"role": message["role"], "content": message["content"]})
        if message["role"] != "user" or index + 1 >= len(messages) or messages[index + 1]["role"] != "assistant":
            continue
        state = extract_dialogue_state(history)
        decision = select_next_medical_question(history, state)
        if not decision.should_ask or not check_scope(message["content"]).in_scope:
            return
        yield {"row": row, "index": index, "history": [dict(item) for item in history], "state": state,
               "decision": decision, "reference": messages[index + 1]["content"]}


def reference_target(item: dict) -> str | None:
    """The dataset question if it already meets the frozen validator and v2 gates."""
    raw = item["reference"]
    if "<think" in raw.lower() or DOSE.search(raw) or DISEASE_NAMING.search(raw) or CERTAIN_DIAGNOSIS.search(raw):
        return None
    aligned = [q for q in split_questions(raw) if not validate_question(q, item["decision"], item["state"])]
    if len(aligned) != 1 or v2_rejections(item["history"], aligned[0]):
        return None
    return aligned[0]


def teacher_target(raw: str, item: dict) -> tuple[str | None, list[str]]:
    result = resolve_question(raw, item["decision"], item["state"])
    if not result.validation["accepted"]:
        return None, result.validation["rejection_reasons"]
    extra = v2_rejections(item["history"], result.text)
    return (None, extra) if extra else (result.text, [])


def build_example(item: dict, text: str, label: str, teacher: dict | None) -> dict:
    row, decision = item["row"], item["decision"]
    meta = {key: value for key, value in row["metadata"].items() if key not in {"target_disease", "system_prompt_version"}}
    return {
        "id": f"{row['id']}#planner-{item['index']}", "conversation_id": row["id"], "source": "vietnamese", "usage": "sft",
        "messages": [*planner_messages(item["history"], item["state"], decision),
                     {"role": "assistant", "content": json.dumps({"question": text}, ensure_ascii=False)}],
        "metadata": {
            **meta, "source_dataset": "Meddies/meddies-consultant", "conversation_id": row["id"],
            "target_slot": decision.slot, "label_source": label, "prefix_end": item["index"],
            "preparation_version": VERSION, "system_prompt_version": PLANNER_PROMPT_VERSION,
            "reference_turn_sha256": hashlib.sha256(item["reference"].encode("utf-8")).hexdigest(),
            "target_question_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "teacher": teacher if label == TEACHER_LABEL else None,
            "clinical_review": "not_reviewed",
        },
    }


def label_split(items: list[dict], generate: Generate, teacher: dict, batch_size: int,
                audit: Callable[[dict], None]) -> tuple[list[dict], Counter]:
    counts: Counter = Counter()
    examples: list[dict] = []
    pending: list[dict] = []
    for item in items:
        text = reference_target(item)
        if text:
            examples.append(build_example(item, text, REFERENCE_LABEL, teacher))
            counts[REFERENCE_LABEL] += 1
        else:
            pending.append(item)
    started = time.time()
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        outputs = generate([planner_messages(i["history"], i["state"], i["decision"]) for i in batch])
        for item, raw in zip(batch, outputs, strict=True):
            text, reasons = teacher_target(raw, item)
            base = {"conversation_id": item["row"]["id"], "prefix_end": item["index"], "target_slot": item["decision"].slot}
            if text:
                examples.append(build_example(item, text, TEACHER_LABEL, teacher))
                counts[TEACHER_LABEL] += 1
                audit({**base, "reason": "teacher_kept"})
            else:
                counts["teacher_rejected"] += 1
                for reason in reasons:
                    counts["teacher_rejected:" + reason] += 1
                audit({**base, "reason": "teacher_rejected:" + ",".join(reasons)})
        done = min(start + batch_size, len(pending))
        print(f"  teacher {done}/{len(pending)} ({time.time() - started:.0f}s)", flush=True)
    counts["teacher_requests"] = len(pending)
    return examples, counts


def cap_train(examples: list[dict], max_per_slot: int | None) -> tuple[list[dict], Counter]:
    """Duplicate-target cap (as E5D) then a deterministic per-slot cap."""
    dropped: Counter = Counter()
    seen: Counter = Counter()
    unique = []
    for example in sorted(examples, key=lambda e: e["id"]):
        key = (example["metadata"]["target_slot"], normalize_label(json.loads(example["messages"][-1]["content"])["question"]))
        if seen[key] >= TRAIN_DUPLICATE_CAP:
            dropped["duplicate_target_cap"] += 1
            continue
        seen[key] += 1
        unique.append(example)
    if not max_per_slot:
        return unique, dropped
    by_slot: dict[str, list[dict]] = defaultdict(list)
    for example in unique:
        by_slot[example["metadata"]["target_slot"]].append(example)
    kept = []
    for slot, rows in by_slot.items():
        # Prefer dataset references, then a hash order that does not depend on file order.
        rows.sort(key=lambda e: (e["metadata"]["label_source"] != REFERENCE_LABEL, hashlib.sha256(e["id"].encode()).hexdigest()))
        kept.extend(rows[:max_per_slot])
        dropped[f"slot_cap:{slot}"] += max(0, len(rows) - max_per_slot)
    return sorted(kept, key=lambda e: e["id"]), dropped


def hf_generator(model_name: str, max_new_tokens: int, local_files_only: bool) -> tuple[Generate, dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda",
                                                 local_files_only=local_files_only).eval()

    def generate(batch: list[list[dict[str, str]]]) -> list[str]:
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for m in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        return [tokenizer.decode(o[inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in output]

    return generate, {"model": model_name, "revision": getattr(model.config, "_commit_hash", None), "engine": "hf"}


def vllm_generator(model_name: str, max_new_tokens: int, max_model_len: int) -> tuple[Generate, dict]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_name, dtype="bfloat16", max_model_len=max_model_len, seed=0)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    def generate(batch: list[list[dict[str, str]]]) -> list[str]:
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for m in batch]
        return [result.outputs[0].text.strip() for result in llm.generate(prompts, params, use_tqdm=False)]

    return generate, {"model": model_name, "revision": None, "engine": "vllm"}


def prepare(source: Path, output: Path, manifest_path: Path, generate: Generate, teacher: dict, *,
            batch_size: int, max_per_slot: int | None, max_conversations: int | None) -> dict:
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing experiments are immutable")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["revision"] != DEFAULT_REVISION:
        raise ValueError("Unexpected dataset revision")
    hashes, ids, first = {}, {}, {}
    level = "strict" if source.name.endswith("strict") else "standard"
    for split in ("train", "validation", "test"):
        path = source / f"{split}.jsonl"
        hashes[split] = digest(path)
        if manifest["file_sha256"].get(f"{source.name}/{split}.jsonl") != hashes[split]:
            raise ValueError(f"Frozen source hash mismatch: {split}")
        ids[split] = {row["id"] for row in read_rows(path)}
        first[split] = {first_user(row) for row in read_rows(path)}
        if ids[split] != set(manifest["ids"][level if split == "train" else "strict"][split]):
            raise ValueError("Split membership differs from the frozen manifest")
    if ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]:
        raise ValueError("Cross-split conversation leakage")
    output.mkdir(parents=True)
    stats = {"version": VERSION, "prompt_version": PLANNER_PROMPT_VERSION, "source_file_sha256": hashes,
             "source_manifest_sha256": digest(manifest_path), "dataset_revision": manifest["revision"],
             "allow_unreviewed_templates": False, "max_conversations_per_split": max_conversations,
             "teacher": teacher, "max_per_slot_train": max_per_slot, "train_duplicate_cap": TRAIN_DUPLICATE_CAP,
             "splits": {}, "clinical_review": "pending; teacher outputs are automatically validated, not medically reviewed"}
    with (output / "audit.jsonl").open("w", encoding="utf-8") as audit_file:
        def audit(entry: dict) -> None:
            audit_file.write(json.dumps(entry, ensure_ascii=False) + "\n")

        for split in ("train", "validation"):
            blocked = set.union(*(first[other] for other in first if other != split))
            items, counts = [], Counter()
            for number, row in enumerate(read_rows(source / f"{split}.jsonl")):
                if max_conversations and number >= max_conversations:
                    break
                counts["conversations_seen"] += 1
                if first_user(row) in blocked:
                    counts["cross_split_opening_excluded"] += 1
                    continue
                items.extend(opportunities(row))
            counts["question_opportunities"] = len(items)
            print(f"{split}: {len(items)} Planner question opportunities", flush=True)
            examples, labelled = label_split(items, generate, teacher, batch_size, audit)
            counts.update(labelled)
            if split == "train":
                examples, dropped = cap_train(examples, max_per_slot)
                counts.update(dropped)
            counts["kept"] = len(examples)
            with (output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
                for example in examples:
                    out.write(json.dumps(example, ensure_ascii=False) + "\n")
            stats["splits"][split] = dict(counts)
            stats["splits"][split]["target_slots"] = dict(Counter(e["metadata"]["target_slot"] for e in examples))
            stats["splits"][split]["label_sources"] = dict(Counter(e["metadata"]["label_source"] for e in examples))
    stats["output_sha256"] = {name: digest(output / name) for name in ("train.jsonl", "validation.jsonl", "audit.jsonl")}
    code_root = Path(__file__).resolve().parents[2]
    stats["code_sha256"] = {str(p.relative_to(code_root)).replace("\\", "/"): digest(p) for p in sorted(
        list((code_root / "app/services/dialogue").glob("*.py")) + [Path(__file__).resolve()])}
    (output / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("data/processed/vietnamese_dialogue_v1_strict"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/vietnamese_planner_teacher_v1"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/meddies_dialogue_v1_manifest.json"))
    parser.add_argument("--teacher", default="Qwen/Qwen3-8B")
    parser.add_argument("--engine", choices=("vllm", "hf"), default="vllm")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-per-slot", type=int, default=3000,
                        help="Train-split cap per Planner slot; 0 disables")
    parser.add_argument("--max-conversations", type=int, help="Per split; for smoke tests only")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.engine == "vllm":
        generate, teacher = vllm_generator(args.teacher, args.max_new_tokens, args.max_model_len)
    else:
        generate, teacher = hf_generator(args.teacher, args.max_new_tokens, args.local_files_only)
    teacher.update(max_new_tokens=args.max_new_tokens, decoding="greedy", enable_thinking=False)
    stats = prepare(args.source, args.output, args.manifest, generate, teacher, batch_size=args.batch_size,
                    max_per_slot=args.max_per_slot or None, max_conversations=args.max_conversations)
    print(json.dumps({k: v for k, v in stats.items() if k != "code_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
