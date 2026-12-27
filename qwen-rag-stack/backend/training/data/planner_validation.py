"""Fail closed before E5C training if prepared split provenance has changed."""
import hashlib
import json
from pathlib import Path

from app.services.dialogue.prompts import PLANNER_PROMPT_VERSION, PLANNER_SYSTEM_PROMPT
from training.data.prepare_dialogue import DEFAULT_REVISION


def verify_prepared(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset_revision"] != DEFAULT_REVISION or manifest["prompt_version"] != PLANNER_PROMPT_VERSION:
        raise ValueError("Prepared planner data uses a different revision or prompt")
    if manifest["allow_unreviewed_templates"]:
        raise ValueError("E5C default training excludes unreviewed template labels")
    conversations = {}
    for split in ("train", "validation"):
        path = directory / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["output_sha256"][path.name]:
            raise ValueError("Prepared planner split hash mismatch")
        conversations[split] = set()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                meta = row["metadata"]
                if meta["split"] != split or meta["system_prompt_version"] != PLANNER_PROMPT_VERSION:
                    raise ValueError("Invalid planner row split or prompt")
                allowed_labels = ({"auto_filtered_dataset_question", "teacher_validated_question"}
                                  if manifest.get("version") == "planner-teacher-v1" else {"auto_filtered_dataset_question"})
                if meta["label_source"] not in allowed_labels:
                    raise ValueError("Unexpected label provenance")
                if [m["role"] for m in row["messages"]] != ["system", "user", "assistant"]:
                    raise ValueError("Planner SFT must supervise only the final assistant question")
                if not row["messages"][0]["content"].startswith(PLANNER_SYSTEM_PROMPT):
                    raise ValueError("Training/inference system prompt mismatch")
                if manifest.get("version") in {"planner-sft-v2", "planner-teacher-v1"}:
                    from app.services.dialogue import extract_dialogue_state, select_next_medical_question
                    from app.services.dialogue.prompts import planner_messages
                    from app.services.dialogue.question_generator import resolve_question
                    from training.data.prepare_planner_sft import v2_rejections
                    payload = json.loads(row["messages"][1]["content"])
                    history = payload["conversation"]
                    state = extract_dialogue_state(history)
                    decision = select_next_medical_question(history, state)
                    target = row["messages"][-1]["content"]
                    result = resolve_question(target, decision, state)
                    if not decision.should_ask or not result.validation["accepted"] or v2_rejections(history, result.text):
                        raise ValueError("Invalid E5D question target")
                    expected = planner_messages(history, state, decision)
                    # JSON object insertion order (e.g. asked_slots populated
                    # from a set) is not a semantic prompt difference.
                    if row["messages"][0] != expected[0] or payload != json.loads(expected[1]["content"]):
                        raise ValueError("E5D prompt parity mismatch")
                    if meta.get("preparation_version") != manifest["version"] or meta["target_slot"] != decision.slot:
                        raise ValueError("E5D target provenance mismatch")
                    if hashlib.sha256(result.text.encode("utf-8")).hexdigest() != meta.get("target_question_sha256"):
                        raise ValueError("E5D target question hash mismatch")
                conversations[split].add(row["conversation_id"])
    if conversations["train"] & conversations["validation"]:
        raise ValueError("Train/validation conversation leakage")
    return manifest
