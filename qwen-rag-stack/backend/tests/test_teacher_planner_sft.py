"""E5E teacher-distilled Planner data: provenance, fail-closed validation and slot caps."""
import json
from pathlib import Path

from test_planner_guided_sft import frozen_fixture

from training.data import prepare_teacher_planner_sft as teacher_sft
from training.data.planner_validation import verify_prepared

TEACHER = {"model": "fake/teacher", "engine": "test"}


def suggested_question_teacher(batch):
    """Stands in for Qwen3-8B: phrase the Planner's own suggestion as JSON."""
    outputs = []
    for messages in batch:
        payload = json.loads(messages[1]["content"])
        outputs.append(json.dumps({"question": payload["planner_decision"]["suggested_question"]}, ensure_ascii=False))
    return outputs


def break_references(source: Path) -> None:
    """Replace every dataset doctor turn with a non-question so the teacher path is used."""
    for split in ("train", "validation", "test"):
        path = source / f"{split}.jsonl"
        row = json.loads(path.read_text(encoding="utf-8"))
        for message in row["messages"]:
            if message["role"] == "assistant":
                message["content"] = "Cảm ơn bạn đã chia sẻ."
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


def rehash(source: Path, manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        manifest["file_sha256"][f"{source.name}/{split}.jsonl"] = teacher_sft.digest(source / f"{split}.jsonl")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_reference_questions_are_kept_and_pass_e5e_verification(tmp_path):
    source, manifest = frozen_fixture(tmp_path)
    calls = []

    def teacher(batch):
        calls.append(len(batch))
        return suggested_question_teacher(batch)

    stats = teacher_sft.prepare(source, tmp_path / "out", manifest, teacher, TEACHER,
                                batch_size=8, max_per_slot=None, max_conversations=None)
    train = stats["splits"]["train"]
    assert train["label_sources"]["auto_filtered_dataset_question"] >= 1
    # Only opportunities whose dataset question failed the gates reach the teacher.
    assert sum(calls) == train["teacher_requests"] + stats["splits"]["validation"]["teacher_requests"]
    assert train["teacher_requests"] < train["question_opportunities"]
    assert verify_prepared(tmp_path / "out")["version"] == "planner-teacher-v1"


def test_teacher_fills_rejected_references_with_validated_targets(tmp_path):
    source, manifest = frozen_fixture(tmp_path)
    break_references(source)
    rehash(source, manifest)
    stats = teacher_sft.prepare(source, tmp_path / "out", manifest, suggested_question_teacher, TEACHER,
                                batch_size=8, max_per_slot=None, max_conversations=None)
    train = stats["splits"]["train"]
    assert train["label_sources"].get("teacher_validated_question", 0) >= 1
    rows = [json.loads(line) for line in (tmp_path / "out/train.jsonl").read_text(encoding="utf-8").splitlines()]
    teacher_rows = [r for r in rows if r["metadata"]["label_source"] == "teacher_validated_question"]
    assert all(r["metadata"]["teacher"]["model"] == "fake/teacher" for r in teacher_rows)
    assert all(r["metadata"]["clinical_review"] == "not_reviewed" for r in rows)
    assert verify_prepared(tmp_path / "out")["teacher"]["model"] == "fake/teacher"


def test_invalid_teacher_outputs_are_dropped_not_templated(tmp_path):
    source, manifest = frozen_fixture(tmp_path)
    break_references(source)
    rehash(source, manifest)

    def bad_teacher(batch):
        return ["Bạn có thể bị viêm ruột thừa. Bạn đau ở đâu?", "not json"][: len(batch)] + ["{}"] * max(0, len(batch) - 2)

    stats = teacher_sft.prepare(source, tmp_path / "out", manifest, bad_teacher, TEACHER,
                                batch_size=8, max_per_slot=None, max_conversations=None)
    assert stats["splits"]["train"]["kept"] == 0
    assert stats["splits"]["train"]["teacher_rejected"] >= 1
    assert (tmp_path / "out/train.jsonl").read_text(encoding="utf-8") == ""


def test_per_slot_cap_prefers_dataset_references():
    def example(i, slot, label):
        return {"id": f"c{i}", "messages": [{}, {}, {"content": json.dumps({"question": f"Câu hỏi {i}?"})}],
                "metadata": {"target_slot": slot, "label_source": label}}

    rows = [example(i, "timing", "teacher_validated_question") for i in range(5)]
    rows += [example(10, "timing", "auto_filtered_dataset_question"), example(11, "severity", "teacher_validated_question")]
    kept, dropped = teacher_sft.cap_train(rows, max_per_slot=2)
    timing = [r for r in kept if r["metadata"]["target_slot"] == "timing"]
    assert len(timing) == 2 and any(r["metadata"]["label_source"] == "auto_filtered_dataset_question" for r in timing)
    assert dropped["slot_cap:timing"] == 4 and len(kept) == 3


def test_h200_config_keeps_e5d_hyperparameters_except_batch_layout():
    from training.config import load_config, validate_training_config
    root = Path(__file__).parents[1] / "training/configs"
    e5e = load_config(root / "medical_planner_teacher_h200.yaml")
    e5d = load_config(root / "medical_planner_sft_v2_full.yaml")
    validate_training_config(e5e)
    assert e5e["experiment"] == "E5E" and e5e["dataset_mix"] == {"vietnamese_planner_teacher_v1": 1.0}
    assert e5e["model"]["name"] == e5d["model"]["name"] == "Qwen/Qwen3-1.7B"
    assert e5e["lora"] == e5d["lora"]
    for key in ("learning_rate", "num_train_epochs", "seed", "max_seq_length", "supervise_end_of_turn",
                "early_stopping_patience", "early_stopping_threshold"):
        assert e5e["training"][key] == e5d["training"][key], key
    effective = lambda c: c["training"]["per_device_train_batch_size"] * c["training"]["gradient_accumulation_steps"]
    assert effective(e5e) == effective(e5d) == 16
