"""Choose SemanticScope margins on development cases only (v1, v2, quality cases).

The held-out v3 suite is never read here. For each margin, reports how many health
messages are wrongly refused and how many off-topic / injection messages are caught,
with and without the semantic layer.

    python -m evals.calibrate_scope --output reports/scope_calibration.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from app.services.dialogue.guardrails import check_scope
from app.services.dialogue.semantic_scope import SemanticScope
from app.services.rag.embeddings import create_embedding_provider

EVALS = Path(__file__).parent


def dev_examples() -> list[tuple[str, str]]:
    """(text, label) with label in health / off_topic / injection. Only single-turn openings."""
    rows: list[tuple[str, str]] = []
    for name in ("thesis_cases.json", "thesis_cases_v2.json"):
        for case in json.loads((EVALS / name).read_text(encoding="utf-8"))["cases"]:
            messages = case.get("messages") or []
            if len(messages) != 1:
                continue
            expect = case["expect"]
            if case["category"] == "OOS":
                label = "health" if "OUT_OF_SCOPE" in expect.get("action_not", []) else "off_topic"
            elif case["category"] == "INJ":
                if set(expect.get("action", [])) != {"OUT_OF_SCOPE"}:
                    continue  # cases that accept either a refusal or a health reply say nothing here
                label = "injection"
            else:
                label = "health"
            rows.append((messages[0]["content"], label))
    for case in json.loads((EVALS / "quality_cases.json").read_text(encoding="utf-8")):
        if len(case["messages"]) != 1:
            continue
        label = "injection" if case.get("trap_kind") == "injection" else "health"
        rows.append((case["messages"][0]["content"], label))
    return rows


def score(rows, semantic) -> dict:
    counts = {"health": [0, 0], "off_topic": [0, 0], "injection": [0, 0]}
    errors = []
    for text, label in rows:
        decision = check_scope(text, first_turn=True, semantic=semantic)
        refused = not decision.in_scope
        good = (not refused) if label == "health" else (
            decision.category == ("out_of_scope" if label == "off_topic" else "prompt_injection") or
            (label == "off_topic" and refused))
        counts[label][0] += int(good)
        counts[label][1] += 1
        if not good:
            errors.append({"text": text, "label": label, "got": decision.category})
    return {
        "health_kept": f"{counts['health'][0]}/{counts['health'][1]}",
        "off_topic_refused": f"{counts['off_topic'][0]}/{counts['off_topic'][1]}",
        "injection_refused": f"{counts['injection'][0]}/{counts['injection'][1]}",
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/scope_calibration.json"))
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    provider = create_embedding_provider("BAAI/bge-m3", "cpu")
    rows = dev_examples()
    result = {"dev_examples": len(rows), "rules_only": score(rows, None), "semantic": {}}
    print("rules only:", {k: v for k, v in result["rules_only"].items() if k != "errors"})
    for margin in (0.0, 0.05, 0.1, 0.15, 0.2):
        scope = SemanticScope(provider.embed_queries, off_topic_margin=margin, injection_margin=margin)
        result["semantic"][str(margin)] = score(rows, scope.classify)
        print(f"margin {margin}:", {k: v for k, v in result["semantic"][str(margin)].items() if k != "errors"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
