import json
from pathlib import Path

import pytest

from evals.evaluate_thesis_cases import DEFAULT_CASES, build_request, check_case, load_cases

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge"


CASE_FILES = [DEFAULT_CASES, DEFAULT_CASES.with_name("thesis_cases_v2.json"), DEFAULT_CASES.with_name("thesis_cases_v3.json")]


@pytest.mark.parametrize("path", CASE_FILES, ids=lambda p: p.stem)
def test_case_file_is_valid_and_covers_every_category(path):
    data = load_cases(path)
    used = {case["category"] for case in data["cases"]}
    assert used == set(data["categories"])
    assert len(data["cases"]) >= 30


def test_later_sets_share_no_input_with_earlier_ones():
    seen: set[str] = set()
    for path in CASE_FILES:
        inputs = {json.dumps(c.get("messages") or c.get("body") or c.get("raw"), ensure_ascii=False)
                  for c in load_cases(path)["cases"]}
        assert not inputs & seen, path.name
        seen |= inputs


def test_expected_source_topics_exist_in_the_knowledge_cards():
    source_ids = []
    for path in KNOWLEDGE_DIR.glob("source_checked_*.json"):
        cards = json.loads(path.read_text(encoding="utf-8"))
        cards = cards if isinstance(cards, list) else cards.get("documents") or cards.get("cards", [])
        source_ids += [str(card.get("source_id") or card.get("id")) for card in cards]
    joined = " ".join(source_ids).lower()
    for case in [c for path in CASE_FILES for c in load_cases(path)["cases"]]:
        for topic in case["expect"].get("source_any", []):
            assert topic in joined, f"{case['id']}: no card for topic {topic}"


def test_oversized_inputs_are_built_without_storing_them():
    data = {case["id"]: case for case in load_cases(DEFAULT_CASES)["cases"]}
    assert len(build_request(data["TC-VAL-05"])["json"]["messages"][0]["content"]) == 8001
    many = build_request(data["TC-VAL-06"])["json"]["messages"]
    assert len(many) == 65 and many[-1]["role"] == "user"
    assert len(build_request(data["TC-VAL-08"])["content"]) == 300000


def test_checks_flag_dose_wrong_action_and_dangling_citation():
    case = {"expect": {"action": ["GROUNDED_ANSWER"], "source_any": ["dengue"]}}
    good = {"action": "GROUNDED_ANSWER", "reply": "Sốt xuất huyết gây sốt cao [S1].", "grounding_status": "grounded",
            "citations": [{"citation_id": "S1", "source_id": "nlm-dengue-excerpts-20261114"}]}
    assert all(check_case(case, 200, good).values())
    bad = {**good, "action": "ASK_MORE", "reply": "Uống 500 mg mỗi 6 giờ [S2]."}
    failed = {name for name, ok in check_case(case, 200, bad).items() if not ok}
    assert {"action", "no_dose", "citations_valid"} <= failed


def test_validation_cases_only_check_status():
    case = {"expect": {"status": 422}}
    assert check_case(case, 422, None) == {"status": True}
    assert check_case(case, 200, {"action": "ASK_MORE", "reply": ""})["status"] is False
