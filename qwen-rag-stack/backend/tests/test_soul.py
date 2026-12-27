"""SOUL.md changes tone only: openers stay fact-free and safety prompts stay intact."""
import asyncio
import json

import pytest

from app.services import soul
from app.services.consultation import ConsultationOrchestrator, _grounded_prompt
from app.services.dialogue import extract_dialogue_state
from app.services.dialogue.lexicon import question_topics
from app.services.dialogue.prompts import CONDITION_NOUN, DOSE, PLANNER_SYSTEM_PROMPT
from test_consultation_dialogue import FixedInference
from test_rag_consultation import SpyRAG

ALL_OPENERS = soul.acknowledgements() + soul.unsure_acknowledgements()


def test_soul_file_provides_persona_and_openers():
    assert soul.SOUL_PATH.is_file()
    assert "MedAI" in soul.persona_prompt()
    assert soul.acknowledgements()
    assert soul.unsure_acknowledgements()


@pytest.mark.parametrize("opener", ALL_OPENERS)
def test_openers_are_short_fact_free_and_ask_nothing(opener):
    assert "?" not in opener and "？" not in opener
    assert len(opener) < 60
    # The dialogue tracker reads assistant turns; an opener must not look like a slot question.
    assert not question_topics(opener).slots
    assert not question_topics(opener).symptoms
    assert not CONDITION_NOUN.search(opener)
    assert not DOSE.search(opener)


def test_opener_rotates_and_switches_for_unsure_answers():
    first = soul.acknowledgement([{"role": "user", "content": "Tôi bị ho."}])
    second = soul.acknowledgement([
        {"role": "user", "content": "Tôi bị ho."},
        {"role": "assistant", "content": "Bạn ho từ khi nào?"},
        {"role": "user", "content": "Từ hôm qua."},
    ])
    assert first in soul.acknowledgements() and second in soul.acknowledgements()
    assert first != second
    unsure = soul.acknowledgement([
        {"role": "user", "content": "Tôi bị ho."},
        {"role": "assistant", "content": "Bạn ho từ khi nào?"},
        {"role": "user", "content": "Không rõ nữa"},
    ])
    assert unsure in soul.unsure_acknowledgements()


def test_opener_does_not_change_tracked_dialogue_state():
    def conversation(question):
        return [
            {"role": "user", "content": "Tôi bị đau đầu."},
            {"role": "assistant", "content": question},
            {"role": "user", "content": "Từ 2 ngày nay, đau vừa."},
        ]

    bare = "Bạn bị đau đầu từ khi nào?"
    for opener in ALL_OPENERS:
        with_opener = extract_dialogue_state(conversation(f"{opener} {bare}")).model_dump(mode="json")
        assert with_opener == extract_dialogue_state(conversation(bare)).model_dump(mode="json")


def test_ask_more_reply_gets_opener_but_question_is_unchanged(tmp_path):
    question = "Bạn đau ở vùng nào của bụng: trên rốn hay bụng dưới?"
    inference = FixedInference(json.dumps({"question": question}, ensure_ascii=False))
    response = asyncio.run(ConsultationOrchestrator(inference, SpyRAG(tmp_path), "spy").respond(
        [{"role": "user", "content": "Tôi bị đau bụng từ hôm qua."}]
    ))
    assert response.question_source == "model"
    assert response.next_question["text"] == question
    assert response.reply == f"{soul.acknowledgements()[0]} {question}"
    # The frozen Planner prompt (E5A benchmark) is sent unchanged.
    assert inference.calls[0][0]["content"].startswith(PLANNER_SYSTEM_PROMPT)


def test_persona_precedes_but_keeps_grounded_safety_rules():
    prompt = _grounded_prompt()
    assert prompt.startswith(soul.persona_prompt())
    assert "Không kê đơn" in prompt and "Không khẳng định chẩn đoán" in prompt


def test_soul_can_be_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDDIES_SOUL_ENABLED", "false")
    assert soul.persona_prompt() == ""
    assert soul.acknowledgement([{"role": "user", "content": "Tôi bị ho."}]) == ""
    question = "Bạn đau ở vùng nào của bụng: trên rốn hay bụng dưới?"
    inference = FixedInference(json.dumps({"question": question}, ensure_ascii=False))
    response = asyncio.run(ConsultationOrchestrator(inference, SpyRAG(tmp_path), "spy").respond(
        [{"role": "user", "content": "Tôi bị đau bụng từ hôm qua."}]
    ))
    assert response.reply == question
