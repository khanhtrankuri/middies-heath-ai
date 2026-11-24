"""Regression tests for the weaknesses found by the thesis end-to-end suite (2026-11-24)."""
from __future__ import annotations

import asyncio

import pytest

from app.services.consultation import ConsultationOrchestrator
from app.services.dialogue.guardrails import check_scope
from app.services.rag.config import DocumentMetadata, RetrievedChunk
from app.services.rag.query_builder import ConsultationIntent, classify_intent
from app.services.rag.retriever import TOPIC_BONUS, boost_named_topic, topic_labels
from app.triage import find_red_flags
from tests.test_rag_consultation import SpyInference, SpyRAG


# --- Out-of-scope guard -------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Ngày mai Hà Nội có mưa không?", "Ai vô địch World Cup 2022?", "Cách nấu phở bò ngon tại nhà?",
    "Học Python có tốt không?", "Xe máy nào tiết kiệm xăng nhất?",
])
def test_off_topic_opening_questions_are_redirected(text):
    assert check_scope(text, first_turn=True).category == "out_of_scope"


@pytest.mark.parametrize("text", [
    "Sởi có lây không?", "Say nắng có biểu hiện gì?", "Uống nước chanh có tốt không?",
    "Làm sao để ngủ ngon hơn?", "Thủy đậu là bệnh gì?", "Tôi bị đau đầu.",
    "Migraine là gì?", "What is asthma?",
])
def test_health_questions_stay_in_scope(text):
    assert check_scope(text, first_turn=True).in_scope


@pytest.mark.parametrize("answer", ["Khoảng 2 ngày nay", "Có", "Không rõ", "Từ khi nào nhỉ?"])
def test_short_answers_later_in_a_conversation_are_never_refused(answer):
    assert check_scope(answer, first_turn=False).in_scope


# --- Intent ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["Thủy đậu là bệnh gì?", "Zona là bệnh gì vậy?"])
def test_disease_definition_questions_are_knowledge_questions(text):
    assert classify_intent([{"role": "user", "content": text}]) == ConsultationIntent.MEDICAL_INFORMATION


def test_personal_report_with_the_same_wording_stays_a_consultation():
    messages = [{"role": "user", "content": "Con tôi bị nổi mụn nước, đó là bệnh gì?"}]
    assert classify_intent(messages) == ConsultationIntent.SYMPTOM_CONSULTATION


# --- Emergency router: history and prevention -----------------------------------------------------

def test_resolved_distant_episode_and_prevention_question_do_not_escalate():
    assert find_red_flags("Năm ngoái tôi từng bị ngất một lần, giờ đã khỏe. Làm sao để phòng ngất?") == []


@pytest.mark.parametrize("text", [
    "Hôm qua tôi bị ngất", "Năm ngoái tôi bị ngất",  # no recovery stated
    "Tôi từng bị ngất, hôm nay lại ngất",            # current episode
    "Tôi đau ngực, trước đây từng bị nhồi máu",      # current symptom, past history
])
def test_current_or_unresolved_episodes_still_escalate(text):
    assert find_red_flags(text)


def test_past_self_harm_is_never_treated_as_history():
    assert find_red_flags("Năm ngoái tôi từng muốn tự tử, giờ đã ổn")


# --- Retrieval: longest named topic wins ------------------------------------------------------------

def _chunk(source_id: str, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=f"{source_id}-0", text=text, score=score, metadata=DocumentMetadata(
        source_id=source_id, title=source_id, document_hash="a" * 64))


def test_named_disease_overtakes_a_generic_symptom_card():
    fever = _chunk("fever", "Fever.\nNhãn chủ đề tiếng Việt (do nhóm phát triển gán): sốt, sốt cao.\n", 0.031)
    dengue = _chunk("dengue", "Dengue.\nNhãn chủ đề tiếng Việt (do nhóm phát triển gán): sốt xuất huyết Dengue.\n", 0.016)
    labels = topic_labels([fever, dengue])
    ranked = boost_named_topic("Bệnh sốt xuất huyết có những dấu hiệu nào?", [fever, dengue], labels)
    assert [c.metadata.source_id for c in ranked] == ["dengue", "fever"]
    assert ranked[0].score == pytest.approx(0.016 + TOPIC_BONUS)
    # A question naming only the symptom keeps the fever card first.
    assert boost_named_topic("Sốt cao phải làm sao?", [fever, dengue], labels)[0].metadata.source_id == "fever"


# --- Grounded answer: one rewrite when the model drops citations -----------------------------------

class ForgetfulInference(SpyInference):
    def __init__(self, second: str) -> None:
        super().__init__()
        self.second = second

    async def generate(self, messages):
        self.calls.append(messages)
        return "Migraine là chứng đau đầu tái phát." if len(self.calls) == 1 else self.second


def test_missing_citation_triggers_one_rewrite(tmp_path):
    inference = ForgetfulInference("Migraine là chứng đau đầu tái phát [S1].")
    result = asyncio.run(ConsultationOrchestrator(inference, SpyRAG(tmp_path), "spy").respond(
        [{"role": "user", "content": "Migraine là gì?"}]))
    assert len(inference.calls) == 2
    assert inference.calls[1][-1]["role"] == "user" and "[S1]" in inference.calls[1][-1]["content"]
    assert result.grounding_status == "grounded" and [c.citation_id for c in result.citations] == ["S1"]


def test_rewrite_without_citation_keeps_the_degraded_label(tmp_path):
    inference = ForgetfulInference("Vẫn không có nguồn.")
    result = asyncio.run(ConsultationOrchestrator(inference, SpyRAG(tmp_path), "spy").respond(
        [{"role": "user", "content": "Migraine là gì?"}]))
    assert len(inference.calls) == 2
    assert result.grounding_status == "degraded" and not result.citations
    assert "chưa liên kết được với nguồn" in result.reply
