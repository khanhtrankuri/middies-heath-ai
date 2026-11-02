from __future__ import annotations

import asyncio
import pytest
from pathlib import Path

from app.services.consultation import ConsultationOrchestrator
from app.services.rag.config import DocumentMetadata, RAGConfig, RetrievedChunk
from app.services.rag.service import RAGService


class SpyInference:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        if "Chỉ hỏi 1–2 câu" in messages[0]["content"]:
            return "Triệu chứng bắt đầu từ khi nào và mức độ hiện tại là bao nhiêu trên thang 0–10?"
        return (
            "Thông tin bạn đã cung cấp: đau nửa đầu, buồn nôn và sợ ánh sáng.\n\n"
            "Khả năng có thể liên quan: migraine là một khả năng cần được nhân viên y tế đánh giá, "
            "không phải chẩn đoán. [S1]\n\n"
            "Khi nào cần trợ giúp y tế: đi khám nếu triệu chứng kéo dài hoặc tăng lên; cấp cứu nếu "
            "xuất hiện dấu hiệu nguy hiểm được nêu trong nguồn. [S1]\n\n"
            "Thông tin chỉ để tham khảo, không thay thế khám và chẩn đoán của bác sĩ."
        )


class SpyRAG(RAGService):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__(
            RAGConfig(
                enabled=True,
                index_path=tmp_path,
                embedding_model="test",
                top_k=8,
                final_k=4,
            )
        )
        self.calls: list[list[str]] = []

    async def retrieve_many(self, queries, final_k=None):
        del final_k
        self.calls.append(list(queries))
        return [
            RetrievedChunk(
                chunk_id="migraine-1",
                text="Migraine is a recurring headache disorder with possible nausea and light sensitivity.",
                score=0.95,
                metadata=DocumentMetadata(
                    source_id="fixture-migraine-overview",
                    title="Migraine overview",
                    organization="Test authority",
                    source_url="https://example.test/migraine",
                    section="Overview",
                    document_hash="a" * 64,
                    source_version="test-fixture-v1", review_status="source_checked",
                    reviewed_by="synthetic test fixture", reviewed_at="2026-10-31",
                ),
            )
        ]


@pytest.mark.parametrize("answer", ["Bạn bị viêm ruột thừa [S1].", "Bạn nên dùng amoxicillin [S1].",
    "Hãy uống paracetamol [S1].", "Bạn chắc chắn mắc viêm phổi [S1]."])
def test_final_answer_suppresses_diagnosis_and_prescribing_without_a_dose(tmp_path, answer):
    class UnsafeInference(SpyInference):
        async def generate(self, messages):
            return answer
    result = asyncio.run(ConsultationOrchestrator(UnsafeInference(), SpyRAG(tmp_path), "spy").respond(
        [{"role": "user", "content": "Migraine là gì?"}]))
    assert result.provider == "safety-validator"
    assert not result.citations and result.grounding_status == "degraded"
    assert answer not in result.reply


def test_final_answer_preserves_uncertainty_and_advice_against_self_medication():
    from app.services.consultation import unsafe_final_response
    assert not unsafe_final_response("Bạn có thể bị migraine; không thể kết luận qua hội thoại.")
    assert not unsafe_final_response("Không nên tự ý dùng amoxicillin.")


def test_unreviewed_sources_do_not_ground_a_medical_answer(tmp_path):
    class UnreviewedRAG(SpyRAG):
        async def retrieve_many(self, queries, final_k=None):
            chunks = await super().retrieve_many(queries, final_k)
            chunks[0].metadata.review_status = "unreviewed"
            return chunks
    inference = SpyInference()
    response = asyncio.run(ConsultationOrchestrator(inference, UnreviewedRAG(tmp_path), "spy").respond([
        {"role": "user", "content": "Migraine là gì?"},
    ]))
    assert response.grounding_status == "degraded" and not response.citations
    assert response.provider == "planner-template"
    assert not inference.calls


def test_direct_medical_question_calls_rag_and_passes_context_to_model(tmp_path: Path) -> None:
    inference = SpyInference()
    rag = SpyRAG(tmp_path)
    orchestrator = ConsultationOrchestrator(inference, rag, "spy")

    response = asyncio.run(
        orchestrator.respond([{"role": "user", "content": "Migraine là gì?"}])
    )

    assert response.action == "GROUNDED_ANSWER"
    assert response.grounding_status == "grounded"
    assert response.citations[0].citation_id == "S1"
    assert rag.calls
    assert "NGUỒN THAM KHẢO" in inference.calls[0][1]["content"]
    assert "[S1]" in response.reply


def test_symptom_flow_asks_then_finalizes_with_rag(tmp_path: Path) -> None:
    inference = SpyInference()
    rag = SpyRAG(tmp_path)
    orchestrator = ConsultationOrchestrator(inference, rag, "spy")
    first = [{"role": "user", "content": "Tôi đau nửa đầu bên trái, buồn nôn và sợ ánh sáng."}]

    ask = asyncio.run(orchestrator.respond(first))
    assert ask.action == "ASK_MORE"
    assert ask.citations == []
    assert not rag.calls
    assert len(inference.calls) == 1

    sufficient = [
        *first,
        {"role": "assistant", "content": ask.reply},
        {"role": "user", "content": "Đã kéo dài 2 ngày, mức 7/10, không yếu liệt."},
    ]
    final = asyncio.run(orchestrator.respond(sufficient))

    assert final.action == "FINALIZE"
    assert final.grounding_status == "grounded"
    assert final.patient_state["duration"] == "kéo dài 2 ngày"
    assert final.patient_state["location"] == "nửa đầu"
    assert final.citations
    assert rag.calls
    assert "Thông tin bạn đã cung cấp" in final.reply
    assert "Khả năng có thể liên quan" in final.reply
    assert "Khi nào cần trợ giúp y tế" in final.reply
    assert "Bạn chắc chắn bị migraine" not in final.reply
    assert final.disclaimer


def test_missing_rag_uses_degraded_mode_without_fake_citations(tmp_path: Path) -> None:
    inference = SpyInference()
    rag = RAGService(RAGConfig(enabled=False, index_path=tmp_path))
    rag.load()
    orchestrator = ConsultationOrchestrator(inference, rag, "spy")

    response = asyncio.run(
        orchestrator.respond([{"role": "user", "content": "Migraine là gì?"}])
    )

    assert response.grounding_status == "degraded"
    assert response.citations == []
    assert "không kèm trích dẫn" in response.reply
    assert "[S1]" not in response.reply


def test_missing_evidence_does_not_generate_unsupported_medical_advice(tmp_path):
    inference = SpyInference()
    rag = RAGService(RAGConfig(enabled=False, index_path=tmp_path))
    response = asyncio.run(ConsultationOrchestrator(inference, rag, "transformers").respond(
        [{"role": "user", "content": "Migraine là gì?"}]
    ))
    assert not inference.calls
    assert response.grounding_status == "degraded"
    assert response.citations == []


def test_missing_duration_is_always_requested(tmp_path):
    class UnfocusedInference:
        async def generate(self, messages):
            return "Triệu chứng xảy ra thường xuyên không?"
    response = asyncio.run(ConsultationOrchestrator(UnfocusedInference(), SpyRAG(tmp_path), "test").respond(
        [{"role": "user", "content": "Tôi đau đầu"}]
    ))
    assert response.action == "ASK_MORE"
    assert "bao lâu" in response.reply


def test_uncited_generation_is_not_labeled_grounded(tmp_path: Path) -> None:
    class UncitedInference(SpyInference):
        async def generate(self, messages):
            return "An answer with an invented reference [S99]."

    response = asyncio.run(ConsultationOrchestrator(
        UncitedInference(), SpyRAG(tmp_path), "spy"
    ).respond([{"role": "user", "content": "Migraine là gì?"}]))

    assert response.grounding_status == "degraded"
    assert response.citations == []
    assert "[S99]" not in response.reply
    assert "[S1]" not in response.reply
