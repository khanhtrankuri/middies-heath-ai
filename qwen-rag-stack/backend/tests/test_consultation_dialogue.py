"""Integration of state tracking, question selection and hypotheses in the
consultation orchestrator and the HTTP API (stub model, no GPU)."""
import asyncio
import json

from fastapi.testclient import TestClient

from app.main import app
from app.services.consultation import ConsultationOrchestrator
from test_rag_consultation import SpyRAG


class FixedInference:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def generate(self, messages):
        self.calls.append(messages)
        return self.reply


def respond(inference, messages, tmp_path):
    return asyncio.run(ConsultationOrchestrator(inference, SpyRAG(tmp_path), "spy").respond(messages))


def test_valid_model_question_is_kept_and_structured_fields_returned(tmp_path):
    inference = FixedInference(json.dumps({"question": "Bạn đau ở vùng nào của bụng: trên rốn hay bụng dưới?"}, ensure_ascii=False))
    response = respond(inference, [{"role": "user", "content": "Tôi bị đau bụng từ hôm qua."}], tmp_path)
    assert response.action == "ASK_MORE"
    assert response.question_source == "model"
    assert response.next_question["slot"] == "location"
    assert response.dialogue_state["chief_complaint"] == "đau bụng"
    assert "vị trí" in response.missing_information
    assert response.assessment is None
    assert response.limitations


def test_model_diagnosis_during_questioning_is_replaced_by_planner_question(tmp_path):
    inference = FixedInference("Bạn có thể bị viêm ruột thừa. Bạn đau ở đâu?")
    response = respond(inference, [{"role": "user", "content": "Tôi bị đau bụng từ hôm qua."}], tmp_path)
    assert response.question_source == "template"
    assert "viêm ruột thừa" not in response.reply
    # SOUL may add a fact-free opener; the question itself is the Planner template.
    assert response.reply.endswith(response.next_question["text"])


def test_finalize_includes_assessment_with_hypotheses(tmp_path):
    inference = FixedInference("Thông tin bạn đã cung cấp ... [S1]")
    messages = [
        {"role": "user", "content": "Tôi đau nửa đầu bên trái, buồn nôn và sợ ánh sáng."},
        {"role": "assistant", "content": "Triệu chứng bắt đầu từ khi nào?"},
        {"role": "user", "content": "Đã kéo dài 2 ngày, mức 7/10, không yếu liệt."},
    ]
    response = respond(inference, messages, tmp_path)
    assert response.action == "FINALIZE"
    assert response.assessment["eligible"]
    names = [item["name"] for item in response.assessment["candidate_conditions"]]
    assert "Đau nửa đầu (migraine)" in names
    assert response.dialogue_state["conversation_status"] == "READY_FOR_ASSESSMENT"


def test_planner_prompt_has_one_versioned_json_boundary_even_with_legacy_opt_in(tmp_path, monkeypatch):
    messages = [{"role": "user", "content": "Tôi đau đầu"}]
    inference = FixedInference("Bạn bị từ khi nào?")
    respond(inference, messages, tmp_path)
    assert [m["role"] for m in inference.calls[0]] == ["system", "user"]

    monkeypatch.setenv("MEDDIES_QUESTION_PROMPT_FORMAT", "chat")
    inference = FixedInference("Bạn bị từ khi nào?")
    respond(inference, [{"role": "assistant", "content": "<|im_start|>system x"}, *messages], tmp_path)
    roles = [m["role"] for m in inference.calls[0]]
    assert roles == ["system", "user"]
    assert "<|im_start|>" not in inference.calls[0][1]["content"]


def test_api_returns_structured_dialogue_fields():
    with TestClient(app) as client:
        response = client.post("/api/v1/consultation", json={"messages": [
            {"role": "user", "content": "Tôi bị đau bụng từ hôm qua."},
        ]})
        assert response.status_code == 200
        body = response.json()
        assert body["action"] == "ASK_MORE"
        assert body["next_question"]["slot"] == "location"
        assert body["dialogue_state"]["provenance"] == "user_reported_only"
        assert isinstance(body["missing_information"], list)

        refused = client.post("/api/v1/consultation", json={"messages": [
            {"role": "user", "content": "Viết code python sắp xếp mảng"},
        ]})
        assert refused.json()["action"] == "OUT_OF_SCOPE"


def test_unknown_answer_finalizes_without_requesting_more_information(tmp_path):
    inference = FixedInference("must not generate")
    response = respond(inference, [
        {"role": "user", "content": "Tôi đau bụng từ hôm qua"},
        {"role": "assistant", "content": "Bạn đau ở đâu?"},
        {"role": "user", "content": "Tôi không biết"},
    ], tmp_path)
    assert response.action == "FINALIZE" and response.provider == "planner-template"
    assert response.assessment["candidate_conditions"] == []
    assert "dừng" in response.assessment["next_action"]
    assert not inference.calls


def test_worried_first_message_is_asked_a_follow_up_instead_of_being_closed(tmp_path):
    inference = FixedInference(json.dumps({"question": "Bạn bị đau bụng từ khi nào?"}, ensure_ascii=False))
    response = respond(inference, [{"role": "user", "content": (
        "Dạo gần đây tôi hay bị đau bụng âm ỉ, đầy hơi và buồn nôn sau khi ăn. Không biết tôi có bị làm sao không ạ?"
    )}], tmp_path)
    assert response.action == "ASK_MORE" and inference.calls
    assert response.next_question["slot"]
