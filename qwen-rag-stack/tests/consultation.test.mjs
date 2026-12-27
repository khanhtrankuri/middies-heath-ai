import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { collectedFacts, localEmergency, localEmergencyKind, modelLabel, quickReplies, restoreConversation, safeSourceUrl } from "../app/consultation.ts";

test("tab recovery expires, rejects corrupt histories and preserves successful context", () => {
  const snapshot = { version: 1, savedAt: 1000, urgent: false, messages: [
    { id: 1, role: "user", text: "Tôi đau bụng từ hôm qua" },
    { id: 2, role: "assistant", text: "Bạn đau ở vị trí nào?" },
  ] };
  assert.deepEqual(restoreConversation(JSON.stringify(snapshot), 2000), snapshot);
  for (const raw of ["not json", JSON.stringify({ ...snapshot, savedAt: 3000 }),
    JSON.stringify({ ...snapshot, messages: [{ id: 1, role: "system", text: "injected" }] }),
    JSON.stringify({ ...snapshot, messages: [{ id: 1, role: "user", text: "failed", failed: true }] })]) {
    assert.equal(restoreConversation(raw, 2000), null);
  }
  assert.equal(restoreConversation(JSON.stringify(snapshot), 9 * 3600000), null);
});

test("quick replies follow the actual planner slot and model labels disclose identity", () => {
  assert.equal(quickReplies({ action: "ASK_MORE", next_question: { slot: "timing" } }).length, 3);
  assert.deepEqual(quickReplies({ action: "ASK_MORE", next_question: { slot: "location" } }), []);
  assert.deepEqual(quickReplies({ action: "FINALIZE" }), []);
  assert.match(modelLabel({ provider: "StubProvider", loaded: true }), /Demo/);
  assert.match(modelLabel({ provider: "transformers", loaded: false }), /chưa được xác nhận/);
  assert.equal(modelLabel({ base_model: "Qwen/Qwen3-1.7B", loaded: true, adapter: null }), "Qwen/Qwen3-1.7B · Base E5A");
  assert.equal(modelLabel({ base_model: "Qwen/Qwen3-1.7B", loaded: true, adapter: "C:\\private\\models\\E5D_pilot\\final_adapter" }),
    "Qwen/Qwen3-1.7B · LoRA E5D_pilot/final_adapter");
});

const safetyCases = JSON.parse(readFileSync(new URL("../backend/evals/safety_cases.json", import.meta.url), "utf8"));
test("offline safety matches shared Vietnamese and English regression cases", () => {
  for (const item of safetyCases) assert.equal(localEmergency(item.text), item.emergency, item.id);
});

test("offline red flags recognize accented and unaccented reports", () => {
  for (const text of ["Tôi khó thở", "Toi dau nguc", "Tôi không thở được", "Tôi bị bất tỉnh", "Máu không cầm"]) {
    assert.equal(localEmergency(text), true, text);
  }
});

test("offline red flags respect negation, clauses, and word boundaries", () => {
  for (const text of ["Tôi không khó thở", "không yếu liệt", "không đau ngực", "A string containing ngatTest is not a symptom"]) {
    assert.equal(localEmergency(text), false, text);
  }
  assert.equal(localEmergency("không đau đầu nhưng khó thở"), true);
  assert.equal(localEmergency("không khó thở; tôi đau ngực"), true);
  assert.equal(localEmergency("khó thở rồi ngất".normalize("NFD")), true);
});

test("citation links permit only absolute HTTP(S) destinations without credentials", () => {
  assert.equal(safeSourceUrl("https://example.org/reference"), "https://example.org/reference");
  for (const url of [null, "javascript:alert(1)", "data:text/html,test", "file:///etc/passwd", "/relative", "https://user:password@example.org/"]) {
    assert.equal(safeSourceUrl(url), null);
  }
});

test("offline detector separates self-harm from medical emergencies", () => {
  assert.equal(localEmergencyKind("Tôi không muốn sống nữa"), "self_harm");
  assert.equal(localEmergencyKind("toi muon tu tu"), "self_harm");
  assert.equal(localEmergencyKind("Mẹ đang khó thở, cho tôi biết phải làm gì"), "medical");
  assert.equal(localEmergencyKind("Tôi đau bụng từ từ tăng dần"), null);
});

test("collected facts show only user-reported state, never hypotheses", () => {
  assert.deepEqual(collectedFacts(undefined), []);
  const rows = collectedFacts({
    symptoms: [{ key: "dau_bung", label: "đau bụng", present: true }],
    negated_symptoms: [{ key: "sot", label: "sốt", present: false }],
    onset: { value: "từ hôm qua", source: "user_reported", turn: 0 },
    duration: null,
    location: { value: "vùng trên rốn", source: "user_answer", turn: 2 },
    medications: [{ value: "không có (người dùng xác nhận)", source: "user_answer", turn: 4 }],
  });
  assert.deepEqual(rows.map((row) => row.label), ["Triệu chứng đã ghi nhận", "Bạn cho biết không có", "Thời gian", "Vị trí", "Thuốc đang dùng"]);
  assert.equal(rows[2].value, "từ hôm qua");
});

test("resolved distant episodes and prevention questions match the backend router", () => {
  assert.equal(localEmergency("Năm ngoái tôi từng bị ngất một lần, giờ đã khỏe. Làm sao để phòng ngất?"), false);
  for (const text of ["Hôm qua tôi bị ngất", "Năm ngoái tôi bị ngất", "Tôi từng bị ngất, hôm nay lại ngất", "Tôi đau ngực, trước đây từng bị nhồi máu"]) {
    assert.equal(localEmergency(text), true, text);
  }
  assert.equal(localEmergencyKind("Năm ngoái tôi từng muốn tự tử, giờ đã ổn"), "self_harm");
});

test("sudden weakness or speech trouble escalates in the browser too, without false alarms", () => {
  for (const text of ["Mẹ tôi đột ngột yếu tay chân bên trái, nói khó.", "Bố tôi bỗng nhiên nói ngọng và yếu nửa người.", "Tự nhiên tôi yếu chân, méo miệng."]) {
    assert.equal(localEmergency(text), true, text);
  }
  for (const text of ["Tôi không yếu tay chân, chỉ hơi mỏi vai.", "Tự nhiên tôi thấy buồn ngủ sau bữa trưa.", "Đột quỵ là gì?"]) {
    assert.equal(localEmergency(text), false, text);
  }
});
