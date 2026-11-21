import assert from "node:assert/strict";
import test from "node:test";
import { buildDoctorReport, reportToText } from "../app/report.ts";
import { MAX_SESSIONS, newSessionId, parseSessions, relativeTime, serializeSessions, SESSION_TTL_MS, sessionStatus, sessionTitle, upsertSession } from "../app/sessions.ts";

const HOUR = 3600000;
const turn = (id, role, text, result) => ({ id, role, text, ...(result ? { result } : {}) });
const session = (id, updatedAt, messages, urgent = false) => ({ id, createdAt: updatedAt - 1000, updatedAt, urgent, messages });
const askMore = { reply: "Bạn đau bao lâu rồi?", provider: "qwen", action: "ASK_MORE", grounding_status: "not_used", citations: [], patient_state: {}, missing_information: ["Thời gian"], disclaimer: "" };

test("stored sessions expire, drop malformed or injected entries and stay newest first", () => {
  const now = 10 * HOUR;
  const good = session("abc123", now - HOUR, [turn(1, "user", "Tôi đau đầu"), turn(2, "assistant", "Từ khi nào?")]);
  const newer = session("def456", now - 60000, [turn(1, "user", "Tôi ho")]);
  const raw = serializeSessions([good, newer,
    session("old999", now - SESSION_TTL_MS - 1, [turn(1, "user", "cũ")]),
    session("bad777", now, [turn(1, "system", "injected")]),
    session("BAD ID", now, [turn(1, "user", "x")]),
    session("fail11", now, [{ id: 1, role: "user", text: "lỗi", failed: true }]),
    session("future", now + HOUR, [turn(1, "user", "tương lai")]),
    { ...good }]);
  assert.deepEqual(parseSessions(raw, now).map((s) => s.id), ["def456", "abc123"]);
  for (const corrupt of [null, "", "not json", JSON.stringify({ version: 2, sessions: [good] }), JSON.stringify({ version: 1 })]) {
    assert.deepEqual(parseSessions(corrupt, now), []);
  }
});

test("upsert replaces by id, skips sessions without a user turn and caps the list", () => {
  const a = session("aaaaaa", 1000, [turn(1, "user", "A")]);
  const b = session("bbbbbb", 2000, [turn(1, "user", "B")]);
  assert.deepEqual(upsertSession([a], b).map((s) => s.id), ["bbbbbb", "aaaaaa"]);
  assert.deepEqual(upsertSession([a, b], { ...a, updatedAt: 3000 }).map((s) => s.id), ["aaaaaa", "bbbbbb"]);
  assert.deepEqual(upsertSession([a], session("cccccc", 4000, [turn(1, "assistant", "Xin chào")])).map((s) => s.id), ["aaaaaa"]);
  const many = Array.from({ length: MAX_SESSIONS + 5 }, (_, i) => session(`s${String(i).padStart(5, "0")}`, i + 1, [turn(1, "user", `#${i}`)]));
  const capped = many.reduce(upsertSession, []);
  assert.equal(capped.length, MAX_SESSIONS);
  assert.equal(capped[0].updatedAt, MAX_SESSIONS + 5);
});

test("titles, statuses and ids describe a session without leaking structure", () => {
  assert.equal(sessionTitle([turn(1, "assistant", "Chào bạn")]), "Cuộc trò chuyện mới");
  assert.equal(sessionTitle([turn(1, "assistant", "Chào"), turn(2, "user", "  Tôi   bị sốt  ")]), "Tôi bị sốt");
  assert.ok(sessionTitle([turn(1, "user", "a".repeat(100))]).endsWith("…"));
  assert.equal(sessionStatus({ urgent: true, messages: [turn(1, "user", "x")] }), "emergency");
  assert.equal(sessionStatus({ urgent: false, messages: [turn(1, "user", "x"), turn(2, "assistant", "?", askMore)] }), "collecting");
  assert.equal(sessionStatus({ urgent: false, messages: [turn(1, "user", "x"), turn(2, "assistant", "ok", { ...askMore, action: "FINALIZE" })] }), "result");
  assert.equal(sessionStatus({ urgent: false, messages: [turn(1, "assistant", "Chào")] }), "new");
  assert.match(newSessionId(() => 0.5, 1700000000000), /^[a-z0-9-]{6,64}$/);
  assert.equal(relativeTime(0, 30000), "Vừa xong");
  assert.equal(relativeTime(0, 5 * 60000), "5 phút trước");
  assert.equal(relativeTime(0, 3 * HOUR), "3 giờ trước");
});

test("doctor report keeps user facts apart from labelled suggestions and flags emergencies", () => {
  const finalize = {
    ...askMore, action: "FINALIZE", reply: "Gợi ý",
    dialogue_state: { chief_complaint: "đau đầu", symptoms: [{ key: "dizzy", label: "chóng mặt", present: true }], duration: { value: "2 ngày", source: "user_answer", turn: 2 } },
    assessment: { eligible: true, candidate_conditions: [{ name: "Đau đầu căng cơ", supporting_evidence: ["đau hai bên"], missing_evidence: [], explanation: "", care_level: "routine" }], observed_findings: [], missing_information: [], uncertainty: "", next_action: "Nghỉ ngơi, theo dõi", disclaimer: "" },
    citations: [{ citation_id: "1", title: "Đau đầu", organization: "MedlinePlus", source_id: null, source_url: null, publication_date: null, section: null, page: null, snippet: "" }],
  };
  const messages = [turn(1, "assistant", "Chào"), turn(2, "user", "Tôi đau đầu"), turn(3, "assistant", "Gợi ý", finalize)];
  const report = buildDoctorReport(messages, finalize, false, new Date(2026, 10, 21, 9, 5));
  const text = reportToText(report);
  assert.equal(report.generatedAt, "09:05 21/11/2026");
  assert.match(text, /Lý do tìm hiểu[\s\S]*đau đầu/i);
  assert.match(text, /Triệu chứng đã ghi nhận: chóng mặt/);
  assert.match(text, /Thời gian: 2 ngày/);
  assert.match(text, /không phải chẩn đoán[\s\S]*Đau đầu căng cơ — Theo dõi \/ khám khi cần/i);
  assert.match(text, /\[1\] Đau đầu · MedlinePlus/);
  assert.match(text, /Chưa ghi nhận qua mô tả/);
  assert.match(text, /chưa được chứng nhận sử dụng lâm sàng/);

  const urgentText = reportToText(buildDoctorReport([turn(1, "user", "Tôi đau ngực dữ dội")], null, true));
  assert.match(urgentText, /gọi 115/);
  assert.doesNotMatch(urgentText, /không phải chẩn đoán/i);
  assert.match(reportToText(buildDoctorReport([turn(1, "assistant", "Chào")], null, false)), /Chưa được đánh giá/);
});
