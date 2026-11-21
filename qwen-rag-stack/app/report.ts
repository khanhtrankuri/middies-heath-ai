// Explicit .ts extension: node --experimental-strip-types runs these modules in tests.
import { CARE_LEVEL_LABEL, type ChatMessage, collectedFacts, type ConsultationResponse } from "./consultation.ts";

/**
 * One-screen summary the patient can show a clinician (VCare "context pack").
 * Only user-reported facts and clearly labelled system suggestions; never a diagnosis.
 */
export type ReportSection = { title: string; lines: string[] };
export type DoctorReport = { generatedAt: string; sections: ReportSection[]; footer: string };

function formatDate(now: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(now.getHours())}:${pad(now.getMinutes())} ${pad(now.getDate())}/${pad(now.getMonth() + 1)}/${now.getFullYear()}`;
}

export function buildDoctorReport(messages: ChatMessage[], result: ConsultationResponse | null, urgent: boolean, now = new Date()): DoctorReport {
  const userTurns = messages.filter((m) => m.role === "user" && !m.failed).map((m) => m.text.trim()).filter(Boolean);
  const sections: ReportSection[] = [];

  const reason = result?.dialogue_state?.chief_complaint ?? result?.patient_state.chief_complaint ?? userTurns[0];
  sections.push({ title: "Lý do tìm hiểu", lines: [reason ?? "Chưa ghi nhận"] });

  const facts = collectedFacts(result?.dialogue_state);
  const fallback = [
    result?.patient_state.duration && { label: "Thời gian", value: result.patient_state.duration },
    result?.patient_state.severity && { label: "Mức độ", value: result.patient_state.severity },
  ].filter((item): item is { label: string; value: string } => Boolean(item));
  const rows = facts.length ? facts : fallback;
  sections.push({ title: "Thông tin người dùng cung cấp", lines: rows.length ? rows.map((r) => `${r.label}: ${r.value}`) : ["Chưa đủ thông tin"] });

  const flags = result?.emergency_flags ?? [];
  sections.push({
    title: "Dấu hiệu cần cấp cứu",
    lines: urgent || result?.action === "EMERGENCY"
      ? [`Đã ghi nhận dấu hiệu cần xử trí khẩn${flags.length ? `: ${flags.join(", ")}` : ""}. Khuyến cáo gọi 115 hoặc đến cơ sở cấp cứu.`]
      : [result ? "Chưa ghi nhận qua mô tả" : "Chưa được đánh giá"],
  });

  const assessment = result?.action === "FINALIZE" && result.assessment?.eligible ? result.assessment : null;
  if (assessment?.candidate_conditions.length) {
    sections.push({
      title: "Khả năng liên quan do hệ thống gợi ý (không phải chẩn đoán)",
      lines: assessment.candidate_conditions.map((c) => `${c.name} — ${CARE_LEVEL_LABEL[c.care_level]}${c.supporting_evidence.length ? ` (dựa trên: ${c.supporting_evidence.join("; ")})` : ""}`),
    });
  }
  if (assessment?.next_action) sections.push({ title: "Bước tiếp theo được gợi ý", lines: [assessment.next_action] });

  const missing = result?.action === "ASK_MORE" ? result.missing_information ?? [] : assessment?.missing_information ?? [];
  if (missing.length) sections.push({ title: "Thông tin còn thiếu", lines: missing });

  if (result?.citations.length) {
    sections.push({ title: "Nguồn tham khảo đã dùng", lines: result.citations.map((c) => `[${c.citation_id}] ${c.title ?? "Tài liệu tham khảo"}${c.organization ? ` · ${c.organization}` : ""}`) });
  }

  if (userTurns.length) sections.push({ title: "Nguyên văn mô tả của người dùng", lines: userTurns.slice(0, 12) });

  return {
    generatedAt: formatDate(now),
    sections,
    footer: "Tạo bởi MedAI — nguyên mẫu nghiên cứu, chưa được chứng nhận sử dụng lâm sàng. Nội dung chỉ để tham khảo khi trao đổi với nhân viên y tế, không thay thế khám và chẩn đoán.",
  };
}

export function reportToText(report: DoctorReport): string {
  const body = report.sections.map((s) => `${s.title.toUpperCase()}\n${s.lines.map((l) => `- ${l}`).join("\n")}`).join("\n\n");
  return `TÓM TẮT TRIỆU CHỨNG — MedAI\nThời điểm: ${report.generatedAt}\n\n${body}\n\n${report.footer}`;
}
