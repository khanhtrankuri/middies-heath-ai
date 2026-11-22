import { AlertTriangle, Check, ClipboardCopy, FileText, Info, Lock, MessagesSquare, Printer, Search, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { type ConsultationResponse, modelLabel } from "../consultation";
import type { DoctorReport } from "../report";
import { relativeTime, SESSION_STATUS_LABEL, sessionStatus, sessionTitle, type StoredSession } from "../sessions";
import { Tag } from "./cards";

/** Case- and diacritic-insensitive key so "dau dau" finds "đau đầu". */
function fold(text: string) {
  return text.normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/g, "d").replace(/Đ/g, "d").toLowerCase();
}

export function HistoryPane({ sessions, activeId, now, onSelect, onDelete, onClearAll }: {
  sessions: StoredSession[];
  activeId: string;
  now: number;
  onSelect: (session: StoredSession) => void;
  onDelete: (id: string) => void;
  onClearAll: () => void;
}) {
  const [confirming, setConfirming] = useState(false);
  const [query, setQuery] = useState("");
  const needle = fold(query.trim());
  const shown = sessions
    .map((session) => ({ session, title: sessionTitle(session.messages) }))
    .filter(({ session, title }) => !needle || fold(title).includes(needle) || session.messages.some((m) => m.role === "user" && fold(m.text).includes(needle)));
  return (
    <div className="history">
      {sessions.length > 3 && (
        <div className="history-search">
          <Search size={15} aria-hidden="true" />
          <label htmlFor="history-search" className="sr-only">Tìm cuộc trò chuyện</label>
          <input id="history-search" type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Tìm theo triệu chứng…" autoComplete="off" />
        </div>
      )}
      {sessions.length === 0 ? (
        <div className="empty">
          <MessagesSquare size={22} aria-hidden="true" />
          <p>Chưa có cuộc trò chuyện nào được lưu trên thiết bị này.</p>
          <p className="note">Các cuộc trò chuyện bạn bắt đầu sẽ xuất hiện tại đây.</p>
        </div>
      ) : shown.length === 0 ? (
        <p className="empty" role="status">Không tìm thấy cuộc trò chuyện phù hợp với “{query.trim()}”.</p>
      ) : (
        <ul className="session-list" aria-label="Cuộc trò chuyện gần đây">
          {shown.map(({ session, title }) => {
            const status = SESSION_STATUS_LABEL[sessionStatus(session)];
            const active = session.id === activeId;
            return (
              <li key={session.id} className="session" data-active={active}>
                <button type="button" className="session-open" onClick={() => onSelect(session)} aria-current={active ? "true" : undefined}>
                  <span className="session-title">{title}</span>
                  <span className="session-meta"><Tag tone={status.tone}>{status.label}</Tag><span>{relativeTime(session.updatedAt, now)}</span></span>
                </button>
                <button type="button" className="btn btn-ghost btn-icon session-delete" onClick={() => onDelete(session.id)} title="Xóa cuộc trò chuyện">
                  <Trash2 size={16} aria-hidden="true" /><span className="sr-only">Xóa cuộc trò chuyện: {title}</span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
      <div className="history-foot">
        <p className="privacy"><Lock size={15} aria-hidden="true" /> Chỉ lưu trên trình duyệt này, tự xóa sau 24 giờ. Không nhập họ tên, số điện thoại hay thông tin định danh.</p>
        {sessions.length > 0 && (confirming ? (
          <div className="confirm-row" role="group" aria-label="Xác nhận xóa tất cả">
            <span>Xóa tất cả {sessions.length} cuộc trò chuyện?</span>
            <button type="button" className="btn btn-danger btn-sm" onClick={() => { onClearAll(); setConfirming(false); }}>Xóa</button>
            <button type="button" className="btn btn-sm" onClick={() => setConfirming(false)}>Hủy</button>
          </div>
        ) : (
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setConfirming(true)}><Trash2 size={15} aria-hidden="true" /> Xóa lịch sử</button>
        ))}
      </div>
    </div>
  );
}

type Fact = { label: string; value: string };

export function RecordPane({ facts, summary, urgent, result, missing, onReport }: {
  facts: Fact[];
  summary: { symptom: string; duration: string; severity: string };
  urgent: boolean;
  result: ConsultationResponse | null;
  missing: string[];
  onReport: () => void;
}) {
  const rows: Fact[] = facts.length ? facts : [
    { label: "Mô tả ban đầu", value: summary.symptom },
    { label: "Thời gian", value: summary.duration },
    { label: "Mức độ triệu chứng", value: summary.severity },
  ];
  const hasUserInput = summary.symptom !== "Chưa ghi nhận";
  return (
    <div className="record">
      <section aria-labelledby="record-facts">
        <h3 id="record-facts" className="section-title">Thông tin đã thu thập</h3>
        <dl className="facts">
          {rows.map((row) => <div key={row.label} className="fact"><dt>{row.label}</dt><dd>{row.value}</dd></div>)}
          <div className="fact">
            <dt>Dấu hiệu khẩn cấp</dt>
            <dd>{urgent ? <Tag tone="danger">Cần xử trí ngay</Tag> : result ? <Tag tone="success">Chưa ghi nhận qua mô tả</Tag> : <Tag>Chưa được đánh giá</Tag>}</dd>
          </div>
        </dl>
        {facts.length > 0 && <p className="note">Chỉ hiển thị thông tin bạn đã cung cấp. Khả năng liên quan do hệ thống gợi ý nằm riêng trong khung trò chuyện.</p>}
      </section>

      {missing.length > 0 && (
        <section aria-labelledby="record-missing" className="block">
          <h3 id="record-missing" className="section-title">Thông tin còn thiếu</h3>
          <ul className="bullets">{missing.map((item) => <li key={item}>{item}</li>)}</ul>
        </section>
      )}

      <button type="button" className="btn btn-primary btn-block" onClick={onReport} disabled={!hasUserInput}>
        <FileText size={16} aria-hidden="true" /> Tóm tắt cho bác sĩ
      </button>
      {!hasUserInput && <p className="note center">Mô tả triệu chứng để tạo bản tóm tắt mang theo khi đi khám.</p>}

      <section aria-labelledby="record-redflags" className="block redflags">
        <h3 id="record-redflags" className="section-title"><AlertTriangle size={15} aria-hidden="true" /> Gọi 115 ngay nếu có</h3>
        <ul className="bullets">
          <li>Khó thở, đau hoặc tức ngực</li>
          <li>Ngất, co giật, lơ mơ khó đánh thức</li>
          <li>Yếu liệt một bên, méo miệng, nói khó đột ngột</li>
          <li>Chảy máu nhiều không cầm</li>
        </ul>
      </section>

      {result?.limitations && result.limitations.length > 0 && (
        <section aria-labelledby="record-limits" className="block">
          <h3 id="record-limits" className="section-title"><Info size={15} aria-hidden="true" /> Giới hạn của kết quả</h3>
          <ul className="bullets">{result.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
        </section>
      )}

      {result && (
        <details className="block research">
          <summary className="section-title">Trạng thái kỹ thuật</summary>
          <dl className="facts compact">
            <div className="fact"><dt>Hành động</dt><dd>{result.action}</dd></div>
            <div className="fact"><dt>Nhà cung cấp</dt><dd>{result.provider}</dd></div>
            <div className="fact"><dt>Mô hình</dt><dd>{modelLabel(result.model_identity)}</dd></div>
            {result.question_source === "template" && <div className="fact"><dt>Câu hỏi</dt><dd>Planner Template</dd></div>}
          </dl>
          {result.model_validation && !result.model_validation.accepted && (
            <p className="note">Đã dùng câu hỏi Planner vì đầu ra mô hình không đạt kiểm tra: {result.model_validation.rejection_reasons.join(", ")}.</p>
          )}
        </details>
      )}
    </div>
  );
}

export function ReportDialog({ report, text, onClose }: { report: DoctorReport | null; text: string; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement | null>(null);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (report && !dialog.open) dialog.showModal();
    if (!report && dialog.open) dialog.close();
  }, [report]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch { setCopied(false); }
  }

  return (
    <dialog ref={ref} className="report-dialog" aria-labelledby="report-title" onClose={onClose} onCancel={onClose}>
      {report && (
        <article className="report">
          <header className="report-head">
            <div>
              <p className="eyebrow">MedAI · {report.generatedAt}</p>
              <h2 id="report-title">Tóm tắt triệu chứng</h2>
            </div>
            <button type="button" className="btn btn-ghost btn-icon no-print" onClick={onClose} title="Đóng"><X size={18} aria-hidden="true" /><span className="sr-only">Đóng</span></button>
          </header>
          {report.sections.map((section) => (
            <section key={section.title} className="report-section">
              <h3>{section.title}</h3>
              <ul>{section.lines.map((line, index) => <li key={`${index}-${line}`}>{line}</li>)}</ul>
            </section>
          ))}
          <p className="disclaimer">{report.footer}</p>
          <footer className="report-actions no-print">
            <button type="button" className="btn" onClick={() => void copy()} aria-live="polite">
              {copied ? <Check size={16} aria-hidden="true" /> : <ClipboardCopy size={16} aria-hidden="true" />} {copied ? "Đã sao chép" : "Sao chép"}
            </button>
            <button type="button" className="btn btn-primary" onClick={() => window.print()}><Printer size={16} aria-hidden="true" /> In / Lưu PDF</button>
          </footer>
        </article>
      )}
    </dialog>
  );
}
