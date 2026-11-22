"use client";

import { ArrowDown, ArrowUp, Check, ChevronLeft, ChevronRight, ClipboardList, Copy, HeartPulse, History, Info, Loader2, MessageSquare, Monitor, Moon, Phone, Plus, RotateCcw, Square, Stethoscope, Sun } from "lucide-react";
import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { AssessmentCard, EmergencyCard, Sources, Tag } from "./_components/cards";
import { HistoryPane, RecordPane, ReportDialog } from "./_components/panes";
import { Welcome } from "./_components/welcome";
import { ChatMessage, collectedFacts, CONVERSATION_STORAGE_KEY, ConsultationResponse, consultationError, localEmergencyKind, MAX_HISTORY_MESSAGES, MAX_MESSAGE_LENGTH, modelLabel, quickReplies, restoreConversation } from "./consultation";
import { buildDoctorReport, type DoctorReport, reportToText } from "./report";
import { lastResult, newSessionId, parseSessions, serializeSessions, SESSIONS_STORAGE_KEY, type StoredSession, upsertSession } from "./sessions";

type Message = ChatMessage;
type ReadyResponse = { api: boolean; model: boolean; rag: boolean; model_identity?: ConsultationResponse["model_identity"] };
type MobileView = "history" | "chat" | "record";
type Layout = { history: boolean; record: boolean };

const API_URL = (process.env.NEXT_PUBLIC_MEDDIES_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const LAYOUT_STORAGE_KEY = "meddies.layout.v1";
const THEME_STORAGE_KEY = "meddies.theme.v1";
const firstPrompts = ["Tôi bị đau đầu và hơi chóng mặt", "Tôi ho, đau họng và sốt nhẹ", "Tôi đau bụng sau khi ăn"];
const COMPOSER_MAX_HEIGHT = 200;
type Theme = "system" | "light" | "dark";
const THEMES: Record<Theme, { next: Theme; label: string; icon: typeof Sun }> = {
  system: { next: "light", label: "Theo hệ thống", icon: Monitor },
  light: { next: "dark", label: "Sáng", icon: Sun },
  dark: { next: "system", label: "Tối", icon: Moon },
};
const initialMessage: Message = {
  id: 1,
  role: "assistant",
  text: "Chào bạn, mình là MedAI — trợ lý hỗ trợ sàng lọc sức khỏe ban đầu. Hôm nay bạn đang gặp triệu chứng gì?",
};
const STEPS = [
  { label: "Mô tả triệu chứng", hint: "Bạn đang cảm thấy thế nào?" },
  { label: "Câu hỏi bổ sung", hint: "Thời gian và mức độ" },
  { label: "Gợi ý tham khảo", hint: "Khả năng và bước tiếp theo" },
];
const MOBILE_TABS: { id: MobileView; label: string; icon: typeof History }[] = [
  { id: "history", label: "Lịch sử", icon: History },
  { id: "chat", label: "Tư vấn", icon: MessageSquare },
  { id: "record", label: "Hồ sơ", icon: ClipboardList },
];

/** Same mapping as the live response handler in submit(), used when a stored session is reopened. */
function stageOf(urgent: boolean, result: ConsultationResponse | null): "symptom" | "followup" | "result" {
  if (urgent) return "result";
  if (!result || result.action === "OUT_OF_SCOPE") return "symptom";
  return result.action === "ASK_MORE" ? "followup" : "result";
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([initialMessage]);
  const [input, setInput] = useState("");
  const [stage, setStage] = useState<"symptom" | "followup" | "result">("symptom");
  const [urgent, setUrgent] = useState(false);
  const [selfHarm, setSelfHarm] = useState(false);
  const [result, setResult] = useState<ConsultationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [modelReady, setModelReady] = useState<boolean | null>(null);
  const [modelIdentity, setModelIdentity] = useState<ConsultationResponse["model_identity"]>();
  const [ragReady, setRagReady] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [failedMessage, setFailedMessage] = useState<Message | null>(null);
  const [sessions, setSessions] = useState<StoredSession[]>([]);
  const [activeId, setActiveId] = useState("");
  const [createdAt, setCreatedAt] = useState(0);
  const [storageReady, setStorageReady] = useState(false);
  const [now, setNow] = useState(0);
  const [layout, setLayout] = useState<Layout>({ history: true, record: true });
  const [mobileView, setMobileView] = useState<MobileView>("chat");
  const [report, setReport] = useState<DoctorReport | null>(null);
  const [theme, setTheme] = useState<Theme>("system");
  const [awayFromEnd, setAwayFromEnd] = useState(false);
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const nextMessageId = useRef(2);
  const transcript = useRef<HTMLDivElement | null>(null);
  const activeRequest = useRef<AbortController | null>(null);
  const persistPending = useRef(false);
  const transcriptEnd = useRef<HTMLDivElement | null>(null);
  const composer = useRef<HTMLTextAreaElement | null>(null);

  function loadConversation(next: Message[], nextUrgent: boolean) {
    const last = lastResult(next);
    setMessages(next); setResult(last); setUrgent(nextUrgent); setSelfHarm(false);
    setStage(stageOf(nextUrgent, last));
    nextMessageId.current = Math.max(...next.map((m) => m.id)) + 1;
  }

  useEffect(() => {
    // Browser storage is read only after hydration; server rendering never touches it.
    function restore() {
      const time = Date.now();
      let stored: StoredSession[] = [];
      try {
        stored = parseSessions(window.localStorage.getItem(SESSIONS_STORAGE_KEY), time);
        // One-time move of the previous tab-only snapshot into the session list.
        const legacy = restoreConversation(window.sessionStorage.getItem(CONVERSATION_STORAGE_KEY), time);
        if (legacy) {
          stored = upsertSession(stored, { id: newSessionId(), createdAt: legacy.savedAt, updatedAt: legacy.savedAt, urgent: legacy.urgent, messages: legacy.messages });
          window.sessionStorage.removeItem(CONVERSATION_STORAGE_KEY);
        }
        const savedLayout = JSON.parse(window.localStorage.getItem(LAYOUT_STORAGE_KEY) ?? "null") as Partial<Layout> | null;
        if (savedLayout) setLayout({ history: savedLayout.history !== false, record: savedLayout.record !== false });
        const savedTheme = window.localStorage.getItem(THEME_STORAGE_KEY);
        if (savedTheme === "light" || savedTheme === "dark") setTheme(savedTheme);
      } catch { /* Storage may be disabled; the in-memory conversation still works. */ }
      setSessions(stored);
      const latest = stored[0];
      if (latest) { setActiveId(latest.id); setCreatedAt(latest.createdAt); loadConversation(latest.messages, latest.urgent); }
      else { setActiveId(newSessionId()); setCreatedAt(time); }
      setNow(time);
      setStorageReady(true);
    }
    restore();
    const tick = window.setInterval(() => setNow(Date.now()), 60000);
    return () => window.clearInterval(tick);
  }, []);

  useEffect(() => {
    if (!storageReady || loading || !persistPending.current) return;
    persistPending.current = false;
    const time = Date.now();
    const successful = messages.filter((m) => !m.failed);
    setSessions((current) => {
      const next = upsertSession(current, { id: activeId, createdAt: createdAt || time, updatedAt: time, urgent, messages: successful });
      try { window.localStorage.setItem(SESSIONS_STORAGE_KEY, serializeSessions(next)); } catch { /* Quota/private mode: keep in memory. */ }
      return next;
    });
    setNow(time);
  }, [messages, urgent, loading, storageReady, activeId, createdAt]);

  useEffect(() => {
    if (!storageReady) return;
    try { window.localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(layout)); } catch { /* ignore */ }
  }, [layout, storageReady]);

  useEffect(() => {
    let controller: AbortController;
    let disposed = false;
    async function checkReadiness() {
      controller?.abort();
      controller = new AbortController();
      const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(8000)]);
      await fetch(`${API_URL}/ready`, { signal })
        .then(async (response) => {
          if (!response.ok) throw new Error("Backend health check failed");
          const readiness = (await response.json()) as ReadyResponse;
          if (disposed) return;
          setApiOnline(readiness.api);
          setModelReady(readiness.model);
          setModelIdentity(readiness.model_identity);
          setRagReady(readiness.rag);
        })
        .catch((cause: unknown) => {
          if (disposed || (cause instanceof DOMException && cause.name === "AbortError")) return;
          setApiOnline(false);
          setModelReady(false);
          setRagReady(false);
        });
    }
    void checkReadiness();
    const interval = window.setInterval(() => void checkReadiness(), 30000);
    return () => { disposed = true; controller?.abort(); window.clearInterval(interval); activeRequest.current?.abort(); activeRequest.current = null; };
  }, []);

  useEffect(() => {
    // A fresh chat shows the welcome screen from its top; otherwise follow the newest turn.
    if (!messages.some((item) => item.role === "user")) { transcript.current?.scrollTo({ top: 0 }); return; }
    transcriptEnd.current?.scrollIntoView({ block: "nearest" });
  }, [messages, loading, error]);

  useEffect(() => {
    // Keep the composer sized to its content, up to a cap where it starts scrolling.
    const box = composer.current;
    if (!box) return;
    box.style.height = "auto";
    box.style.height = `${Math.min(box.scrollHeight, COMPOSER_MAX_HEIGHT)}px`;
  }, [input]);

  function changeTheme() {
    const next = THEMES[theme].next;
    setTheme(next);
    if (next === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = next;
    try {
      if (next === "system") window.localStorage.removeItem(THEME_STORAGE_KEY);
      else window.localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch { /* ignore */ }
  }

  function onTranscriptScroll() {
    const box = transcript.current;
    if (box) setAwayFromEnd(box.scrollHeight - box.scrollTop - box.clientHeight > 240);
  }

  async function copyMessage(message: Message) {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopiedId(message.id);
      window.setTimeout(() => setCopiedId((current) => (current === message.id ? null : current)), 2000);
    } catch { /* Clipboard blocked: nothing to undo. */ }
  }

  const progress = stage === "symptom" ? 1 : stage === "followup" ? 2 : 3;
  const fresh = !messages.some((item) => item.role === "user");
  // A fresh chat shows the welcome starters; later "symptom" turns (out of scope) fall back to chips.
  const quickPrompts = stage === "symptom" ? (fresh ? [] : firstPrompts) : quickReplies(result);
  const ThemeIcon = THEMES[theme].icon;
  const summary = {
    symptom: result?.patient_state.chief_complaint ?? messages.find((item) => item.role === "user" && !item.failed)?.text ?? "Chưa ghi nhận",
    duration: result?.patient_state.duration ?? "Đang thu thập",
    severity: result?.patient_state.severity ?? "Chưa ghi nhận",
  };
  const facts = collectedFacts(result?.dialogue_state);
  const missing = result?.action === "ASK_MORE" ? result.missing_information ?? [] : [];
  const historyFull = messages.filter((item) => !item.failed).length >= MAX_HISTORY_MESSAGES;
  const stub = result?.provider === "stub" || result?.model_identity?.provider === "StubProvider" || modelIdentity?.provider === "StubProvider";
  const reportText = useMemo(() => (report ? reportToText(report) : ""), [report]);
  const status = apiOnline === null
    ? { tone: "neutral" as const, text: "Đang kiểm tra kết nối" }
    : !apiOnline ? { tone: "danger" as const, text: "Chưa kết nối dịch vụ" }
      : !modelReady ? { tone: "warning" as const, text: "Trợ lý chưa sẵn sàng" }
        : ragReady ? { tone: "success" as const, text: "Sẵn sàng · có nguồn tham khảo" }
          : { tone: "warning" as const, text: "Sẵn sàng · chưa có nguồn tham khảo" };

  function addExchange(userText: string, assistantText: string) {
    const id = nextMessageId.current;
    nextMessageId.current += 2;
    persistPending.current = true;
    setMessages((current) => [...current, { id, role: "user", text: userText }, { id: id + 1, role: "assistant", text: assistantText }]);
  }

  async function callConsultation(nextUserMessage: string, signal: AbortSignal) {
    const conversation = [
      ...messages.filter((item) => !item.failed).map((item) => ({ role: item.role, content: item.text })),
      { role: "user" as const, content: nextUserMessage },
    ];
    const response = await fetch(`${API_URL}/api/v1/consultation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: conversation }),
      signal,
    });
    if (!response.ok) throw new Error(consultationError(response.status));
    return (await response.json()) as ConsultationResponse;
  }

  async function submit(text: string, retryId?: number) {
    const clean = text.trim();
    if (!clean || activeRequest.current) return;
    if (clean.length > MAX_MESSAGE_LENGTH) { setError(`Tin nhắn tối đa ${MAX_MESSAGE_LENGTH} ký tự.`); return; }
    setError(null);
    setFailedMessage(null);
    setInput("");
    setMobileView("chat");

    // Always warn in the browser first, even when the backend is unreachable.
    const emergencyKind = localEmergencyKind(clean);
    if (emergencyKind) {
      addExchange(clean, emergencyKind === "self_harm"
        ? "Cảm ơn bạn đã chia sẻ điều này. Bạn không phải đối mặt với cảm giác này một mình. Nếu bạn đang nghĩ đến việc làm hại bản thân hoặc không chắc mình an toàn lúc này, hãy gọi 115 hoặc đến cơ sở cấp cứu gần nhất ngay. Hãy liên hệ một người bạn tin tưởng và nhờ họ ở cạnh bạn."
        : "Triệu chứng bạn mô tả có thể cần được đánh giá khẩn cấp. Hãy gọi 115 hoặc đến cơ sở cấp cứu gần nhất ngay; không nên chờ tư vấn trực tuyến.");
      setUrgent(true);
      setSelfHarm(emergencyKind === "self_harm");
      setResult(null);
      setStage("result");
      return;
    }

    if (historyFull) { setInput(clean); setError("Phiên tư vấn đã đạt giới hạn. Hãy bắt đầu cuộc trò chuyện mới."); return; }
    const controller = new AbortController();
    activeRequest.current = controller;
    const timeout = window.setTimeout(() => controller.abort("timeout"), 90000);
    const id = retryId ?? nextMessageId.current++;
    setMessages((current) => retryId
      ? current.map((item) => item.id === retryId ? { ...item, failed: false } : item)
      : [...current, { id, role: "user", text: clean }]);
    setLoading(true);
    try {
      const data = await callConsultation(clean, controller.signal);
      if (activeRequest.current !== controller) return;
      const assistantId = nextMessageId.current++;
      persistPending.current = true;
      setMessages((current) => [...current, { id: assistantId, role: "assistant", text: data.reply, result: data }]);
      setResult(data);
      if (data.action === "ASK_MORE") {
        setUrgent(false);
        setStage("followup");
      } else if (data.action === "OUT_OF_SCOPE") {
        setUrgent(false);
      } else {
        setUrgent(data.action === "EMERGENCY");
        setSelfHarm(false);
        setStage("result");
      }
      setApiOnline(true);
      if (data.model_identity) { setModelReady(data.model_identity.loaded === true); setModelIdentity(data.model_identity); }
    } catch (cause: unknown) {
      if (activeRequest.current !== controller) return;
      const failed: Message = { id, role: "user", text: clean, failed: true };
      setMessages((current) => current.map((item) => item.id === id ? failed : item));
      setFailedMessage(failed);
      setError(controller.signal.reason === "user" ? "Đã dừng phản hồi. Bạn có thể gửi lại khi cần." : controller.signal.aborted ? "Phản hồi lâu hơn dự kiến. Bạn có thể thử gửi lại." : cause instanceof TypeError ? "Không thể kết nối dịch vụ tư vấn. Kiểm tra kết nối rồi thử lại." : cause instanceof Error ? cause.message : "Đã xảy ra lỗi. Vui lòng thử lại.");
    } finally {
      window.clearTimeout(timeout);
      if (activeRequest.current === controller) { activeRequest.current = null; setLoading(false); composer.current?.focus(); }
    }
  }

  function handleSubmit(event: FormEvent) { event.preventDefault(); void submit(input); }

  /** User-initiated stop: the pending message is kept as "not sent" so it can be retried. */
  function stopRequest() { activeRequest.current?.abort("user"); }

  function cancelRequest() {
    activeRequest.current?.abort();
    activeRequest.current = null;
    setLoading(false); setError(null); setFailedMessage(null); setInput("");
  }

  function resetChat() {
    cancelRequest();
    const id = nextMessageId.current++;
    setMessages([{ ...initialMessage, id }]);
    setStage("symptom"); setUrgent(false); setSelfHarm(false); setResult(null);
    setActiveId(newSessionId()); setCreatedAt(Date.now());
    setMobileView("chat");
    composer.current?.focus();
  }

  function selectSession(session: StoredSession) {
    if (session.id === activeId) { setMobileView("chat"); return; }
    cancelRequest();
    setActiveId(session.id); setCreatedAt(session.createdAt);
    loadConversation(session.messages, session.urgent);
    setMobileView("chat");
  }

  function writeSessions(next: StoredSession[]) {
    setSessions(next);
    try {
      if (next.length) window.localStorage.setItem(SESSIONS_STORAGE_KEY, serializeSessions(next));
      else window.localStorage.removeItem(SESSIONS_STORAGE_KEY);
    } catch { /* ignore */ }
  }

  function deleteSession(id: string) {
    writeSessions(sessions.filter((s) => s.id !== id));
    if (id === activeId) resetChat();
  }

  function clearAll() { writeSessions([]); resetChat(); }

  function openReport() { setReport(buildDoctorReport(messages, result, urgent)); }

  return (
    <div className="app">
      <a className="skip-link" href="#health-message">Tới ô nhập triệu chứng</a>
      <header className="topbar">
        <a className="brand" href="#top" aria-label="MedAI — trang chủ">
          <span className="brand-mark"><HeartPulse size={18} aria-hidden="true" /></span>
          <span className="brand-name">MedAI</span>
        </a>
        <span className="topbar-status" role="status"><Tag tone={status.tone}>{status.text}</Tag></span>
        <span className="topbar-spacer" />
        <button type="button" className="btn btn-ghost topbar-new" onClick={resetChat} title="Cuộc trò chuyện mới"><Plus size={16} aria-hidden="true" /><span className="topbar-new-label">Cuộc trò chuyện mới</span></button>
        <button type="button" className="btn btn-ghost btn-icon" onClick={changeTheme} title={`Giao diện: ${THEMES[theme].label}`}>
          <ThemeIcon size={18} aria-hidden="true" /><span className="sr-only">Giao diện: {THEMES[theme].label}. Bấm để đổi sang {THEMES[THEMES[theme].next].label}</span>
        </button>
        <a className="btn btn-danger-outline" href="tel:115"><Phone size={16} aria-hidden="true" /> Cấp cứu 115</a>
      </header>

      <p className="notice" role="note"><Info size={15} aria-hidden="true" /><span><strong>Nguyên mẫu nghiên cứu:</strong> chưa được chứng nhận sử dụng lâm sàng. MedAI chỉ cung cấp thông tin tham khảo, không thay thế bác sĩ.</span></p>

      <main className="workspace" id="top" data-history={layout.history} data-record={layout.record}>
        <section className="pane pane-history" aria-label="Lịch sử trò chuyện" data-mobile-active={mobileView === "history"} data-collapsed={!layout.history}>
          <div className="pane-header">
            {layout.history && <h2 className="pane-title">Cuộc trò chuyện</h2>}
            <div className="pane-tools">
              {layout.history && <button type="button" className="btn btn-ghost btn-icon" onClick={resetChat} title="Cuộc trò chuyện mới"><Plus size={18} aria-hidden="true" /><span className="sr-only">Cuộc trò chuyện mới</span></button>}
              <button type="button" className="btn btn-ghost btn-icon desktop-only" onClick={() => setLayout((l) => ({ ...l, history: !l.history }))} aria-expanded={layout.history} aria-controls="history-body" title={layout.history ? "Thu gọn lịch sử" : "Mở lịch sử"}>
                {layout.history ? <ChevronLeft size={18} aria-hidden="true" /> : <ChevronRight size={18} aria-hidden="true" />}
                <span className="sr-only">{layout.history ? "Thu gọn lịch sử" : "Mở lịch sử"}</span>
              </button>
            </div>
          </div>
          <div className="pane-body" id="history-body">
            {layout.history || mobileView === "history"
              ? <HistoryPane sessions={sessions} activeId={activeId} now={now} onSelect={selectSession} onDelete={deleteSession} onClearAll={clearAll} />
              : <button type="button" className="rail-label" onClick={() => setLayout((l) => ({ ...l, history: true }))}><History size={18} aria-hidden="true" /><span>Lịch sử</span></button>}
          </div>
        </section>

        <section className="pane pane-chat" aria-label="Hội thoại tư vấn sức khỏe" data-mobile-active={mobileView === "chat"}>
          <div className="chat-header">
            <div className="assistant-id">
              <span className="avatar"><Stethoscope size={18} aria-hidden="true" /></span>
              <div><h1 className="chat-title">Trợ lý sức khỏe MedAI</h1><p className="chat-sub">{modelLabel(modelIdentity)}</p></div>
            </div>
            <ol className="stepper" aria-label="Tiến trình tư vấn">
              {STEPS.map((step, index) => {
                const state = progress > index + 1 ? "done" : progress === index + 1 ? "current" : "todo";
                return (
                  <li key={step.label} className="step" data-state={state} aria-current={state === "current" ? "step" : undefined} title={step.hint}>
                    <span className="step-dot">{state === "done" ? <Check size={12} aria-hidden="true" /> : index + 1}</span>
                    <span className="step-label">{step.label}</span>
                  </li>
                );
              })}
            </ol>
          </div>

          <div className="messages" ref={transcript} onScroll={onTranscriptScroll} aria-live="polite" aria-busy={loading}>
            {stub && <p className="callout" data-tone="warning">Chế độ kiểm thử: đang dùng phản hồi mẫu, chưa sử dụng mô hình AI tư vấn thật.</p>}
            {fresh && <Welcome disabled={loading} onStart={(prompt) => void submit(prompt)} />}
            {!fresh && messages.map((message) => (
              <div key={message.id} className="turn">
                <div className="message-row" data-role={message.role} data-failed={message.failed ? "true" : undefined}>
                  {message.role === "assistant" && <span className="avatar avatar-sm"><Stethoscope size={14} aria-hidden="true" /></span>}
                  <div className="bubble-wrap">
                    <div className="bubble">
                      {message.text}
                      {message.failed && <small className="bubble-note">Chưa gửi thành công</small>}
                      {message.result?.action === "ASK_MORE" && message.result.next_question?.slot_label && <small className="bubble-note">Vì sao hỏi: cần làm rõ {message.result.next_question.slot_label}.</small>}
                    </div>
                    {message.role === "assistant" && message.result && (
                      <button type="button" className="msg-action" onClick={() => void copyMessage(message)}>
                        {copiedId === message.id ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                        <span aria-live="polite">{copiedId === message.id ? "Đã sao chép" : "Sao chép"}</span>
                      </button>
                    )}
                  </div>
                </div>
                {message.result && <AssessmentCard result={message.result} />}
                {message.result && <Sources result={message.result} />}
              </div>
            ))}
            {loading && (
              <div className="message-row" data-role="assistant">
                <span className="avatar avatar-sm"><Stethoscope size={14} aria-hidden="true" /></span>
                <div className="bubble typing"><Loader2 size={15} className="spin" aria-hidden="true" /> Đang tổng hợp thông tin…</div>
              </div>
            )}

            {urgent && <EmergencyCard flags={result?.emergency_flags} selfHarm={selfHarm} />}

            {error && (
              <div className="callout request-error" data-tone="danger" role="alert">
                <p>{error}</p>
                {failedMessage && <button type="button" className="btn btn-sm" disabled={loading} onClick={() => void submit(failedMessage.text, failedMessage.id)}><RotateCcw size={14} aria-hidden="true" /> Thử gửi lại</button>}
              </div>
            )}
            {historyFull && <p className="callout" data-tone="warning">Phiên tư vấn đã đạt giới hạn. Chọn “Cuộc trò chuyện mới” để tiếp tục.</p>}

            {quickPrompts.length > 0 && !urgent && !historyFull && !failedMessage && (
              <div className="quick">
                <p className="eyebrow">{stage === "symptom" ? "Bắt đầu nhanh" : "Gợi ý trả lời"}</p>
                <div className="chips">{quickPrompts.map((prompt) => <button type="button" className="chip" disabled={loading} key={prompt} onClick={() => void submit(prompt)}>{prompt}</button>)}</div>
              </div>
            )}
            {result?.action === "ASK_MORE" && !urgent && !failedMessage && (
              <div className="chips"><button type="button" className="chip chip-muted" disabled={loading || historyFull} onClick={() => void submit("Tôi không biết và muốn dừng lại.")}>Không đủ thông tin · Dừng hỏi bệnh</button></div>
            )}
            <div ref={transcriptEnd} />
          </div>

          {awayFromEnd && !fresh && (
            <button type="button" className="btn btn-sm to-latest" onClick={() => transcriptEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" })}>
              <ArrowDown size={14} aria-hidden="true" /> Tin mới nhất
            </button>
          )}

          <form className="composer" onSubmit={handleSubmit}>
            <label htmlFor="health-message" className="sr-only">Nhập triệu chứng</label>
            <textarea ref={composer} id="health-message" value={input} readOnly={loading} maxLength={MAX_MESSAGE_LENGTH} rows={2}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Escape" && loading) { event.preventDefault(); stopRequest(); return; }
                if (event.key !== "Enter" || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey) return;
                event.preventDefault();
                if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229 || event.repeat) return;
                void submit(input);
              }}
              placeholder="Mô tả triệu chứng hoặc đặt câu hỏi sức khỏe…" aria-describedby="composer-help" />
            {loading
              ? <button className="btn btn-send btn-stop" type="button" onClick={stopRequest} aria-label="Dừng phản hồi" title="Dừng phản hồi (Esc)"><Square size={14} fill="currentColor" aria-hidden="true" /></button>
              : <button className="btn btn-primary btn-send" disabled={!input.trim()} type="submit" aria-label="Gửi tin nhắn"><ArrowUp size={18} aria-hidden="true" /></button>}
            <p id="composer-help" className="composer-help"><span>{loading ? "Esc để dừng phản hồi" : "Enter để gửi · Shift + Enter xuống dòng"}</span><span>{input.length}/{MAX_MESSAGE_LENGTH}</span></p>
          </form>
        </section>

        <section className="pane pane-record" aria-label="Hồ sơ triệu chứng" data-mobile-active={mobileView === "record"} data-collapsed={!layout.record}>
          <div className="pane-header">
            <div className="pane-tools">
              <button type="button" className="btn btn-ghost btn-icon desktop-only" onClick={() => setLayout((l) => ({ ...l, record: !l.record }))} aria-expanded={layout.record} aria-controls="record-body" title={layout.record ? "Thu gọn hồ sơ" : "Mở hồ sơ"}>
                {layout.record ? <ChevronRight size={18} aria-hidden="true" /> : <ChevronLeft size={18} aria-hidden="true" />}
                <span className="sr-only">{layout.record ? "Thu gọn hồ sơ" : "Mở hồ sơ"}</span>
              </button>
            </div>
            {layout.record && <h2 className="pane-title">Hồ sơ triệu chứng</h2>}
          </div>
          <div className="pane-body" id="record-body">
            {layout.record || mobileView === "record"
              ? <RecordPane facts={facts} summary={summary} urgent={urgent} result={result} missing={missing} onReport={openReport} />
              : <button type="button" className="rail-label" onClick={() => setLayout((l) => ({ ...l, record: true }))}><ClipboardList size={18} aria-hidden="true" /><span>Hồ sơ</span>{urgent && <span className="rail-alert" aria-label="Có dấu hiệu khẩn cấp" />}</button>}
          </div>
        </section>
      </main>

      <nav className="mobile-tabs" aria-label="Chuyển khu vực">
        {MOBILE_TABS.map(({ id, label, icon: Icon }) => (
          <button key={id} type="button" aria-current={mobileView === id ? "page" : undefined} onClick={() => setMobileView(id)}>
            <Icon size={20} aria-hidden="true" />{label}
            {id === "record" && urgent && <span className="tab-alert" aria-label="Có dấu hiệu khẩn cấp" />}
          </button>
        ))}
      </nav>

      <ReportDialog report={report} text={reportText} onClose={() => setReport(null)} />
    </div>
  );
}
