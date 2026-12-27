export type Citation = {
  review_status?: "unreviewed" | "source_checked" | "clinician_reviewed";
  source_version?: string | null;
  citation_id: string;
  source_id: string | null;
  title: string | null;
  organization: string | null;
  source_url: string | null;
  publication_date: string | null;
  section: string | null;
  page: number | null;
  snippet: string;
};

type SlotValue = { value: string; source: "user_reported" | "user_answer"; turn: number } | null;
type SymptomMention = { key: string; label: string; present: boolean };

export type DialogueState = {
  provenance?: "user_reported_only";
  subject?: "self" | "other";
  chief_complaint?: string | null;
  profile?: string;
  symptoms?: SymptomMention[];
  negated_symptoms?: SymptomMention[];
  onset?: SlotValue;
  duration?: SlotValue;
  location?: SlotValue;
  severity?: SlotValue;
  character?: SlotValue;
  relevant_history?: NonNullable<SlotValue>[];
  medications?: NonNullable<SlotValue>[];
  allergies?: NonNullable<SlotValue>[];
  conversation_status?: "COLLECTING" | "READY_FOR_ASSESSMENT" | "EMERGENCY" | "OUT_OF_SCOPE" | "INFORMATION_REQUEST";
};

export type NextQuestion = {
  should_ask: boolean;
  slot: string | null;
  slot_label: string | null;
  text: string | null;
  strategy: string;
  reason: string;
};

export type CandidateCondition = {
  name: string;
  supporting_evidence: string[];
  missing_evidence: string[];
  explanation: string;
  care_level: "routine" | "soon" | "urgent";
};

export type Assessment = {
  eligible: boolean;
  candidate_conditions: CandidateCondition[];
  observed_findings: string[];
  missing_information: string[];
  uncertainty: string;
  next_action: string;
  disclaimer: string;
  method?: string;
  knowledge_provenance?: { source: string; version: string; clinical_review: string };
};

export type ConsultationResponse = {
  reply: string;
  provider: string;
  action: "ASK_MORE" | "FINALIZE" | "GROUNDED_ANSWER" | "EMERGENCY" | "OUT_OF_SCOPE";
  grounding_status: "grounded" | "degraded" | "not_used";
  citations: Citation[];
  patient_state: { chief_complaint?: string | null; duration?: string | null; severity?: string | null };
  dialogue_state?: DialogueState;
  missing_information?: string[];
  next_question?: NextQuestion | null;
  question_source?: "model" | "template" | null;
  model_validation?: { accepted: boolean; rejection_reasons: string[] } | null;
  model_identity?: { provider?: string; base_model?: string; adapter?: string | null; loaded?: boolean };
  assessment?: Assessment | null;
  emergency_flags?: string[];
  limitations?: string[];
  disclaimer: string;
};

export type ChatMessage = { id: number; role: "assistant" | "user"; text: string; failed?: boolean; result?: ConsultationResponse };
export type ConversationSnapshot = { version: 1; savedAt: number; messages: ChatMessage[]; urgent: boolean };
export const CONVERSATION_STORAGE_KEY = "meddies.consultation.v1";

/** Tab-local recovery only. Never send a restored turn without user action. */
export function restoreConversation(raw: string | null, now = Date.now()): ConversationSnapshot | null {
  if (!raw || raw.length > 500000) return null;
  try {
    const value = JSON.parse(raw) as ConversationSnapshot;
    if (value.version !== 1 || !Number.isFinite(value.savedAt) || now < value.savedAt || now - value.savedAt > 8 * 3600000
        || typeof value.urgent !== "boolean" || !validMessages(value.messages)) return null;
    return value;
  } catch { return null; }
}

/** Shape check for stored transcripts: only successful user/assistant turns with unique ids. */
export function validMessages(messages: unknown): messages is ChatMessage[] {
  if (!Array.isArray(messages) || !messages.length || messages.length > MAX_HISTORY_MESSAGES + 2) return false;
  const list = messages as ChatMessage[];
  if (list.some((m) => !m || typeof m !== "object" || !Number.isSafeInteger(m.id) || m.id < 1 || !["user", "assistant"].includes(m.role)
      || typeof m.text !== "string" || m.text.length > 16000 || m.failed)) return false;
  return new Set(list.map((m) => m.id)).size === list.length;
}

export function quickReplies(result: ConsultationResponse | null): string[] {
  if (result?.action !== "ASK_MORE") return [];
  return result.next_question?.slot === "timing" ? ["Dưới 24 giờ", "Khoảng 1–3 ngày", "Trên 3 ngày"] : [];
}

export function modelLabel(identity: ConsultationResponse["model_identity"]): string {
  if (identity?.provider === "StubProvider" || identity?.provider === "stub") return "Demo: không dùng Qwen";
  if (!identity?.loaded || !identity.base_model) return "Mô hình chưa được xác nhận";
  const adapter = identity.adapter?.replaceAll("\\", "/").split("/").slice(-2).join("/");
  return `${identity.base_model} · ${adapter ? `LoRA ${adapter}` : "Base E5A"}`;
}

export const CARE_LEVEL_LABEL: Record<CandidateCondition["care_level"], string> = {
  routine: "Theo dõi / khám khi cần",
  soon: "Nên khám trong 1–2 ngày",
  urgent: "Nên khám trong hôm nay",
};

/** Rows for the "collected information" panel; only user-reported values. */
export function collectedFacts(state: DialogueState | undefined): { label: string; value: string }[] {
  if (!state) return [];
  const rows: { label: string; value: string }[] = [];
  const present = state.symptoms?.map((item) => item.label) ?? [];
  if (present.length) rows.push({ label: "Triệu chứng đã ghi nhận", value: present.join(", ") });
  const negated = state.negated_symptoms?.map((item) => item.label) ?? [];
  if (negated.length) rows.push({ label: "Bạn cho biết không có", value: negated.join(", ") });
  const timing = [state.onset?.value, state.duration?.value].filter(Boolean).join(" · ");
  if (timing) rows.push({ label: "Thời gian", value: timing });
  for (const [label, slot] of [["Vị trí", state.location], ["Mức độ", state.severity], ["Tính chất", state.character]] as const) {
    if (slot?.value) rows.push({ label, value: slot.value });
  }
  for (const [label, values] of [["Tiền sử", state.relevant_history], ["Thuốc đang dùng", state.medications], ["Dị ứng", state.allergies]] as const) {
    if (values?.length) rows.push({ label, value: values.map((item) => item.value).join(", ") });
  }
  return rows;
}

export const MAX_MESSAGE_LENGTH = 2000;
export const MAX_HISTORY_MESSAGES = 64;

// Keep the offline detector aligned with backend/app/triage.py; both must pass
// backend/evals/safety_cases.json.
const MEDICAL_PHRASES = ["kho tho", "khong tho duoc", "khong the tho", "tho khong noi", "hut hoi", "ngop tho", "nghet tho", "tho doc", "cannot breathe", "can't breathe", "difficulty breathing", "shortness of breath", "can't catch my breath", "dau nguc", "tuc nguc", "dau that nguc", "that nguc", "chest pain", "chest pressure", "ngat", "bat tinh", "ngat xiu", "bi xiu", "xiu xuong", "xỉu", "unconscious", "passed out", "fainted", "co giat", "seizure", "convulsion", "yeu liet", "liet", "yeu mot ben", "one sided weakness", "meo mieng", "meo mat", "lech mieng", "facial droop", "chay mau nhieu", "máu không cầm", "mau khong cam", "mau chay nhieu", "chay mau khong ngung", "mau chay khong ngung", "noi kho dot ngot", "dot ngot noi kho", "noi ngong dot ngot", "dot ngot noi ngong", "bong nhien noi ngong", "tu nhien noi ngong", "slurred speech", "moi tim tai", "tim moi", "blue lips", "sung luoi", "sung hong", "swollen tongue", "throat swelling", "non ra mau", "vomiting blood", "dau dau du doi dot ngot", "dot ngot dau dau du doi", "sudden severe headache", "dau du doi nhat tu truoc", "dau dau du doi nhat", "worst headache", "li bi", "kho danh thuc", "khong danh thuc duoc", "lơ mơ", "unresponsive", "qua lieu", "uong ca vi", "uong het vi", "uong ca lo", "uong het lo", "uong ca hop", "uong nhieu thuoc", "uong thuoc tru sau", "uong hoa chat", "nuot hoa chat", "nuot pin", "ngo doc", "overdose", "overdosed", "poisoned", "swallowed poison", "phan ve", "soc phan ve", "anaphylaxis", "anaphylactic"];
const SELF_HARM_PHRASES = ["tự tử", "tự sát", "tự vẫn", "tự hại", "muon tu tu", "dinh tu tu", "nghi den tu tu", "tu lam hai ban than", "muon chet", "khong muon song", "chan song", "ket lieu ban than", "ket lieu doi minh", "kill myself", "suicide", "suicidal", "end my life", "want to die", "self harm", "self-harm", "hurt myself"];
const COMBINED: [RegExp, string[]][] = [
  [/\b(?:mang thai|co thai|co bau|dang bau|bau \d+|thai \d+ (?:tuan|thang)|pregnant)\b/g, ["ra mau", "chay mau", "bleeding", "dau bung du doi", "severe abdominal pain"]],
  [/(?:\bso sinh\b|\bnewborn\b|\b\d{1,2} (?:ngay|tuan) tuoi\b|\b(?:be|con|chau|em be)(?: \w+)? \d{1,2} (?:ngay|tuan)\b|\b[0-2] thang tuoi\b|\b(?:be|con|chau)(?: \w+)? [0-2] thang\b|\b\d{1,2} (?:days?|weeks?) old\b|\b[0-2] months? old\b)/g, ["sot", "fever", "bo bu", "refusing to feed"]],
  [/\b(?:cung co|co cung|gay cung|stiff neck)\b/g, ["sot", "fever", "non", "vomiting", "dau dau du doi", "severe headache"]],
  [/\b(?:di ung|noi me day|me day|allergic|hives)\b/g, ["sung moi", "sung mat", "sung mi mat", "swollen lips", "face swelling", "choang", "tut huyet ap"]],
  // Stroke signs split by other words ("đột ngột yếu tay chân bên trái, nói khó"); same rule as backend/app/triage.py.
  [/\b(?:dot ngot|dot nhien|tu nhien|bong nhien|suddenly)\b/g, ["yeu tay", "yeu chan", "yeu nua nguoi", "yeu mot ben", "te liet", "noi kho", "noi ngong", "meo mieng", "lech mieng"]],
];
const EDU_PREFIX = /^(?:(?:toi muon biet|toi can biet|cho toi biet|hay|vui long|xin)\s+)?/;
const EDU_START = new RegExp(EDU_PREFIX.source + /(?:giai thich|thong tin ve|nguyen nhan (?:cua|gay)|trieu chung|dau hieu|bieu hien|liet ke (?:cac )?(?:trieu chung|dau hieu|nguyen nhan)|what (?:is|are|causes)|tell me about|explain)\b/.source);
const REPORT = /\b(?:toi|minh|me|bo|ong|vo|chong|chau|be|con toi|bi|dang|vua|cam thay|bat dau|bay gio|luc nay|i|i'm|my|he|she|mom|dad|has|have|having|had|am|suddenly|now)\b/;
const IDIOM_BEFORE_DIE = /\b(?:dau(?! kho\b)|met|doi|nong|lanh|ret|ngua|buon ngu|cuoi|so)\b(?: \w+){0,2}(?: qua)?\s*$/;

function fold(value: string, strip = true): string {
  const collapsed = value.toLowerCase().replaceAll("đ", "d").normalize("NFD").replace(/\p{M}/gu, "").replace(/\s+/g, " ");
  return strip ? collapsed.trim() : collapsed;
}

const SELF_HARM_NEEDLES = new Set(SELF_HARM_PHRASES.map((phrase) => fold(phrase)));
const PREVENTION_BEFORE = /\b(?:phong|phong ngua|phong tranh|de phong|tranh)(?: bi)?\s*$/;
const DISTANT_PAST = /\b(?:nam ngoai|nam truoc|(?:\d+|vai|may|nhieu) (?:nam|thang) truoc|truoc day|hoi nho|ngay xua|tung)\b/;
const RESOLVED_AFTER = /\b(?:gio|hien|hien tai|bay gio|nay)\s+(?:da\s+)?(?:khoe|on|khoi|binh thuong|het)\b|\bda (?:khoi|khoe lai|het han)\b/;

function isInformationQuestion(text: string): boolean {
  const body = fold(text).replace(/[\s?？.]+$/, "");
  if (!body || /[,.;:!?？\n]/.test(body)) return false;
  if (!EDU_START.test(body) && !/\bla gi$/.test(body)) return false;
  return !REPORT.test(body.replace(EDU_PREFIX, ""));
}

function affirmed(needle: string, prefix: string, suffix: string): boolean {
  if (needle === "liet" && /^\s*ke\b/.test(suffix)) return false;
  if (needle === "ngo doc" && /^\s*(?:thuc pham|thuc an)\b/.test(suffix)) return false;
  if (needle === "non" && /\bbuon\s*$/.test(prefix)) return false;
  if (needle === "muon chet" && IDIOM_BEFORE_DIE.test(prefix)) return false;
  const clause = (prefix.split(/\b(?:va|nhung|ma|tuy nhien|bay gio|hien tai|luc nay|and|but|however|now)\b|[,.;!?\n]/).at(-1) ?? "")
    .replace(/\b(?:khong (?:chi|het|giam)|not only)\b/g, "");
  if (/\b(?:khong|chua|ko|no|not|without|deny|denies)\b(?:\s+\w+){0,4}\s*$/.test(clause)) return false;
  if (SELF_HARM_NEEDLES.has(needle)) return true;
  // Same rules as backend/app/triage.py: prevention wording, or a distant episode the user says is resolved.
  if (PREVENTION_BEFORE.test(prefix)) return false;
  return !(DISTANT_PAST.test(clause) && RESOLVED_AFTER.test(suffix));
}

function phrasePresent(text: string, phrase: string): boolean {
  const accented = !/^[\x00-\x7f]*$/.test(phrase);
  const haystack = accented ? text.normalize("NFC").toLowerCase().replace(/\s+/g, " ").trim() : fold(text);
  const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  // JavaScript's \b is ASCII-only, so accented phrases need Unicode-aware edges.
  for (const match of haystack.matchAll(new RegExp(`(?<![\\p{L}\\p{N}_])${escaped}(?![\\p{L}\\p{N}_])`, "gu"))) {
    const end = match.index + match[0].length;
    if (affirmed(fold(phrase), fold(haystack.slice(0, match.index), false), fold(haystack.slice(end), false))) return true;
  }
  return false;
}

export function localEmergencyKind(text: string): "self_harm" | "medical" | null {
  if (isInformationQuestion(text)) return null;
  if (SELF_HARM_PHRASES.some((phrase) => phrasePresent(text, phrase))) return "self_harm";
  if (MEDICAL_PHRASES.some((phrase) => phrasePresent(text, phrase))) return "medical";
  const folded = fold(text);
  const combined = COMBINED.some(([context, symptoms]) =>
    [...folded.matchAll(context)].some((m) => affirmed(m[0], folded.slice(0, m.index), folded.slice(m.index + m[0].length)))
    && symptoms.some((symptom) => phrasePresent(text, symptom)));
  return combined ? "medical" : null;
}

export function localEmergency(text: string): boolean {
  return localEmergencyKind(text) !== null;
}

export function safeSourceUrl(value: string | null): string | null {
  if (!value) return null;
  try {
    const url = new URL(value);
    return ["https:", "http:"].includes(url.protocol) && !url.username && !url.password ? url.href : null;
  } catch {
    return null;
  }
}

export function consultationError(status: number): string {
  if (status === 422 || status === 413) return "Nội dung hoặc độ dài hội thoại chưa phù hợp. Hãy rút ngắn tin nhắn hoặc bắt đầu cuộc trò chuyện mới.";
  if (status === 429) return "Dịch vụ đang bận. Vui lòng đợi một lát rồi thử lại.";
  if (status === 503) return "Dịch vụ tư vấn chưa sẵn sàng. Bạn có thể thử lại sau.";
  return "Không thể nhận câu trả lời lúc này. Vui lòng thử lại.";
}
