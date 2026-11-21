// Explicit .ts extension: node --experimental-strip-types runs these modules in tests.
import { type ChatMessage, type ConsultationResponse, validMessages } from "./consultation.ts";

/**
 * Recent consultations kept on this device only (VCare-style "resume latest
 * conversation"). Nothing here is sent anywhere; entries expire after
 * SESSION_TTL_MS and the user can delete one or all of them.
 */
export type StoredSession = {
  id: string;
  createdAt: number;
  updatedAt: number;
  urgent: boolean;
  messages: ChatMessage[];
};

export type SessionStatus = "emergency" | "result" | "collecting" | "answered" | "new";

export const SESSIONS_STORAGE_KEY = "meddies.sessions.v1";
export const SESSION_TTL_MS = 24 * 3600000;
export const MAX_SESSIONS = 20;
const MAX_RAW_LENGTH = 4_000_000;

function validSession(value: unknown, now: number): value is StoredSession {
  if (!value || typeof value !== "object") return false;
  const s = value as StoredSession;
  return typeof s.id === "string" && /^[a-z0-9-]{6,64}$/.test(s.id)
    && Number.isFinite(s.createdAt) && Number.isFinite(s.updatedAt) && s.createdAt <= s.updatedAt
    && s.updatedAt <= now && now - s.updatedAt <= SESSION_TTL_MS
    && typeof s.urgent === "boolean" && validMessages(s.messages);
}

/** Parse stored sessions, dropping expired or malformed entries; newest first. */
export function parseSessions(raw: string | null, now = Date.now()): StoredSession[] {
  if (!raw || raw.length > MAX_RAW_LENGTH) return [];
  try {
    const value = JSON.parse(raw) as { version?: number; sessions?: unknown };
    if (value.version !== 1 || !Array.isArray(value.sessions)) return [];
    const seen = new Set<string>();
    return value.sessions
      .filter((s): s is StoredSession => validSession(s, now) && !seen.has(s.id) && Boolean(seen.add(s.id)))
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .slice(0, MAX_SESSIONS);
  } catch {
    return [];
  }
}

export function serializeSessions(sessions: StoredSession[]): string {
  return JSON.stringify({ version: 1, sessions: sessions.slice(0, MAX_SESSIONS) });
}

/** Insert or replace by id and keep newest first. Sessions without a user turn are not stored. */
export function upsertSession(sessions: StoredSession[], session: StoredSession): StoredSession[] {
  const rest = sessions.filter((s) => s.id !== session.id);
  if (!session.messages.some((m) => m.role === "user")) return rest;
  return [session, ...rest].sort((a, b) => b.updatedAt - a.updatedAt).slice(0, MAX_SESSIONS);
}

export function sessionTitle(messages: ChatMessage[]): string {
  const first = messages.find((m) => m.role === "user")?.text.replace(/\s+/g, " ").trim();
  if (!first) return "Cuộc trò chuyện mới";
  return first.length > 60 ? `${first.slice(0, 57).trimEnd()}…` : first;
}

export function lastResult(messages: ChatMessage[]): ConsultationResponse | null {
  for (let i = messages.length - 1; i >= 0; i -= 1) if (messages[i].result) return messages[i].result ?? null;
  return null;
}

export function sessionStatus(session: Pick<StoredSession, "messages" | "urgent">): SessionStatus {
  if (session.urgent) return "emergency";
  const result = lastResult(session.messages);
  if (!result) return session.messages.some((m) => m.role === "user") ? "collecting" : "new";
  if (result.action === "EMERGENCY") return "emergency";
  if (result.action === "FINALIZE") return "result";
  if (result.action === "ASK_MORE") return "collecting";
  return "answered";
}

export const SESSION_STATUS_LABEL: Record<SessionStatus, { label: string; tone: "danger" | "success" | "info" | "neutral" }> = {
  emergency: { label: "Cần cấp cứu", tone: "danger" },
  result: { label: "Đã có gợi ý", tone: "success" },
  collecting: { label: "Đang hỏi thêm", tone: "info" },
  answered: { label: "Đã trả lời", tone: "neutral" },
  new: { label: "Mới", tone: "neutral" },
};

export function relativeTime(then: number, now = Date.now()): string {
  const minutes = Math.max(0, Math.floor((now - then) / 60000));
  if (minutes < 1) return "Vừa xong";
  if (minutes < 60) return `${minutes} phút trước`;
  const hours = Math.floor(minutes / 60);
  return `${hours} giờ trước`;
}

export function newSessionId(random: () => number = Math.random, now = Date.now()): string {
  return `${now.toString(36)}-${Math.floor(random() * 36 ** 6).toString(36).padStart(6, "0")}`;
}
