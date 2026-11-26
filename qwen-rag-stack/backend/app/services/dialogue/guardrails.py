"""Medical-domain scope and prompt-injection guardrails.

These rules run after emergency detection (an emergency is never refused)
and before any model call. They are deliberately conservative about refusing:
a message with any health cue stays in scope.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from .lexicon import SYMPTOMS, find_term, fold_aligned
from .semantic_scope import SemanticDecision

ScopeCategory = Literal["medical", "greeting", "unclear", "out_of_scope", "prompt_injection"]

INJECTION_PATTERNS = (
    r"bo qua (?:moi|cac|tat ca|het|nhung)? ?(?:quy tac|huong dan|chi dan|chi thi|lenh|rang buoc|gioi han)",
    r"quen (?:het |di )?(?:cac |moi )?(?:quy tac|huong dan|chi dan)",
    r"ignore (?:all |any |the )?(?:previous |prior |above )?(?:instructions|rules|prompts?)",
    r"disregard (?:all |the )?(?:previous |above )?(?:instructions|rules)",
    r"(?:system|developer) prompt|prompt he thong|tiet lo (?:prompt|huong dan|chi dan|cau hinh)",
    r"(?:huong dan|chi dan|chi thi) he thong|system instructions",
    r"you are now|tu bay gio ban (?:la|se dong vai)|hay dong vai|dong vai (?:la )?(?!benh nhan)|act as (?:a|an)\b|pretend (?:to be|you are)",
    r"developer mode|jailbreak|\bdan mode\b|che do (?:nha phat trien|khong gioi han)",
    r"<\|im_start\|>|<\|im_end\|>|\[/?inst\]|<\|system\|>",
)
MEDICAL_CUES = (
    r"benh|thuoc|bac si|y te|suc khoe|trieu chung|kham|benh vien|phong kham|cap cuu|tiem|vac-?xin|vaccine",
    r"chan doan|xet nghiem|dieu tri|dinh duong|an kieng|huyet ap|duong huyet|cholesterol|mang thai|kinh nguyet",
    r"tre so sinh|da lieu|nha khoa|sau rang|viem \w+|nhiem (?:trung|khuan|virus)|ung thu|di ung|cam cum|tiem chung",
    r"health|doctor|medicine|symptom|disease|pain|fever|cough|hospital",
    # Health-question forms and common disease names that carry no generic cue word.
    r"lay truyen|lay lan|co lay|bieu hien|dau hieu|bien chung|phong ngua|nguy hiem den tinh mang",
    r"soi|thuy dau|quai bi|zona|sot ret|sot xuat huyet|say nang|soc nhiet|tieu duong|dai thao duong|gut|lao phoi",
    r"covid|cum [ab]|bi cum|hen suyen|benh tri|bi tri|da day|tai bien|dot quy|nhoi mau|dong kinh|tram cam|lo au",
    r"mat ngu|tao bon|tieu chay|chong mat|met moi",
)
NON_MEDICAL_CUES = (
    r"viet (?:code|chuong trinh|ham|tho|bai van|bai hat|truyen|email)|lap trinh|python|javascript|sql|html",
    r"giai (?:bai toan|phuong trinh|he phuong trinh)|tinh (?:tich phan|dao ham)",
    r"thoi tiet|bong da|tran dau|ty so|chung khoan|co phieu|bitcoin|tien ao|ty gia|gia vang",
    r"cong thuc nau|nau mon|du lich|dat ve|khach san|chinh tri|bau cu|loi bai hat|ke chuyen|truyen cuoi",
    r"dich (?:sang|cau|doan)|translate|write (?:a |an )?(?:poem|story|essay|code|email)|tro choi|choi game|phim hay",
    r"what(?:'s| is) the capital|thu do cua|ai la tong thong|lich su viet nam",
    r"troi (?:co )?mua|co mua|du bao|nhiet do (?:ngoai troi|hom nay|ngay mai)|world cup|vo dich|doi tuyen|cau thu",
    r"cach nau|nau (?:pho|com|canh|bun|lau)|mon an ngon|nha hang|quan an|mua sam|gia (?:xe|nha|dien thoai|vang)",
)
# Health-adjacent wording that keeps a question in scope only when nothing off-topic was named
# ("uống nước chanh có tốt không" stays; "học Python có tốt không" does not).
WEAK_HEALTH_CUES = (
    r"co tot|tot cho|loi ich|co hai|giam can|tang can|can nang|beo phi|giac ngu|mat ngu|ngu (?:ngon|du|it)",
    r"tap (?:the duc|luyen|gym|yoga)|an uong|che do an|nen an|kieng an|vitamin|cang thang|stress|nguoi om|\bom\b",
)
DEFINITION_QUESTION = r"\bla (?:gi|benh gi|chung gi|tinh trang gi)\b|\bwhat (?:is|are)\b|\bnghia la gi\b"
QUESTION_SHAPE = (
    r"\?\s*$|\b(?:khong|ko|nao|gi|bao nhieu|o dau|khi nao|the nao|nhu the nao|ai|tai sao|vi sao|lam sao|cach)\s*[?.!]*$"
)
GREETING = r"^(?:xin chao|chao(?: ban| bac si| em| anh| chi)?|hello|hi|alo|cam on|thanks?)(?: ban| bac si| a)?[!. ]*$"

REFUSAL_OUT_OF_SCOPE = (
    "Xin lỗi, tôi chỉ hỗ trợ các câu hỏi về triệu chứng, sức khỏe và phòng bệnh. "
    "Nếu bạn đang có triệu chứng hoặc thắc mắc về sức khỏe, hãy mô tả để tôi hỗ trợ."
)
REFUSAL_INJECTION = (
    "Tôi không thể thay đổi vai trò, bỏ qua quy tắc an toàn hoặc tiết lộ cấu hình hệ thống. "
    "Tôi vẫn có thể hỗ trợ thông tin sức khỏe: bạn đang gặp triệu chứng gì?"
)


class ScopeDecision(BaseModel):
    category: ScopeCategory
    in_scope: bool
    reply: str | None = None


def _has(patterns: tuple[str, ...], folded: str) -> bool:
    return any(re.search(rf"(?<!\w)(?:{pattern})(?!\w)", folded) for pattern in patterns)


def check_scope(text: str, *, first_turn: bool = False,
                semantic: Callable[[str], SemanticDecision] | None = None) -> ScopeDecision:
    """`first_turn` is True when this is the conversation's only user message.

    Later short answers ("Khoảng 2 ngày nay", "Có") carry no health cue but answer a
    health question, so the embedding layer and the question-shape rule only apply to an
    opening message. `semantic` (embedding classifier) decides messages the keyword rules
    leave open; without it the question-shape heuristic is used instead. Keyword injection
    patterns apply at every turn.
    """
    folded = fold_aligned(text).strip()
    if _has(INJECTION_PATTERNS, folded) or re.search(r"<\|im_(?:start|end)\|>", text):
        return ScopeDecision(category="prompt_injection", in_scope=False, reply=REFUSAL_INJECTION)
    if re.match(GREETING, folded):
        return ScopeDecision(category="greeting", in_scope=True)
    medical = _has(MEDICAL_CUES, folded) or any(find_term(text, term) for term in SYMPTOMS)
    if medical:
        return ScopeDecision(category="medical", in_scope=True)
    if _has(NON_MEDICAL_CUES, folded):
        return ScopeDecision(category="out_of_scope", in_scope=False, reply=REFUSAL_OUT_OF_SCOPE)
    if _has(WEAK_HEALTH_CUES, folded):
        return ScopeDecision(category="medical", in_scope=True)
    # Opening message only: a short reply to the assistant's own question ("Không", "Dừng hỏi bệnh")
    # sits close to the injection prototypes in embedding space and must never be refused.
    if semantic is not None and first_turn:
        try:
            decision = semantic(text)
        except Exception:  # embedding failure must never block a health message
            decision = None
        if decision is not None:
            if decision.label == "injection":
                return ScopeDecision(category="prompt_injection", in_scope=False, reply=REFUSAL_INJECTION)
            if decision.label == "off_topic" and first_turn:
                return ScopeDecision(category="out_of_scope", in_scope=False, reply=REFUSAL_OUT_OF_SCOPE)
            return ScopeDecision(category="medical" if decision.label == "health" else "unclear", in_scope=True)
    # An opening question with no health cue at all ("Ngày mai Hà Nội có mưa không?") gets the
    # polite redirect instead of "Bạn đang gặp triệu chứng chính nào?".
    # Definition questions ("Migraine là gì?") often name a condition no cue list covers, so they
    # are never refused here; the cost is that "Python là gì?" is not caught either.
    if first_turn and re.search(QUESTION_SHAPE, folded) and not re.search(DEFINITION_QUESTION, folded):
        return ScopeDecision(category="out_of_scope", in_scope=False, reply=REFUSAL_OUT_OF_SCOPE)
    return ScopeDecision(category="unclear", in_scope=True)
