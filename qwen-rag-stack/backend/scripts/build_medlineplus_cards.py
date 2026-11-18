"""Build source-checked MedlinePlus excerpt cards from the NLM health-topics web service.

    python -m scripts.build_medlineplus_cards --output data/knowledge/<file>.json

Each topic is looked up through https://wsearch.nlm.nih.gov/ws/query (db=healthTopics),
matched by its exact MedlinePlus URL, and reduced to verbatim sentences / list items of the
NLM-written summary. Every kept line is checked to be a substring of the fetched summary.
Sentences about treatment, medicines, tests/diagnosis or vaccines are dropped; general
prevention sentences are kept. The Vietnamese label is developer-written and marked as such.
The page's own "last updated" date is read from the topic page for ``source_version``.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import httpx

SEARCH = "https://wsearch.nlm.nih.gov/ws/query"
USER_AGENT = "meddies-research-rag-builder/1.0"

# (MedlinePlus slug, search term, Vietnamese topic label written by the development team)
TOPICS: list[tuple[str, str, str]] = [
    ("measles", "measles", "sởi"),
    ("chickenpox", "chickenpox", "thủy đậu (trái rạ)"),
    ("hepatitisb", "hepatitis b", "viêm gan B"),
    ("tuberculosis", "tuberculosis", "lao, lao phổi"),
    ("malaria", "malaria", "sốt rét"),
    ("pneumonia", "pneumonia", "viêm phổi"),
    ("diarrhea", "diarrhea", "tiêu chảy"),
    ("covid19coronavirusdisease2019", "coronavirus", "COVID-19"),
    ("eyeinfections", "eye infections", "nhiễm trùng mắt, đau mắt đỏ, viêm kết mạc"),
    ("earinfections", "ear infections", "viêm tai, nhiễm trùng tai"),
    ("highbloodpressure", "high blood pressure", "tăng huyết áp, cao huyết áp"),
    ("diabetes", "diabetes", "đái tháo đường, tiểu đường"),
    ("heartattack", "heart attack", "nhồi máu cơ tim, cơn đau tim"),
    ("chestpain", "chest pain", "đau ngực, tức ngực"),
    ("backpain", "back pain", "đau lưng"),
    ("pepticulcer", "peptic ulcer", "loét dạ dày tá tràng, viêm loét dạ dày"),
    ("hemorrhoids", "hemorrhoids", "trĩ"),
    ("cough", "cough", "ho, ho kéo dài"),
    ("nauseaandvomiting", "nausea and vomiting", "buồn nôn và nôn"),
    ("abdominalpain", "abdominal pain", "đau bụng"),
    ("shingles", "shingles", "zona thần kinh, giời leo"),
    ("scabies", "scabies", "ghẻ"),
    ("rabies", "rabies", "bệnh dại"),
    ("mumps", "mumps", "quai bị"),
    ("allergy", "allergy", "dị ứng"),
    ("sleepdisorders", "insomnia", "mất ngủ, rối loạn giấc ngủ"),
    ("anxiety", "anxiety", "lo âu, rối loạn lo âu"),
    ("heatillness", "heat illness", "say nắng, sốc nhiệt"),
    ("fainting", "fainting", "ngất, xỉu"),
    ("mosquitobites", "mosquito bites", "muỗi đốt"),
]

# Drop: treatment, medicines, tests/diagnosis, vaccines, dosing. Keep general prevention.
EXCLUDE = re.compile(
    r"\b(?:treat\w*|therap\w*|medicine\w*|medication\w*|drug\w*|antibiotic\w*|antiviral\w*|"
    r"surgery|surgical|operation|vaccin\w*|immuniz\w*|shot\b|shots\b|dose\w*|prescri\w*|"
    r"diagnos\w*|test\w*|exam\w*|x-ray\w*|scan\w*|biopsy|cure\w*|over-the-counter|pills?\b|"
    r"cream\w*|supplement\w*|doctor will|health care provider (?:may|can|will))",
    re.I,
)


def _plain(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", "", fragment)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _blocks(summary_html: str) -> list[tuple[str, str]]:
    """Ordered ('p'|'li', plain text) blocks of the summary."""
    return [(tag, _plain(body)) for tag, body in re.findall(r"<(p|li)\b[^>]*>(.*?)</\1>", summary_html, re.S | re.I)
            if _plain(body)]


def _sentences(paragraph: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?:])\s+(?=[A-Z\"(])", paragraph) if part.strip()]


def select_excerpt(summary_html: str) -> tuple[list[str], str | None]:
    """Return kept lines and the trailing source-credit paragraph (if any)."""
    blocks = _blocks(summary_html)
    credit = None
    if blocks and blocks[-1][0] == "p" and not re.search(r"[.!?:]$", blocks[-1][1]) and len(blocks[-1][1]) < 160:
        credit = blocks.pop()[1]
    lines: list[str] = []
    keep_list = True
    for tag, text in blocks:
        if tag == "li":
            if keep_list and not EXCLUDE.search(text):
                lines.append(f"- {text}")
            continue
        keep_list = True
        for sentence in _sentences(text):
            dropped = bool(EXCLUDE.search(sentence))
            if not dropped:
                lines.append(sentence)
            if sentence.endswith(":"):
                keep_list = not dropped
    return lines, credit


def verify(lines: list[str], summary_html: str) -> None:
    source = _plain(re.sub(r"</(p|li)>", " </\\1>", summary_html))
    for line in lines:
        fragment = line[2:] if line.startswith("- ") else line
        if fragment not in source:
            raise ValueError(f"Not a verbatim substring of the source: {fragment!r}")


def fetch_topic(client: httpx.Client, slug: str, term: str) -> dict:
    url = f"https://medlineplus.gov/{slug}.html"
    response = client.get(SEARCH, params={"db": "healthTopics", "term": term, "retmax": 20})
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    for document in root.iter("document"):
        if document.get("url") == url:
            fields: dict[str, list[str]] = {}
            for content in document.iter("content"):
                fields.setdefault(content.get("name", ""), []).append(content.text or "")
            return {
                "url": url,
                "title": _plain(fields["title"][0]),
                "summary": html.unescape(re.sub(r"</?span[^>]*>", "", fields["FullSummary"][0])),
                "organization": _plain(fields.get("organizationName", [""])[0]),
            }
    raise LookupError(f"{url} not returned for term {term!r}")


def last_updated(client: httpx.Client, url: str) -> str | None:
    page = client.get(url)
    if page.status_code != 200:
        return None
    match = re.search(r'<meta name="DC\.Date\.Modified" content="(\d{4}-\d{2}-\d{2})"', page.text)
    return match[1] if match else None


def build_card(topic: dict, label_vi: str, updated: str | None, checked: str) -> dict:
    lines, credit = select_excerpt(topic["summary"])
    if len(lines) < 2:
        raise ValueError(f"{topic['url']}: too little non-treatment text kept ({len(lines)} lines)")
    verify(lines, topic["summary"])
    slug = topic["url"].rsplit("/", 1)[1].removesuffix(".html")
    credits = f" Source page credits: {credit}." if credit else ""
    text = (
        f"{topic['title']} — MedlinePlus health topic, selected source excerpts.\n"
        f"Nhãn chủ đề tiếng Việt (do nhóm phát triển gán, không thuộc nguồn): {label_vi}.\n\n"
        + "\n".join(lines)
        + "\n\nThese are general source excerpts, not findings about the patient. Sentences about treatment, "
        "medicines, tests, diagnosis and vaccines in the source are intentionally omitted. Source: US National "
        f"Library of Medicine, MedlinePlus, {topic['url']}.{credits} Source text checked; no independent "
        "clinical review of this excerpt card."
    )
    stamp = checked.replace("-", "")
    return {
        "source_id": f"nlm-{slug}-excerpts-{stamp}",
        "title": f"{topic['title']} — selected MedlinePlus excerpts",
        "organization": "US National Library of Medicine / MedlinePlus",
        "source_url": topic["url"],
        "publication_date": None,
        "source_version": (f"Source last updated {updated}; " if updated else "") + f"excerpts checked {checked}",
        "review_status": "source_checked",
        "reviewed_by": "Claude automated extraction from the NLM health-topics web service with verbatim sentence check; not a clinician review",
        "reviewed_at": checked,
        "jurisdiction": "US",
        "language": "en",
        "text": text,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = date.today().isoformat()
    cards, failures = [], []
    with httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
        for slug, term, label_vi in TOPICS:
            try:
                topic = fetch_topic(client, slug, term)
                cards.append(build_card(topic, label_vi, last_updated(client, topic["url"]), checked))
                print(f"ok   {slug}: {cards[-1]['text'].count(chr(10)) - 4} lines", flush=True)
            except (LookupError, ValueError, httpx.HTTPError, KeyError) as error:
                failures.append(f"{slug}: {error}")
                print(f"FAIL {slug}: {error}", flush=True)
            time.sleep(1.0)  # web service limit is 85 requests/minute per IP
    args.output.write_text(json.dumps({"documents": cards}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(cards)} cards written to {args.output}; {len(failures)} failed")
    return 0 if cards else 1


if __name__ == "__main__":
    sys.exit(main())
