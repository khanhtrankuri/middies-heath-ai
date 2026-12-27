# Medical knowledge corpus

> **Phạm vi sau hợp nhất:** Kho tài liệu này phục vụ **chỉ Qwen/RAG** trong `qwen-rag-stack/`. Không tự động được tải vào ứng dụng Gemini API tại thư mục gốc. Tài liệu y khoa cần kiểm tra xuất xứ và quyền sử dụng trước khi lập chỉ mục.


Only place reviewed, redistribution-safe medical references in these folders. Suitable
sources include WHO, CDC, NIH, NICE, national ministries of health, and locally reviewed
documents with clear provenance. Meddies/RandomQA training rows are not factual RAG sources.

Supported inputs are UTF-8 `.txt`, `.md`, `.json`, `.html`, and text-based `.pdf`. OCR is not
performed. Add a sidecar named `<document>.<ext>.metadata.json` when metadata is not embedded:

```json
{
  "source_id": "stable-source-id",
  "title": "Document title",
  "organization": "Publishing authority",
  "source_url": "https://example.org/document",
  "publication_date": "2026-01-31",
  "jurisdiction": "VN",
  "language": "vi"
}
```

Unknown metadata must be omitted or set to `null`; do not guess it. Rebuild the generated,
git-ignored index after adding, changing, or removing a source. Model retraining is not needed.

`source_checked_excerpt_cards_20261031.json` contains two short attributed excerpt cards checked
against the official MedlinePlus/NHS pages on 2026-10-31. Their status means publisher URL and
excerpt text were checked; it does **not** mean independent clinician review, comprehensive
medical coverage, or adaptation of foreign clinical pathways to Vietnam. Publication dates
remain null; the actual source update/review dates are recorded in `source_version`.
These cards contain no medication treatment directions. Original source terms apply.
Meddies training examples and developer-authored condition tables are not these sources.

`source_checked_medlineplus_cards_20261114.json` adds 32 excerpt cards, one per MedlinePlus health
topic, covering the complaint groups used by the consultation planner (headache, digestive,
respiratory, fever, urinary, skin, musculoskeletal, dizziness). Pages were fetched from
`https://medlineplus.gov/<topic>.html` on 2026-11-14 and the topic summary was extracted by script.

- Every sentence kept in a card was checked programmatically to be a verbatim substring of the
  fetched summary. Sentences about treatment, medicines, diagnosis and prevention were dropped, so
  a card is a **selection**, not the full summary.
- Each card starts with a Vietnamese topic label written by the development team to help
  Vietnamese queries match. That label is marked as not part of the source.
- Excerpts are in English; the model answers in Vietnamese from them. No translation was reviewed.
- `source_checked` again means publisher URL and excerpt text only: no clinician review, no
  adaptation to Vietnamese clinical guidance, and US-oriented wording remains in some cards.
- The source's own update date is recorded per card in `source_version`.

Index built from both files: `data/rag_index/source_checked_live_20261114` (34 documents,
102 chunks, BGE-M3). Set `MEDDIES_RAG_INDEX_PATH` to that folder to use it. Retrieval check with
33 developer-authored Vietnamese queries (`scripts/check_vietnamese_retrieval.py`, score reranker,
top 3): hit@1 32/33, hit@3 33/33 — a retrieval smoke measurement, not answer quality.


`source_checked_medlineplus_cards_20261118.json` adds 30 excerpt cards for topics common in Vietnam
that the earlier cards did not cover (measles, chickenpox, hepatitis B, tuberculosis, malaria,
pneumonia, diarrhea, COVID-19, eye/ear infections, high blood pressure, diabetes, heart attack,
chest/back/abdominal pain, peptic ulcer, hemorrhoids, cough, nausea, shingles, scabies, rabies, mumps,
allergy, sleep disorders, anxiety, heat illness, fainting, mosquito bites). Built reproducibly by
`python -m scripts.build_medlineplus_cards --output data/knowledge/<file>.json`:

- Summaries come from the NLM health-topics web service (`wsearch.nlm.nih.gov/ws/query`), matched
  by exact MedlinePlus URL; `source_version` uses the page's `DC.Date.Modified`.
- Same verbatim-substring check as the 2026-11-14 cards. Dropped: treatment, medicines, tests,
  diagnosis, vaccines and dosing. **Kept, unlike the 2026-11-14 cards:** general prevention
  sentences (e.g. hand washing), which contain no medicine directions.
- Short developer-written Vietnamese labels, marked as not part of the source. Long labels
  (e.g. "sởi — khác với sốt xuất huyết") pulled unrelated queries and were shortened.
- Hand, foot and mouth disease, typhoid fever and nosebleeds have no dedicated MedlinePlus
  health-topic page and are not covered.

Index built from all three files: `data/rag_index/source_checked_live_20261118` (64 documents,
240 chunks, BGE-M3). `scripts/check_vietnamese_retrieval.py` now has 63 developer-authored queries
(33 earlier + 30 for the new cards). Measured on 2026-11-18, top 3:

| Index | Reranker | Earlier 33 queries hit@1 / hit@3 | New 30 queries hit@1 / hit@3 |
|---|---|---|---|
| 20261114 | score | 32 / 33 | 0 / 0 |
| 20261114 | cross_encoder | 29 / 31 | 0 / 0 |
| 20261118 | score | 30 / 33 | 25 / 30 |
| 20261118 | cross_encoder | 29 / 30 | 22 / 26 |

The `bge-reranker-v2-m3` cross-encoder ranked these Vietnamese-query / English-excerpt pairs worse
than the fused retrieval score, so the local baseline uses `MEDDIES_RAG_RERANKER=score`. Retrieval
smoke measurement only; not answer quality and not clinical review.
