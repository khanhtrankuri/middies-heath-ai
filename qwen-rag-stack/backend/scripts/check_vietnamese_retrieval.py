"""Vietnamese-query retrieval check for the source-checked excerpt cards.

Developer-authored queries, one per card. Reports hit@1 / hit@3; this is a
retrieval smoke measurement, not a clinical benchmark and not answer quality.
"""
import argparse
import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path

from app.services.rag.config import RAGConfig
from app.services.rag.service import create_rag_service

CASES = (
    ("Đột quỵ là gì?", "nlm-stroke-excerpt-20261031"),
    ("Đau đầu do căng thẳng là gì?", "nlm-headache-excerpts-20261114"),
    ("Đau nửa đầu migraine có triệu chứng gì?", "nlm-migraine-excerpts-20261114"),
    ("Viêm xoang là gì?", "nlm-sinusitis-excerpts-20261114"),
    ("Triệu chứng của bệnh cúm là gì?", "nlm-flu-excerpts-20261114"),
    ("Cảm lạnh thường kéo dài bao lâu?", "nlm-commoncold-excerpts-20261114"),
    ("Khó tiêu, đầy bụng là do đâu?", "nlm-indigestion-excerpts-20261114"),
    ("Viêm dạ dày ruột cấp có dấu hiệu cảnh báo nào?", "nlm-gastroenteritis-excerpts-20261114"),
    ("Ngộ độc thực phẩm có triệu chứng gì?", "nlm-foodborneillness-excerpts-20261114"),
    ("Viêm ruột thừa đau ở đâu?", "nlm-appendicitis-excerpts-20261114"),
    ("Sỏi mật gây đau như thế nào?", "nlm-gallstones-excerpts-20261114"),
    ("Hội chứng ruột kích thích là gì?", "nlm-irritablebowelsyndrome-excerpts-20261114"),
    ("Thế nào thì gọi là táo bón?", "nlm-constipation-excerpts-20261114"),
    ("Nguyên nhân của đau họng là gì?", "nlm-sorethroat-excerpts-20261114"),
    ("Viêm phế quản cấp là gì?", "nlm-acutebronchitis-excerpts-20261114"),
    ("Viêm mũi dị ứng có triệu chứng gì?", "nlm-hayfever-excerpts-20261114"),
    ("Hen phế quản có triệu chứng gì?", "nlm-asthma-excerpts-20261114"),
    ("Trào ngược dạ dày thực quản là gì?", "nlm-gerd-excerpts-20261114"),
    ("Sốt là gì, vì sao cơ thể bị sốt?", "nlm-fever-excerpts-20261114"),
    ("Dấu hiệu cảnh báo của sốt xuất huyết Dengue là gì?", "nlm-dengue-excerpts-20261114"),
    ("Tiểu buốt, tiểu rắt có phải nhiễm khuẩn tiết niệu không?", "nlm-urinarytractinfections-excerpts-20261114"),
    ("Sỏi thận có dấu hiệu gì cần đi khám?", "nlm-kidneystones-excerpts-20261114"),
    ("Viêm da tiếp xúc là gì?", "nlm-rashes-excerpts-20261114"),
    ("Nổi mày đay là do đâu?", "nlm-hives-excerpts-20261114"),
    ("Chàm, viêm da cơ địa là gì?", "nlm-eczema-excerpts-20261114"),
    ("Bong gân và căng cơ khác nhau thế nào?", "nlm-sprainsandstrains-excerpts-20261114"),
    ("Thoát vị đĩa đệm là gì?", "nlm-herniateddisk-excerpts-20261114"),
    ("Thoái hóa khớp có triệu chứng gì?", "nlm-osteoarthritis-excerpts-20261114"),
    ("Bệnh gút có triệu chứng gì?", "nlm-gout-excerpts-20261114"),
    ("Chóng mặt và hoa mắt khác nhau thế nào?", "nlm-dizzinessandvertigo-excerpts-20261114"),
    ("Huyết áp thấp là bao nhiêu?", "nlm-lowbloodpressure-excerpts-20261114"),
    ("Mất nước có triệu chứng gì?", "nlm-dehydration-excerpts-20261114"),
    ("Thiếu máu là gì?", "nlm-anemia-excerpts-20261114"),
)


async def check(index: Path, top_k: int) -> dict:
    config = replace(RAGConfig.from_env(), enabled=True, index_path=index.resolve(), reranker="score")
    service = create_rag_service(config)
    service.load()
    rows = []
    for query, expected in CASES:
        results = await service.retrieve(query, top_k=top_k)
        sources = [item.metadata.source_id for item in results]
        rows.append({
            "query": query, "expected_source": expected, "retrieved_sources": sources,
            "hit_at_1": bool(sources) and sources[0] == expected, "hit_at_k": expected in sources,
            "all_source_checked": all(item.metadata.review_status == "source_checked" for item in results),
        })
    total = len(rows)
    return {
        "method": "developer_authored_vietnamese_queries_one_per_card_not_clinical_benchmark",
        "embedding_model": config.embedding_model, "reranker": "score", "top_k": top_k, "queries": total,
        "hit_at_1": sum(row["hit_at_1"] for row in rows) / total,
        "hit_at_k": sum(row["hit_at_k"] for row in rows) / total,
        "all_source_checked": all(row["all_source_checked"] for row in rows),
        "clinical_review": "pending", "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Report exists")
    if args.cache_dir:
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(args.cache_dir.resolve())
    if args.local_files_only:
        os.environ.update(MEDDIES_LOCAL_FILES_ONLY="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = asyncio.run(check(args.index, args.top_k))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: value for key, value in result.items() if key != "rows"}
    summary["misses"] = [row for row in result["rows"] if not row["hit_at_1"]]
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
