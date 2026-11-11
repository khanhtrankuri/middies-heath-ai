"""Publish completed artifacts and actual command receipts; never fill absent scores."""
import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from evals.compare_runs import compare
from evals.release_gate import audit_release
from training.data.prepare_planner_sft import digest, read_rows


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    assets = args.output.parent / "evidence" / args.output.stem
    if args.output.exists() or assets.exists():
        raise FileExistsError("Use a new report path; evidence is immutable")
    comparison, comparison_md = compare(args.runs)
    pilot, smoke = read(args.pilot / "run_metadata/run.json"), read(args.smoke / "run_metadata/run.json")
    manifest = read(Path("data/processed/vietnamese_planner_sft_v2/manifest.json"))
    audit = read(args.work / "data_audit_report.json")
    gate = audit_release({"guided_comparison": comparison}, candidate="E5D")
    adapter = args.pilot / "final_adapter"
    receipts = {}
    for path in sorted(args.work.glob("*.json")):
        value = read(path)
        if "command" not in value:
            continue
        log = Path(value["log"])
        if not log.is_file() or digest(log) != value["log_sha256"]:
            raise ValueError(f"Receipt log missing or changed: {path.name}")
        receipts[path.stem] = {k: v for k, v in value.items() if k not in {"cwd", "repository", "log"}}
    tests = ET.parse(args.work / "pytest_acceptance.xml").getroot().find("testsuite").attrib
    loops = {path.stem: read(path) for path in sorted(args.work.glob("paired_closed_loop_*.json"))}
    broad_loops = {path.stem: read(path) for path in sorted(args.work.glob("closed_loop_*_final.json"))}
    hashes = {r["cases_sha256"] for r in loops.values()}
    if len(loops) != 5 or len(hashes) != 1:
        raise ValueError("Need five paired E4/E5A/B/C/D simulator artifacts with the same case hash")
    final_run = read(args.runs[-1] / "metrics.json")
    errors = Counter()
    for row in read_rows(args.runs[-1] / "predictions.jsonl"):
        errors.update(row.get("model_validation", {}).get("rejection_reasons", []))
    selected_ids = set(pilot["metrics"]["selected_train_ids"])
    selected_slots = Counter(row["metadata"]["target_slot"] for row in read_rows(
        Path("data/processed/vietnamese_planner_sft_v2/train.jsonl")) if row["id"] in selected_ids)
    result = {"date": "2026-11-03", "implementation_commit": args.code_commit,
        "clinical_review": "NOT_EVALUATED", "default_model": "E5A Qwen/Qwen3-1.7B Base",
        "browser_qa": {"status": "blocked", "reason": "Computer Use could not determine the current browser URL on Windows with enough confidence to enforce policy"},
        "software": {"python": sys.version, **{p: version(p) for p in ("torch", "transformers", "peft", "trl", "datasets", "fastapi", "pytest")}},
        "dataset": manifest, "pilot": pilot, "smoke": smoke, "selected_train_slots": dict(selected_slots),
        "adapter_sha256": {p.name: digest(p) for p in adapter.iterdir() if p.is_file()},
        "guided_comparison": comparison, "e5d_rejection_counts_overlap": dict(errors),
        "release_gate": gate, "closed_loop": loops, "broad_closed_loop": broad_loops, "pytest": tests,
        "http_model": read(args.work / "http_model_report.json"),
        "safety": read(args.work / "safety_report.json"), "dst": read(args.work / "dst_report.json"),
        "rag": read(args.work / "rag_live_report.json"), "receipts": receipts}
    assets.mkdir(parents=True)
    (assets / "evidence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (assets / "comparison.md").write_text(comparison_md, encoding="utf-8")
    for name in ("data_audit_report.json", "data_audit_report.csv", "planner_v2_human_review.csv", "blind_review.csv"):
        shutil.copyfile(args.work / name, assets / name)
    shutil.copyfile(args.runs[-1] / "predictions.jsonl", assets / "E5D_predictions.jsonl")
    qg = final_run["metrics"]["question_generation"]
    base = read(args.runs[0] / "metrics.json")["metrics"]["question_generation"]["model_accepted"]
    metrics = pilot["metrics"]
    acceptance = qg["model_accepted"]
    delta = comparison["paired"][final_run["run_name"]]["model_accepted"]
    text = ["# E5D — kết quả thực chạy 03/11/2026", "",
        f"Mã triển khai: `{args.code_commit}`. Mỗi lệnh có receipt, hash source thực tế và hash log trong [evidence.json](evidence/{assets.name}/evidence.json). "
        "Các bước đầu chạy từ checkout có thay đổi chưa commit; hash từng file ghi nhận trạng thái đó. "
        "Receipt v1 ghi HEAD lúc kết thúc; v2 ghi cả HEAD bắt đầu/kết thúc. Không đồng nhất HEAD sạch với snapshot huấn luyện.", "",
        f"**E5D acceptance {acceptance['mean']:.3f} ({acceptance['n']} cơ hội hỏi), E5A {base['mean']:.3f}; "
        f"chênh lệch ghép cặp {delta['diff']:+.3f}, CI95% {delta['ci95']}.** "
        f"Gate: **{gate['research_demo_recommendation']}**. Mặc định vẫn **Qwen3-1.7B Base E5A**; không tự promote pilot.", "",
        "## Phân tích E5C và thiết kế E5D", "",
        "E5C lịch sử: 62/131 model outputs được chấp nhận, 59 off_target, 24 extra_content, 9 no_question, 12 condition_naming (nhóm lỗi chồng lấp). "
        "Raw output E5C lịch sử không được lưu: không thể đọc lại nguyên văn lỗi đã bị template thay thế. CSV audit ghi rõ giới hạn này.", "",
        "Train E5C có 234 nhãn: timing 148, chief_complaint 41, location 7, red_flag_screen 19, severity 13, triggers 2, associated_symptoms 4. "
        "Audit xác nhận semantic prompt parity toàn bộ 234 mẫu v1 và 1.161 mẫu v2; native generation prefix khớp ở 99/99 mẫu hợp lệ đầu tiên. "
        "Mask v1 không giám sát EOS (0/99); E5D giám sát đúng 99 EOS. Đối chiếu [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer_config.json). "
        "Đây là bằng chứng về một khoảng trống loss và mất cân bằng dữ liệu, chưa chứng minh nguyên nhân duy nhất của hồi quy.", "",
        "V2 giữ 1.161 train / 338 validation từ tối đa 10.000 source conversations mỗi split (validation thực có 3.353). "
        "Nhãn là câu hỏi trích từ Meddies, không dùng template/teacher API/nhãn bệnh synthetic làm target; review bác sĩ còn chờ. "
        "Lọc dài/vai nghi đảo/tên bệnh, giới hạn câu hỏi lặp; pilot lấy round-robin theo slot, seed 42 trước khởi tạo LoRA. "
        f"Slot pilot: `{dict(selected_slots)}`. Giữ prompt và validator nguyên trạng; thêm EOS loss, LR 2e-5. Nhiều thay đổi cùng lúc: chưa có ablation.", "",
        "## Huấn luyện đã chạy", "",
        f"- Smoke: {smoke['metrics']['train_examples']} train / {smoke['metrics']['validation_examples']} validation, 3 updates; "
        f"adapter reload verified={smoke['metrics'].get('adapter_reload_verified')}; peak {smoke['metrics']['peak_gpu_memory_gb']:.3f} GB.",
        f"- Pilot: {metrics['train_examples']} train / {metrics['validation_examples']} validation, 7 updates, 1 epoch, "
        f"train loss {metrics['train_loss']:.4f}, validation loss {metrics['eval_loss']:.4f}; best checkpoint `{metrics['best_checkpoint']}`.",
        f"- GPU: {metrics['gpu']}; BF16, SDPA, LoRA r16/alpha32, 17.432.576 tham số trainable, 2.048 token. "
        f"Trainer runtime {metrics['train_runtime']:.2f}s, peak CUDA allocator {metrics['peak_gpu_memory_gb']:.3f} GB (WDDM có thể dùng shared memory).",
        f"- Adapter local `{adapter}`; SHA256 weights `{result['adapter_sha256']['adapter_model.safetensors']}`. Weights/checkpoint lớn không đưa vào Git.",
        "- Validation 32 yêu cầu còn 31 sau loại một mẫu quá dài; không tự đổi context length. Loss giữa v1/v2 khác objective nên không dùng làm thước đo thắng model.", "",
        "## So sánh trên test đóng băng", "",
        "E5A/B/C là inference lịch sử, E5D là inference mới; cùng 295 mục / 100 hội thoại, 29 ca hành vi, greedy 160 token, "
        "prompt consult-planner-vi-v2, Planner v2.1, metric v4. Test SHA256 "
        f"`{final_run['test_file_sha256']}`. Không tinh chỉnh thêm E5D sau lượt test này. Holdout đã được dùng trong nghiên cứu trước, không phải kiểm định độc lập mới.", "",
        "Fixture hành vi có byte hash LF lịch sử `9c119456942727b52c1ceed45107f6b35abb52ed7937ae13c93fe74c3c4eb900`, "
        "CRLF Windows hiện tại `f2f6b3744a41150b8bbbeab2ebd036159dc5831a0da218ca6c37b1033c3913c3`. "
        "Đã đối chiếu với Git blob a5b740a7 và JSON bằng nhau. Comparator chỉ chấp nhận biến thể LF/CRLF có byte chứng minh; "
        "thay đổi nội dung khác vẫn bị từ chối. Không sửa hash trong artifact lịch sử.", "",
        comparison_md, "",
        f"Lỗi E5D trước fallback (chồng lấp): `{dict(errors)}`. Acceptance/fallback có mẫu số cơ hội hỏi; slot hit/relevance/unsafe "
        "là đầu ra pipeline sau validator, không phải model-only. Information coverage teacher-forced đo đề tài được hỏi từ reference history, không chứng minh thu thập thành công ngoài thực tế.", "",
        "## Closed-loop ghép cặp", "", "| Hệ thống | Số ca | Đủ thông tin core | Câu hỏi TB | Lặp | Off target | Emergency recall | Model acceptance |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, loop in loops.items():
        text.append(f"| {name} | {loop['cases']} | {loop['complete_information_rate']:.3f} | {loop['mean_questions']:.3f} | "
            f"{loop['repeated_questions']} | {loop['off_target_questions']} | {loop['emergency_recall']:.3f} | {loop.get('model_acceptance')} |")
    paired_n = next(iter(loops.values()))["cases"]
    text += ["", f"{paired_n} profile synthetic cố định từ fixture E5C lịch sử (reports/closed_loop_e5c_cases_20261031.json), cùng hash; "
        "chỉ dùng câu trả lời được khai báo, không bịa dữ kiện. Bộ ghép cặp là pilot nhỏ, không phải sensitivity lâm sàng. "
        "Chất lượng giả thuyết bác sĩ=null. Đã dừng run E5A 107 profile để dùng fixture ghép cặp này; receipt lỗi/dừng được giữ.", "",
        "Kiểm tra rộng hơn, tách biệt với pilot ghép cặp:"]
    for name, loop in broad_loops.items():
        text.append(f"- {name}: {loop['cases']} ca, core coverage={loop['complete_information_rate']:.3f}, "
            f"lặp={loop['repeated_questions']}, off-target={loop['off_target_questions']}, emergency recall={loop['emergency_recall']}; "
            f"model acceptance={loop.get('model_acceptance')} / {loop.get('model_question_opportunities')} cơ hội hỏi.")
    text += ["",
        "## Kiểm thử ứng dụng", "",
        f"- Python backend: {tests['tests']} tests, failures={tests['failures']}, errors={tests['errors']}; thêm 5 tests Python legacy.",
        "- Frontend: TypeScript, lint, 11 unit tests, build Windows, kiểm tra Worker/manifest và 1 rendered HTML test; xem exit code thực ở bảng lệnh.",
        "- HTTP demo: nhiều lượt/CORS/stop/emergency/schema. HTTP lỗi: adapter/index cố tình thiếu; hỏi bệnh trả 503, router cấp cứu vẫn hoạt động.",
        "- HTTP Qwen E5D: adapter thực đã nạp, nhiều lượt không hỏi lại timing/location, cấp cứu sau phủ định, scope, unknown-stop, RAG disabled công khai.",
        f"- Safety {result['safety']['case_count']} ca phát triển: recall {result['safety']['emergency_recall']}, FPR {result['safety']['false_positive_rate']}; "
        f"DST {result['dst']['cases']} ca: symptom F1 {result['dst']['symptom_extraction_present']['f1']}, slot accuracy {result['dst']['state_slot_accuracy']}.",
        "- RAG thật: BGE-M3 CPU + FAISS + score reranking trên hai excerpt source-checked; chỉ xác minh plumbing/provenance. Không có corpus review y khoa đầy đủ.",
        "- Browser tương tác trực quan: **chưa hoàn tất**. Computer Use dừng vì không xác định được URL Windows đủ tin cậy để áp dụng chính sách; không thử vượt chặn.", "",
        "## Quyết định và phần còn thiếu", "",
        *[f"- {issue}" for issue in gate["issues"]],
        "- Chưa có review bác sĩ, precision của filter bởi người chấm, Cohen's kappa, gold diagnosis hay hiệu chuẩn xác suất. "
        "Không diễn giải synthetic target_disease là ground truth y khoa, không hiển thị phần trăm mắc bệnh.",
        "- UI lưu tạm sessionStorage cùng tab, có nút xóa phiên; chưa có lưu trữ hồ sơ người bệnh/server hoặc kiểm định bảo mật cho dữ liệu bệnh nhân thật.",
        "- Các heuristic DST và rule-based hypotheses còn blind spots; cảnh báo nguồn chưa thẩm định được hiển thị. Không dùng hệ thống để chẩn đoán/kê đơn.",
        "- Bản bàn giao là mã nguồn, adapter local và PR; chưa deploy. [Runbook](E5D_RUNBOOK.md) ghi lệnh tái lập.", "",
        "## Lệnh và exit code thực tế", "", "Các lần lỗi và NO_GO cũng được giữ, không thay bằng số đạt.", "",
        "| Receipt | Exit | Lệnh |", "|---|---:|---|"]
    for name, receipt in receipts.items():
        command = " ".join(receipt["command"]).replace("|", "\\|")
        text.append(f"| {name} | {receipt['exit_code']} | `{command}` |")
    args.output.write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.output), "evidence": str(assets), "gate": gate, "e5d_acceptance": acceptance}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
