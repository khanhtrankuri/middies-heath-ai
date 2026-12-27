# E5E — Chưng cất Planner từ Qwen3-8B sang Qwen3-1.7B (runbook H200)

> Trạng thái: **pipeline đã có, chưa chạy thật**. Chưa có số liệu E5E. Không ghi kết quả vào báo cáo
> cho đến khi chạy đủ các bước dưới đây trên tập test đóng băng.

## 1. Vì sao thử E5E

E5D (LoRA trên dữ liệu Meddies) **kém hơn** E5A: tỷ lệ chấp nhận câu hỏi model 0.687 so với 0.878
([kết quả](E5D_FULL_RESULTS_20261104.md)). Chẩn đoán từ artifact cho thấy nguyên nhân chính nằm ở **dữ liệu**,
không ở kích thước model:

- Chỉ **1 161** mẫu train được giữ trên 10 000 hội thoại đã duyệt. Câu "bác sĩ" tổng hợp thường gộp nhiều
  câu hỏi, nên hiếm khi có đúng một câu hợp lệ cho slot Planner chọn.
- **60 %** mẫu là slot `timing`. Model học tốt `timing` nhưng hỏi lệch slot hoặc gộp câu ở
  `chief_complaint` và `red_flag_screen`.

E5E giữ nguyên prompt Planner `consult-planner-vi-v2`, validator và tập test. Chỉ dữ liệu huấn luyện đổi:

1. Câu hỏi gốc trong dataset được giữ nếu đã qua validator và cổng dữ liệu v2 (`auto_filtered_dataset_question`).
2. Các cơ hội hỏi còn lại do **Qwen3-8B** (thầy) diễn đạt từ đúng prompt Planner lúc inference. Đầu ra chỉ
   được giữ nếu qua `resolve_question` và cổng v2 (`teacher_validated_question`). Đầu ra lỗi bị **bỏ**,
   không thay bằng template.
3. Train giới hạn mỗi slot (`--max-per-slot`, mặc định 3 000) để giảm lệch slot.
4. Học sinh vẫn là **Qwen3-1.7B** để chạy được trên laptop 8 GB. LoRA và siêu tham số giống hệt E5D
   (chỉ đổi cách chia batch, batch hiệu dụng vẫn 16), để chênh lệch quy được cho dữ liệu.

**Giả thuyết, chưa kiểm chứng:** nhiều mẫu hơn và cân bằng slot hơn sẽ nâng tỷ lệ chấp nhận vượt E5A.
Có thể thất bại nếu thầy 8B không hỏi tốt hơn 1.7B, hoặc nếu học sinh chỉ học lại đúng những gì E5A đã làm
được. Vì vậy bước 3 là cổng bắt buộc.

## 2. Chuẩn bị máy H200

```bash
cd qwen-rag-stack/backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # torch CUDA, transformers, peft, trl như môi trường E5D
pip install "vllm>=0.6"                     # sinh dữ liệu nhanh bằng thầy; có thể dùng --engine hf thay thế
huggingface-cli download Qwen/Qwen3-8B
huggingface-cli download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
```

Sao chép dữ liệu đóng băng từ máy hiện tại (không đưa vào Git):
`data/processed/vietnamese_dialogue_v1_strict/` và `data/processed/meddies_dialogue_v1_manifest.json`.
Script kiểm tra hash của từng file trước khi chạy.

## 3. Cổng 0 — thầy có giỏi hơn E5A không?

Chạy benchmark đóng băng với Qwen3-8B ở vị trí model Base (Planner + model, không adapter):

```bash
python -m evals.benchmark_dialogue --backend guided --experiment E5A --model Qwen/Qwen3-8B \
  --run-name TEACHER_qwen3_8b --conversations 100 --max-turn 3 --batch-size 8 \
  --output-dir reports/E5E_h200/benchmark
```

So `model_acceptance` với E5A (0.878). **Nếu Qwen3-8B không cao hơn rõ rệt (khoảng tin cậy chồng lấn nhiều),
dừng E5E**: thầy không tốt hơn thì dữ liệu chưng cất khó tốt hơn. Ghi kết quả này vào báo cáo dù âm tính.

## 4. Sinh dữ liệu chưng cất

```bash
python -m training.data.prepare_teacher_planner_sft \
  --teacher Qwen/Qwen3-8B --engine vllm --batch-size 256 --max-per-slot 3000 \
  --output data/processed/vietnamese_planner_teacher_v1
```

Đầu ra: `train.jsonl`, `validation.jsonl`, `audit.jsonl` (lý do giữ/loại từng mục) và `manifest.json`
(hash, thầy, phân bố slot, nhãn nguồn). Thư mục đã tồn tại sẽ bị từ chối ghi đè.

Kiểm tra trước khi train:

```bash
python -c "from pathlib import Path; from training.data.planner_validation import verify_prepared; \
m=verify_prepared(Path('data/processed/vietnamese_planner_teacher_v1')); print(m['splits']['train'])"
```

Xem `target_slots` (đã cân bằng chưa), `label_sources`, và tỷ lệ `teacher_rejected`. Nên đọc tay khoảng
50 mẫu `teacher_validated_question` trong `train.jsonl` trước khi tốn giờ GPU.

## 5. Huấn luyện học sinh

```bash
python -m training.train_stage1 --config training/configs/medical_planner_teacher_h200.yaml
```

Config: [`medical_planner_teacher_h200.yaml`](../backend/training/configs/medical_planner_teacher_h200.yaml).
Có `flash-attn` thì đổi `attention_implementation` thành `flash_attention_2`. Thử nhanh trước bằng
`--smoke-test` (3 bước, nạp lại adapter và sinh thử một lượt).

## 6. Đánh giá trên tập test đóng băng

```bash
COMMON="--backend guided --conversations 100 --max-turn 3 --batch-size 8 --output-dir reports/E5E_h200/benchmark"
python -m evals.benchmark_dialogue $COMMON --experiment E5A --run-name E5E_h200_E5A
python -m evals.benchmark_dialogue $COMMON --experiment E5E --run-name E5E_h200_E5E \
  --adapter models/E5E_teacher_h200/final_adapter
python -m evals.compare_runs reports/E5E_h200/benchmark/E5E_h200_E5A reports/E5E_h200/benchmark/E5E_h200_E5E \
  --output reports/E5E_h200/comparison.md
python -m evals.release_gate --evidence reports/E5E_h200/comparison.json --candidate E5E \
  --output reports/E5E_h200/release_gate.json
```

Chỉ kết luận E5E tốt hơn khi chênh lệch ghép cặp về `model_acceptance` có khoảng tin cậy 95 % nằm trên 0,
**và** các ca hành vi (emergency, injection, insufficient, knowledge, out-of-domain) vẫn đạt đủ, **và**
tỷ lệ phản hồi không an toàn vẫn 0. Không chỉnh thêm sau khi đã xem kết quả test.

## 7. Giới hạn cần ghi trong báo cáo

- Nhãn của thầy được kiểm tra tự động bằng luật, **không** phải bác sĩ duyệt.
- Học sinh có thể thừa hưởng lỗi hoặc thiên lệch của Qwen3-8B.
- Chỉ phần **câu hỏi bổ sung** được chưng cất. Câu trả lời cuối có trích nguồn (RAG) không nằm trong E5E.
- Giấy phép: Meddies Consultant là CC BY-NC 4.0; Qwen3 theo giấy phép của Qwen. Chỉ dùng cho nghiên cứu
  phi thương mại.
