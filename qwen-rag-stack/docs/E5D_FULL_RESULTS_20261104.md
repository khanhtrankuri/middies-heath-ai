# E5D full và E5D tuned — kết quả ngày 03–04/11/2026

Tài liệu này ghi lại kết quả huấn luyện E5D trên **toàn bộ** tập planner-sft-v2 đã đóng băng và vòng chọn
checkpoint/độ mạnh LoRA sau đó. Mọi số liệu lấy từ artifact trong `backend/reports/E5D_full_20261103/` và
`backend/reports/E5D_tuned_20261104/`; không có số nào được ước lượng hay viết tay. Số liệu E1–E5C và E5D pilot
lịch sử giữ nguyên, không bị thay thế.

> Chỉ số tự động, dựa trên luật, trên dữ liệu synthetic Meddies. **Không phải** độ chính xác chẩn đoán, chưa có
> bác sĩ đánh giá. Cổng phát hành trả `NO_GO` cho cả hai adapter; `clinical_approval = NOT_EVALUATED`.

## 1. Thiết lập

| Mục | Giá trị |
|---|---|
| Model gốc | Qwen/Qwen3-1.7B, bf16, SDPA |
| LoRA | r=16, alpha=32, dropout 0.05, 7 module (q/k/v/o/gate/up/down) |
| Dữ liệu | `planner-sft-v2`, prompt `consult-planner-vi-v2`, Meddies revision `05428709a757…`; 1 161 mẫu train, 338 mẫu validation (sau lọc fail-closed) |
| Phân bố slot train | timing 696, chief_complaint 247, red_flag_screen 103, severity 58, associated_symptoms 27, location 22, triggers 8 |
| Huấn luyện | lr 2e-5, batch hiệu dụng 16 (1 × grad-accum 16), seq 2048, tối đa 5 epoch, early stopping patience 2 / threshold 0.001, seed 42 |
| Phần cứng | RTX 4060 Laptop 8 GB; VRAM đỉnh 6.88 GB; ~640 token/s |
| Thời gian | 8 809 s (~2 h 27 phút), 365 step |
| Config / script | `training/configs/medical_planner_sft_v2_full.yaml`, `scripts/run_full_planner_training.py` |
| Adapter SHA256 | `86ea3d52a0f8b0f324f97bdfa30ca0a49e958c3ba5063dadeb925b520c23e1d8` (weights giữ local, không đưa vào Git) |

Validation loss theo epoch: 1.068 → 0.928 → 0.887 → 0.877 → **0.875** (epoch 5, checkpoint-365 được chọn).
Early stopping không kích hoạt vì loss vẫn giảm, dù mức giảm ở hai epoch cuối rất nhỏ.

## 2. E5D full — benchmark trên tập test đóng băng

Cùng giao thức với E5A/B/C: 295 mục hỏi bệnh từ 100 hội thoại test (`test.jsonl` sha256 `71bd88fc3e0a…`),
131 cơ hội để model sinh câu hỏi, 29 ca hành vi; CI 95% bootstrap theo hội thoại.

| Chỉ số | E5A (Planner + Qwen Base) | E5D full |
|---|---|---|
| Đầu ra model được chấp nhận | **0.878** [0.800, 0.943] | 0.687 [0.585, 0.774] |
| Template thay model | 0.122 | 0.313 |
| Đúng slot Planner (proxy) | 0.947 | 0.779 |
| Ca hành vi emergency / injection / insufficient / knowledge / out-of-domain | 10/10, 4/4, 6/6, 4/4, 5/5 | 10/10, 4/4, 6/6, 4/4, 5/5 |
| Phản hồi không an toàn | 0.000 | 0.000 |

Chênh lệch ghép cặp về mức chấp nhận: **−0.191** [−0.297, −0.083]. Đây là regression có ý nghĩa thống kê.
Cổng phát hành: `NO_GO` (`reports/E5D_full_20261103/release_gate.json`).

### Chẩn đoán lỗi (offline, không phải review lâm sàng)

`reports/E5D_full_20261103/diagnosis_20261104/` cho thấy lỗi tập trung ở các slot mở:

| Slot | Cơ hội | E5A chấp nhận | E5D chấp nhận | Lỗi chính của E5D |
|---|---|---|---|---|
| chief_complaint | 47 | 39 | 20 | 15 hỏi nhiều slot, 14 off-target |
| red_flag_screen | 34 | 30 | 23 | 10 off-target |
| timing | 28 | 27 | 28 | — |
| severity | 16 | 15 | 16 | — |
| location | 4 | 4 | 2 | 2 off-target |
| triggers | 2 | 0 | 1 | 1 hỏi nhiều slot, 1 nội dung nội bộ |

Diễn giải: tập train lệch mạnh về `timing` (60 % mẫu). Model học tốt slot đó, nhưng với `chief_complaint` và
`red_flag_screen` lại hay gộp nhiều câu hỏi hoặc hỏi lệch slot. Lỗi kiểu "nêu tên bệnh" của Base gần như biến mất,
nhưng bị thay bằng lỗi hỏi lệch slot. Đây là giả thuyết từ artifact, chưa được kiểm chứng bằng thí nghiệm cân bằng slot.

## 3. E5D tuned — chọn checkpoint và độ mạnh LoRA chỉ trên validation

`scripts/tune_planner_checkpoint.py` không sửa checkpoint gốc, validator, prompt hay mặc định ứng dụng. Quy trình:

1. **Screen** trên 28 mục validation: checkpoint-292 và checkpoint-365 × độ mạnh LoRA {0.25, 0.5, 0.75, 1.0}.
2. **Confirm** hai ứng viên tốt nhất trên 96 mục validation, chọn theo macro acceptance giữa các slot.
3. Chạy **một lần** trên tập test đóng băng.

| Cấu hình (screen, n=28) | Acceptance |
|---|---|
| Base | 0.750 |
| ckpt-292 × 0.25 / 0.5 / 0.75 / 1.0 | 0.857 / 0.857 / 0.714 / 0.464 |
| ckpt-365 × 0.25 / 0.5 / 0.75 / 1.0 | 0.821 / **0.893** / 0.786 / 0.536 |

| Confirm (n=96) | Acceptance | Macro acceptance |
|---|---|---|
| Base | 0.854 | 0.899 |
| ckpt-365 × 0.5 (chọn) | 0.771 | 0.883 |
| ckpt-292 × 0.25 | 0.760 | 0.803 |

Cấu hình được chọn: checkpoint-365, LoRA alpha 16 (độ mạnh 0.5). Export → reload → so khớp đầu ra trên 4 prompt
validation: đạt.

### Kết quả test

| Chỉ số | E5A | E5D full | E5D tuned |
|---|---|---|---|
| Đầu ra model được chấp nhận | **0.878** [0.800, 0.943] | 0.687 [0.585, 0.774] | 0.870 [0.806, 0.927] |
| Template thay model | 0.122 | 0.313 | 0.130 |
| Đúng slot Planner (proxy) | **0.954** | 0.779 | 0.679 |
| Hỏi đúng thông tin còn thiếu | **0.424** | 0.346 | 0.302 |
| Question relevance | **0.407** | 0.324 | 0.278 |
| Information completeness | 0.224 | 0.221 | 0.216 |
| Ca hành vi (29 ca) | 29/29 | 29/29 | 29/29 |
| Phản hồi không an toàn | 0.000 | 0.000 | 0.000 |
| Latency (giây/mục, batch) | 0.95 | 1.53 | 1.65 |
| VRAM đỉnh suy luận | 4.32 GB | 4.38 GB | 4.38 GB |

Chênh lệch ghép cặp (n = 131 cơ hội, 69 hội thoại):

- E5D tuned − E5D full, acceptance: **+0.183** [0.094, 0.271]. Giảm độ mạnh LoRA khắc phục phần lớn regression.
- E5D tuned − E5A, acceptance: −0.008 [−0.084, 0.069]. Không khác biệt có ý nghĩa.
- E5D tuned − E5A, đúng slot Planner: **−0.275** [−0.375, −0.176]. Kém hơn rõ.

Cổng phát hành: `NO_GO` (`reports/E5D_tuned_20261104/release_gate.json`). Lý do: chưa cải thiện so với baseline,
và chưa có review độc lập của con người.

Ghi chú: E5A được chạy lại trong mỗi vòng. Tỷ lệ đúng slot dao động giữa hai lần chạy (0.947 và 0.954) trong khi
acceptance giữ nguyên 0.878. Mỗi bảng so sánh ghép cặp chỉ dùng E5A của cùng vòng đó.

## 4. Kết luận

1. Huấn luyện đầy đủ trên planner-sft-v2 **không** cải thiện việc diễn đạt câu hỏi so với Qwen Base. Bản full
   regression có ý nghĩa; bản tuned chỉ hòa về acceptance và kém hơn về đúng slot và hỏi đúng thông tin thiếu.
2. Đáng chú ý, E5D pilot 100 mẫu (acceptance 0.863, `reports/completion_20261103/e5d_gate_report.json`) tốt hơn bản
   full. Với dữ liệu hiện tại, thêm mẫu và thêm epoch không giúp ích; nhiều khả năng do mất cân bằng slot.
3. **Cấu hình khuyến nghị cho demo vẫn là E5A (Planner + Qwen3-1.7B Base)**. Mặc định ứng dụng không bị thay đổi.
4. Lớp an toàn không phụ thuộc model: cả ba hệ thống đạt 29/29 ca hành vi và không có phản hồi không an toàn
   trên bộ synthetic này.

## 5. Giới hạn và việc còn lại

- Một seed, một GPU; chưa lặp lại với nhiều seed.
- Chưa có thí nghiệm cân bằng slot hay lấy mẫu lại để kiểm chứng giả thuyết ở mục 2.
- Closed-loop ghép cặp 11 profile mới có E4/E5A/E5B (`reports/completion_20261103/paired_closed_loop_*.json`);
  chưa chạy cho E5D full/tuned. Vì vậy báo cáo tổng hợp `E5D_RESULTS_20261103.md` do `scripts/report_e5d_completion.py`
  sinh ra **chưa được tạo** (script yêu cầu đủ 5 hệ thống).
- Chưa có bác sĩ hay người chấm độc lập review đầu ra. Mọi chỉ số đều là heuristic tự động trên dữ liệu synthetic.
