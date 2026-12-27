# E5D và ứng dụng hỏi bệnh — tái lập

Ứng dụng chính: `qwen-rag-stack/app` → FastAPI `backend/app/main.py`.
Safety Router → DST → Planner → Qwen JSON → validator → câu hỏi hoặc tổng hợp bất định.
RAG chỉ chạy cho thông tin y khoa/tổng hợp, không chặn router cấp cứu.
Gemini ở thư mục gốc là bản tham khảo, không tham gia luồng này.

## Chạy trên Windows

Từ `qwen-rag-stack/`, dùng môi trường backend đã cài dependencies trong `backend/pyproject.toml`.
Resolver tìm cả `.venv`/`.venv-4060` trong thư mục app lẫn repository; không cần auto-activate venv.
Có thể đặt `MEDDIES_PYTHON` trỏ tới Python đã có FastAPI, PyTorch CUDA và Transformers.

```powershell
npm.cmd run backend:demo   # terminal 1: stub công khai, không dùng GPU
npm.cmd run dev:win        # terminal 2: http://localhost:5173
npm.cmd run smoke:local    # terminal 3: HTTP demo
node scripts/smoke-unavailable.mjs
```

Để chạy Qwen thật, dừng demo và chạy:

```powershell
$env:MEDDIES_MODEL_PROVIDER = 'transformers'
$env:MEDDIES_MODEL_PATH = '' # E5A Base; điền adapter chỉ khi muốn kiểm tra adapter đó
$env:MEDDIES_LOCAL_FILES_ONLY = 'true'
$env:MEDDIES_RAG_ENABLED = 'false' # bật sau khi đã ingest nguồn và cấu hình đúng index/cache
npm.cmd run backend:win
```

`/ready` cho biết model thực sự nạp và identity; UI không suy ra readiness từ một câu trả lời guardrail.
Thiếu model/adapter: câu hỏi trả 503; không tự chuyển nhà cung cấp. Router vẫn xử lý cấp cứu.
Khi bật `MEDDIES_ALLOW_TEMPLATE_FALLBACK=true`, API hiển thị rõ câu hỏi từ template.

HTTP model smoke yêu cầu adapter theo mặc định. Để kiểm tra Base:

```powershell
$env:SMOKE_EXPECT_ADAPTER = 'false'
npm.cmd run smoke:model
```

Để xác minh pilot E5D: đặt `MEDDIES_MODEL_PATH=models/E5D_pilot_20261103/final_adapter`,
khởi động lại API, bỏ `SMOKE_EXPECT_ADAPTER` hoặc đặt `true`, chạy smoke. Đó là kiểm tra
adapter thực, không có nghĩa adapter được promote. Mặc định nghiên cứu vẫn E5A khi chưa
có kết quả tốt hơn và review độc lập.

Có thể chạy một lệnh tự khởi động API tạm, xác minh adapter và dọn process (cần frontend đang chạy):
`node scripts/smoke-model-session.mjs --adapter models/E5D_pilot_20261103/final_adapter backend/reports/NEW_http_model.json`.

## Test không cần GPU

```powershell
npm.cmd run backend:test
npm.cmd run test:win
node scripts/backend-task.mjs -m evals.evaluate_safety --output reports/NEW_safety.json
node scripts/backend-task.mjs -m evals.evaluate_dst --output reports/NEW_dst.json
```

Linux: tạo/cài Python env bằng `pip install -e '.[dev]'` từ `backend/`, chạy `python -m pytest`;
từ app chạy `npm run typecheck`, `npm run test:unit`, `npm run build` và `npm run dev`.
Chạy API bằng `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
Các lệnh Python bên dưới dùng được trên cả Windows/Linux khi chạy từ `backend/`.

## Dataset, smoke và pilot GPU

Nguồn Meddies Vietnamese revision `05428709a7572f6f0d4aa5045e6ba255fa85af51`, CC BY-NC 4.0,
synthetic; cần có sẵn frozen source và split manifest theo [DATASET.md](DATASET.md).
Không tạo lại split. Không dùng test làm nhãn SFT. Các thư mục output mới phải chưa tồn tại.

```powershell
python -m training.data.prepare_planner_sft --version planner-sft-v2 --output data/processed/vietnamese_planner_sft_v2 --max-conversations 10000
python -m scripts.prepare_planner_review --prepared data/processed/vietnamese_planner_sft_v2 --output reports/NEW_planner_review.csv
python -m scripts.audit_planner_sft --prepared data/processed/vietnamese_planner_sft_v1 data/processed/vietnamese_planner_sft_v2 --runs reports/benchmark/release_20261031_E5A reports/benchmark/release_20261031_E5C --output reports/NEW_data_audit.json
python -m training.train_stage1 --config training/configs/medical_planner_sft_v2.yaml --smoke-test --max-train-samples 32 --max-eval-samples 8 --output-dir models/NEW_E5D_smoke
python -m training.train_stage1 --config training/configs/medical_planner_sft_v2.yaml --max-train-samples 100 --max-eval-samples 32 --eval-steps 2 --save-steps 2 --output-dir models/NEW_E5D_pilot
python -m evals.benchmark_dialogue --backend guided --experiment E5D --adapter models/NEW_E5D_pilot/final_adapter --run-name NEW_E5D --conversations 100 --max-turn 3 --batch-size 2 --local-files-only
python -m evals.compare_runs reports/benchmark/release_20261031_E5A reports/benchmark/release_20261031_E5B reports/benchmark/release_20261031_E5C reports/benchmark/NEW_E5D --output reports/NEW_comparison.md
python -m evals.release_gate --evidence reports/NEW_comparison.json --candidate E5D --output reports/NEW_gate.json
```

Closed-loop: chạy `python -m evals.closed_loop_dialogue --backend guided [--adapter PATH] --output reports/NEW_loop.json`
cho Base, E3, E5C và E5D; bỏ `--backend guided` để lấy E4. Bộ 107 profile cố định chỉ trả lời
từ trường `answers`; câu không biết dừng, không tạo thêm dữ kiện. Không sửa profile để tăng điểm.
Pilot ghép cặp dùng fixture 11 profile đã có từ vòng E5C:
thêm `--cases reports/closed_loop_e5c_cases_20261031.json` cho cả năm hệ thống.
Báo cáo giữ riêng kết quả 107 profile E4/E5D và đối chứng 11 profile để không trộn mẫu số.

RAG thực với index source-checked đã tạo:

```powershell
python -m scripts.check_source_retrieval --index data/rag_index/source_checked_live_20261031 --cache-dir ../../.uv-cache/sentence-transformers --local-files-only --output reports/NEW_retrieval.json
```

Đây chỉ là smoke với hai excerpt, không đo clinical retrieval recall hay thẩm định nội dung y khoa.
Trên máy mới, ingest theo [PLANNER_GUIDED.md](PLANNER_GUIDED.md); cần tải BGE-M3 lần đầu.

## Ghi bằng chứng và giới hạn

Từ app: `node scripts/record-command.mjs backend/reports/NEW/step.json node scripts/backend-task.mjs <Python args>`
(hoặc `... npm run test:win`). Receipt ghi command, cwd, commit, hash source, stdout/stderr,
exit code thật, thời gian và hash log; không ghi biến môi trường/bí mật.
Không ghi đè receipt, checkpoint, benchmark hoặc artifact lịch sử. Adapter lớn giữ local và
được định danh bằng SHA256 trong báo cáo, không đưa weights vào Git.

Không nhập dữ liệu bệnh nhân thật trong demo. Phiên lưu trong tab bằng sessionStorage,
xóa bằng “Cuộc trò chuyện mới”, hết hạn sau 8 giờ không hoạt động. API không bật log nội dung.
Không có review bác sĩ hoặc bộ nhãn lâm sàng độc lập: không gọi các chỉ số tự động là
độ chính xác chẩn đoán. Browser QA bị chặn phải ghi là chưa thực hiện, không thay bằng tuyên bố đã quan sát UI.
