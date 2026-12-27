# Triển khai MedAI bằng Docker

```
Internet ─┬─80/443──────────────> edge (Caddy: HTTPS, HSTS, CSP, rate limit, /assets tĩnh)
          └─Cloudflare Tunnel ──>   ├── /api, /health, /ready ──> backend:8000 (FastAPI + Qwen3 + RAG)
            (tuỳ chọn)              └── còn lại ───────────────> web:3000 (Vinext SSR)
```

Chỉ `edge` mở cổng ra ngoài. Trình duyệt gọi API cùng origin (frontend build với
`NEXT_PUBLIC_MEDDIES_API_URL=/`), nên không cần CORS.

| File | Vai trò |
| --- | --- |
| `backend/Dockerfile` | Python 3.11, torch CPU hoặc CUDA (`TORCH_INDEX_URL`), mã `app/` + `training/`, chỉ mục RAG `data/rag_index` |
| `Dockerfile` (target `web`) | Build Vinext, chạy `vinext start` cổng 3000 |
| `Dockerfile` (target `edge`) | Caddy + plugin `caddy-ratelimit`, `deploy/Caddyfile`, file tĩnh `dist/client` |
| `docker-compose.yml` | `backend`, `web`, `edge`; `tunnel` (profile `tunnel`) cho Cloudflare quick tunnel |
| `docker-compose.gpu.yml` | Ghi đè: torch cu128 + cấp GPU NVIDIA cho backend |
| `.env.docker.example` | Biến cấu hình (domain, model, cache, JWT) |

**Model:** `MEDDIES_MODEL_PROVIDER=transformers` (Qwen thật) **bắt buộc GPU NVIDIA** — luôn
thêm `-f docker-compose.gpu.yml`. Image CPU chỉ chạy chế độ demo
`MEDDIES_MODEL_PROVIDER=stub` + `MEDDIES_RAG_ENABLED=false`.

Mọi lệnh chạy trong thư mục `qwen-rag-stack`, sau khi `Copy-Item .env.docker.example .env.docker`.

## 1. Qwen thật trên GPU

Cần NVIDIA Container Toolkit (Linux) hoặc Docker Desktop + WSL2 (Windows). Kiểm tra:
`docker run --rm --gpus all python:3.11-slim-bookworm nvidia-smi`.

```powershell
docker compose --env-file .env.docker -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose logs -f backend
```

- Đã có model trong cache Hugging Face của máy: đặt `HF_CACHE_DIR` tới thư mục đó
  (ví dụ `C:/Users/<bạn>/.cache/huggingface`) cùng `MEDDIES_LOCAL_FILES_ONLY=true`,
  `HF_HUB_OFFLINE=1` — không tải lại.
- Chưa có: để trống `HF_CACHE_DIR`, lần đầu tải Qwen3-1.7B + BGE-M3 (~6 GB) vào volume `hf-cache`.
- Qwen3-1.7B bf16 dùng ~4 GB VRAM; embedding BGE-M3 chạy CPU để vừa GPU 8 GB.
- `/ready` trả `model: true, rag: true` khi xong.

### 1b. Backend chạy ngoài Docker (conda env `meddies-health-ai`)

Khi máy đã có conda env với torch CUDA, chạy backend trực tiếp trên máy và chỉ đóng
gói `web` + `edge` (+ `tunnel`) bằng Docker — không cần build image backend GPU:

```powershell
$env:MEDDIES_PYTHON = "$env:USERPROFILE\anaconda3\envs\meddies-health-ai\python.exe"
$env:MEDDIES_API_PORT = "8002"
$env:MEDDIES_BEHIND_PROXY = "1"
node scripts/start-backend.mjs --baseline
```

`--baseline` dùng `backend/configs/local-baseline.env` (Qwen3-1.7B, RAG, chạy offline từ
cache Hugging Face của máy). Uvicorn chỉ nghe `127.0.0.1`. Trong `.env.docker` đặt
`MEDDIES_API_UPSTREAM=host.docker.internal:8002`, rồi:

```powershell
docker compose --env-file .env.docker --profile tunnel up -d --no-deps web edge tunnel
```

## 2. Demo không cần GPU

`MEDDIES_MODEL_PROVIDER=stub`, `MEDDIES_RAG_ENABLED=false` trong `.env.docker`, rồi
`docker compose --env-file .env.docker up -d --build`.

## 3. Đưa lên web

### a. Cloudflare Tunnel (không cần server/tên miền)

```powershell
docker compose --env-file .env.docker -f docker-compose.yml -f docker-compose.gpu.yml --profile tunnel up -d
docker compose logs tunnel
```

Link công khai `https://<tên-ngẫu-nhiên>.trycloudflare.com` nằm trong log `tunnel`. Giữ
`MEDDIES_DOMAIN=localhost`. Lưu ý: máy phải bật thì web mới chạy; link đổi mỗi lần
khởi động lại `tunnel`; quick tunnel không có cam kết uptime. Mọi khách đi qua cùng
container tunnel nên giới hạn theo IP của Caddy trở thành giới hạn chung — giới hạn
toàn cục 120 request/phút và 20 lượt tư vấn/phút. Dừng: `docker compose stop tunnel`.

### b. VPS có tên miền

1. VPS Linux có GPU NVIDIA (hoặc chạy demo stub), Docker + NVIDIA Container Toolkit.
2. Trỏ bản ghi DNS A của domain về IP server; mở cổng 80 và 443.
3. `.env.docker`: `MEDDIES_DOMAIN=medai.ten-mien.vn`, `ACME_EMAIL=email-that`, `HTTP_PORT=80`, `HTTPS_PORT=443`.
4. Lệnh ở mục 1 — Caddy tự xin chứng chỉ Let's Encrypt.

## 4. Adapter LoRA

`./backend/models` được mount chỉ-đọc vào `/srv/backend/models`. Đặt
`MEDDIES_MODEL_PATH=models/<thư-mục-adapter>` rồi khởi động lại backend.
Để trống = E5A Base (cấu hình khuyến nghị).

## 5. Vận hành

```powershell
docker compose ps
docker compose logs -f edge
docker compose --env-file .env.docker up -d --build web edge
docker compose down
```

`docker compose down -v` xoá volume cache model (`hf-cache`) và chứng chỉ Caddy — chỉ dùng
khi chắc chắn. Cache gắn qua `HF_CACHE_DIR` là thư mục của máy, không bị xoá.

## Lưu ý

- Backend chỉ nhận kết nối trong mạng compose, nên `--forwarded-allow-ips "*"` tin header
  `X-Forwarded-For` do Caddy đặt. Không publish cổng 8000 ra ngoài.
- Trên Docker Desktop (Windows/macOS), Caddy có thể thấy IP gateway thay vì IP thật của
  client; trên Linux server thì đúng IP (trừ khi đi qua tunnel).
- Hạn mức theo bệnh nhân và idempotency nằm trong RAM một worker; muốn nhiều replica cần Redis.
- Lịch sử hội thoại chỉ lưu trong trình duyệt người dùng (localStorage, tự xoá sau 24 giờ);
  server không lưu hội thoại.
