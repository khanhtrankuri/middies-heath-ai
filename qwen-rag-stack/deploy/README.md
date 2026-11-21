# Triển khai sau Caddy (port 443)

> Cách nhanh nhất: cả stack (Caddy + web + backend) bằng `docker compose` — xem [DOCKER.md](DOCKER.md).

```
Internet ──443/80──> Caddy ──/api, /health, /ready──> uvicorn 127.0.0.1:8000 (FastAPI + middleware)
                       ├──/assets/*──> file tĩnh dist/client
                       └──còn lại────> vinext start 127.0.0.1:3000
```

## 1. Caddy — `deploy/Caddyfile`

| Chức năng | Cách làm |
| --- | --- |
| TLS tự động | Automatic HTTPS của Caddy: tự xin/gia hạn chứng chỉ, :80 chuyển hướng sang :443 |
| HSTS | `Strict-Transport-Security: max-age=31536000; includeSubDomains` |
| CSP + security headers | CSP, `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, COOP/CORP; xoá `Server` |
| Giới hạn theo IP | `rate_limit` (plugin caddy-ratelimit): 20 POST/phút/IP cho consultation, 120 request/phút/IP cho `/api/*`. `/docs`, `/openapi.json` chỉ mở cho `MEDDIES_ADMIN_CIDRS` |
| Request-ID | Caddy gắn `X-Request-ID` = UUID cho mỗi request; backend trả lại header này |
| Phục vụ static | `/assets/*` đọc thẳng từ `dist/client`, cache 1 năm (tên file có hash) |

Caddy chuẩn không có `rate_limit`, nên cần bản build có plugin:

```bash
docker build -f deploy/Dockerfile.caddy -t medai-caddy deploy
```

```bash
docker run -d --name medai-caddy --network host -e MEDDIES_DOMAIN=medai.example.vn -e ACME_EMAIL=admin@example.vn -e MEDDIES_STATIC_ROOT=/srv/medai/dist/client -v /srv/medai/dist/client:/srv/medai/dist/client:ro -v caddy_data:/data medai-caddy
```

`--network host` để Caddy thấy IP thật của client và gọi được 127.0.0.1. Kiểm tra cú pháp trước khi chạy:

```bash
docker run --rm -e MEDDIES_DOMAIN=localhost medai-caddy caddy validate --config /etc/caddy/Caddyfile
```

## 2. Backend sau proxy

Script local dùng `--no-proxy-headers`. Sau Caddy phải tin **đúng** Caddy, nếu không mọi
client chung một IP 127.0.0.1 và hạn mức theo IP mất tác dụng:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --proxy-headers --forwarded-allow-ips 127.0.0.1
```

Thêm `https://<domain>` vào `MEDDIES_CORS_ORIGINS` và build frontend với
`NEXT_PUBLIC_MEDDIES_API_URL=https://<domain>` (cùng origin, khớp CSP `connect-src 'self'`).

## 3. Middleware backend — `backend/app/security.py`

Thứ tự một request đi qua: Request-ID → CORS → giới hạn IP/body (`request_limits.py`)
→ JWT + RBAC + phạm vi bệnh nhân → Idempotency-Key → hạn mức theo bệnh nhân → route.

| Chức năng | Hành vi |
| --- | --- |
| JWT | HS256, bắt buộc `exp`, kiểm `iss`/`aud`, chỉ nhận `alg: HS256`. Bật bằng `MEDDIES_API_AUTH_MODE=jwt` + `MEDDIES_JWT_SECRET` (≥ 32 byte). Mặc định `disabled` để demo local chạy như cũ |
| RBAC BN/BS/ĐD | `role` ∈ `patient`, `doctor`, `nurse`. Triage và consultation: cả ba vai trò; `rag/search`: chỉ BS/ĐD. Endpoint `/api/` chưa khai báo quyền bị chặn (403) |
| Phạm vi bệnh nhân | BN luôn bị gắn vào `patient_id` trong token. BS/ĐD phải gửi `X-Patient-ID`, và bệnh nhân đó phải nằm trong `patient_ids` của token. Kết quả nằm ở `request.state.patient_id` |
| Request-ID | Nhận `X-Request-ID` hợp lệ (8–128 ký tự `[A-Za-z0-9._:-]`) hoặc tự tạo; luôn trả về trong response và ghi vào log lỗi |
| Idempotency-Key | Áp dụng cho POST triage/consultation. Gửi lại cùng key + cùng body → trả lại response cũ (`Idempotent-Replayed: true`), không gọi mô hình lần nữa. Cùng key khác body/bệnh nhân → 422; request đầu chưa xong → 409. Lỗi 5xx/408/429 không được lưu |
| Giới hạn theo BN | `MEDDIES_RATE_PATIENT_CONSULTATION` (mặc định 10) và `MEDDIES_RATE_PATIENT_TRIAGE` (60) request/bệnh nhân/cửa sổ, tính cả khi BS/ĐD thao tác thay |
| RLS `patient_id` | `deploy/postgres/001_patient_rls.sql`: bật và ép RLS, policy theo `current_setting('app.patient_id')`. Backend đặt giá trị này mỗi transaction từ `request.state.patient_id` |

Cấp token thử (cùng secret với backend):

```bash
python scripts/issue_dev_token.py --role doctor --patient-ids BN001,BN002
```

## Giới hạn còn lại

- Chưa có dịch vụ đăng nhập cấp token thật; frontend hiện chưa gửi `Authorization`,
  nên chế độ `jwt` dành cho client API/tích hợp cho tới khi có trang đăng nhập.
- Hạn mức theo bệnh nhân và kho idempotency nằm trong RAM từng process; nhiều worker
  cần Redis hoặc tương đương.
- Dự án chưa có database; file SQL RLS chưa được chạy trên PostgreSQL thật.
- Caddyfile chưa được `caddy validate` trên máy này (Docker chưa chạy).
