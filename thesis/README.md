# Báo cáo đồ án tốt nghiệp (LaTeX)

Bản LaTeX của báo cáo "Ứng dụng AI cho bài toán Y tế", dựng từ bản Claude Doc ngày 11/11/2026, cập nhật đến
24/11/2026: kho RAG 64 tài liệu, xếp hạng `score`, lớp giọng điệu SOUL, giao diện ba cột, 10 sơ đồ kiến trúc,
mục nghiên cứu liên quan, và bộ 67 ca kiểm thử đầu cuối chạy trên hệ thống thật.

## Biên dịch

Cần **XeLaTeX** (phông Unicode cho tiếng Việt).

- Overleaf: tải cả thư mục `thesis/` lên (gồm `figures/` và `generated/`), chọn Menu → Compiler → XeLaTeX, Main
  document `main.tex`.
- Máy này: dùng Tectonic (tự chạy lại cho đủ mục lục và tham chiếu):

```powershell
C:\Users\Lenovo\tools\tectonic\tectonic.exe -X compile main.tex
```

- TeX Live hoặc MiKTeX: `xelatex main.tex` hai lần.

Phông chính là Times New Roman nếu máy có, nếu không thì TeX Gyre Termes (có đủ dấu tiếng Việt).

## Cấu trúc

| Tệp | Nội dung |
|---|---|
| `main.tex` | Lớp tài liệu, định dạng trang, bìa, thứ tự chương |
| `chapters/00_front.tex` | Lời cam đoan, lời cảm ơn, tóm tắt |
| `chapters/00_abbrev.tex` | Danh mục từ viết tắt |
| `chapters/01`–`08` | Tám chương nội dung (sơ đồ vẽ bằng TikZ/pgfplots ngay trong chương) |
| `chapters/09_references.tex` | Tài liệu tham khảo |
| `chapters/10_appendix.tex` | Phụ lục A: lệnh tái lập |
| `chapters/11_appendix_tests.tex` | Phụ lục B: bộ ca kiểm thử đầu cuối |
| `figures/ui-*.png` | Ảnh chụp giao diện từ hệ thống thật (Qwen3-1.7B + RAG), 24/11/2026 |
| `generated/thesis_cases_*.tex` | Bảng kết quả kiểm thử, **sinh tự động**, không sửa tay |

## Tạo lại bảng kiểm thử

Chạy backend thật (ví dụ ở cổng 8002), rồi trong `qwen-rag-stack/backend`:

```powershell
python -m evals.evaluate_thesis_cases --url http://127.0.0.1:8002 --output reports/thesis_cases.json --latex ..\..\thesis\generated
```

Kết quả (24/11/2026): v1 trước sửa 57/67, sau sửa 67/67; bộ mới v2 (`--cases evals/thesis_cases_v2.json --tag _v2`)
29/32. Dùng `--tag` để bảng của các lần chạy không ghi đè nhau; không chạy lại v1 không tag, vì bảng đó là kết quả "trước sửa".

## Cần làm trước khi nộp

- Đối chiếu định dạng với quy định của trường (cỡ chữ 13pt, giãn dòng 1,5, lề trái 3,5 cm đang là giả định).
- Kiểm tra lại tài liệu tham khảo [1]–[5] và các mục kinh điển [13]–[18]; [8]–[12] đã đối chiếu trên PubMed, arXiv,
  ACL Anthology ngày 24/11/2026.
- Mọi số liệu lấy từ `qwen-rag-stack/docs/` và các lần chạy ghi trong kho mã; chưa có đánh giá của bác sĩ.
- Bản Claude Doc ngày 11/11 không còn là bản mới nhất; bản LaTeX này là nguồn chính.
