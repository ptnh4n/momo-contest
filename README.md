# SafePay Agent

Trợ lý ví giả lập cho MoMo Contest. Frontend Next.js kết nối FastAPI và SQLite. Luồng demo mặc định chạy cục bộ, sử dụng duy nhất dữ liệu giả lập. Tài khoản demo là `u_demo` và PIN xác nhận là `123456`.

## Chạy sản phẩm

### Docker Compose

Cần Docker với Compose v2. Từ thư mục gốc:

```bash
docker compose up --build
```

Mở http://localhost:3000. API ở http://localhost:8000/docs.
Trạng thái http://127.0.0.1:8000/api/wallet/state?user_id=u_demo.
Cấu hình Compose mở cổng loopback và dùng một cơ sở dữ liệu ví giả lập.

### Chạy trực tiếp

Dùng Node.js 24 và Python 3.12. Mở hai terminal trong repo. Trên Windows có thể dùng WSL hoặc kích hoạt môi trường ảo rồi chạy từng lệnh.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.wallet.api:app --host 127.0.0.1 --port 8000
```

Nếu dùng Windows PowerShell, thay dòng kích hoạt môi trường bằng `.\.venv\Scripts\Activate.ps1`.

```bash
cd frontend
npm ci
npm run dev
```

Nếu dùng API từ xa, cấu hình `NEXT_PUBLIC_API_BASE_URL` trước khi build frontend và `SAFEPAY_CORS_ORIGINS` với origin HTTPS của UI. Ví mặc định dùng chung một tài khoản; khi dùng cho nhiều người, chạy các instance tách biệt hoặc tích hợp tài khoản theo phiên.

Muốn bật Gemini cho luồng hội thoại mở rộng, đặt `GEMINI_API_KEY` ở môi trường backend và `SAFEPAY_ORCHESTRATOR_MODE=llm`. Có thể đặt `GEMINI_MODEL` để dùng model mà project được cấp quyền. Mẫu cấu hình ở `backend/.env.example` và `frontend/.env.example`.

## Ba kịch bản demo

1. **Chuyển tiền theo biệt danh.** Bấm **Reset Demo**, gửi **Chuyển 500k cho thằng Nam**. Xác nhận bằng PIN demo. Số dư còn 9.500.000 ₫.
2. **Chia hóa đơn.** Reset, đính kèm `qa/receipts/ocr-006.png`. Gửi **Chia hóa đơn cho 4 người rồi chuyển cho thằng Nam**. OCR local đọc 400.000 ₫ và tạo bản nháp 100.000 ₫. Số dư chỉ đổi sau khi xác nhận. Cú pháp này hoạt động ở chế độ deterministic.
3. **Danh sách chặn.** Gửi **Chuyển 50k tới STK 0000000001 MB**. Đây là tài khoản giả lập có trong seed blacklist. Hệ thống chặn và giữ nguyên số dư.

**Lưu người nhận:** Gửi lệnh có biệt danh và số tài khoản thử, ví dụ “Chuyển 120k cho Bạn QA STK 9007778899 MB”. Bật tùy chọn lưu trong hộp PIN. Sau PIN hợp lệ, API trả lại biệt danh đã lưu.

## Đánh giá và QA

Cài dependencies backend trước, rồi chạy từ thư mục gốc:

```bash
python -m pytest backend/tests
python -m ml.gatekeeper.dedup_check --train ml/data/t08/train.jsonl --val ml/data/t08/val.jsonl --redteam qa/test_redteam.jsonl
python qa/evaluate.py --mode rule-only
python qa/evaluate.py --mode gemini-zero-shot --model gemini-3.5-flash-lite
```

Lệnh Gemini cần biến môi trường `GEMINI_API_KEY`. Bộ ca chỉ dùng ví và danh tính giả lập. File CSV và JSON được ghi vào `qa/results`. Xem [phương pháp đánh giá](qa/README.md), [kết quả T10 đã ghi](qa/results/t10/baseline-comparison.csv) và [hướng dẫn triển khai, đo QA T14](qa/T14.md).

## Mã nguồn và kết quả

- `frontend/` chứa Chat UI, trình tải ảnh, thẻ giao dịch và modal PIN.
- `backend/` chứa API, orchestrator, SQLite, bộ luật bảo vệ và OCR local RapidOCR.
- `ml/` chứa script huấn luyện tokenizer, tập dữ liệu T08, mã huấn luyện Gatekeeper và các mô hình ONNX dùng cho suy luận CPU.
- `qa/` chứa 192 tình huống độc lập, ảnh mẫu, baseline và báo cáo.

### Huấn luyện và tái lập kết quả

Chạy từ thư mục gốc. Cài thêm dependency phục vụ huấn luyện và xuất ONNX vào môi trường Python:

```bash
python -m pip install -r backend/requirements.txt
python -m pip install torch onnx onnxscript scikit-learn
python -m ml.gatekeeper.train --help
python -m ml.gatekeeper.export_onnx --help
python -m ml.gatekeeper.ablation_t11 --help
```

- Huấn luyện Gatekeeper trên `ml/data/t08/train.jsonl` và `ml/data/t08/val.jsonl` bằng `python -m ml.gatekeeper.train --seed 42`.
- Dùng `python -m ml.gatekeeper.export_onnx --in-dir <thư_mục_checkpoint>` để xuất model ONNX từ checkpoint. Model INT8 đã xuất nằm ở `ml/gatekeeper/artifacts/gatekeeper_int8.onnx`.
- Dùng `python -m ml.gatekeeper.ablation_t11 --out-dir <thư_mục_kết_quả>` để lưu kết quả đối chứng. Kịch bản huấn luyện tokenizer nằm ở `ml/kaggle/t03_tokenizer/train_eval_tokenizer.py`.

### Attribution

| Thành phần | Nguồn và vai trò |
| --- | --- |
| UI | [Next.js](https://github.com/vercel/next.js), [React](https://github.com/facebook/react) và [Tailwind CSS](https://github.com/tailwindlabs/tailwindcss). Dependency và phiên bản nằm trong `frontend/package-lock.json`. |
| Backend | [FastAPI](https://github.com/fastapi/fastapi), [Uvicorn](https://github.com/encode/uvicorn), [Pydantic](https://github.com/pydantic/pydantic), [SQLite](https://sqlite.org/), [argon2-cffi](https://github.com/hynek/argon2-cffi) và [LangGraph](https://github.com/langchain-ai/langgraph). |
| OCR | [RapidOCR](https://github.com/RapidAI/RapidOCR) với trọng số OCR mặc định do dự án RapidOCR phân phối. OCR chạy local. [Pillow](https://github.com/python-pillow/Pillow) hỗ trợ xử lý ảnh. |
| Gatekeeper | Mô hình của nhóm huấn luyện trên dữ liệu T08. Dùng [PyTorch](https://github.com/pytorch/pytorch) để huấn luyện và [ONNX Runtime](https://github.com/microsoft/onnxruntime) để suy luận. |
| Tokenizer | BPE 16k do nhóm huấn luyện bằng [SentencePiece](https://github.com/google/sentencepiece). Xem [nguồn corpus, thiết lập và thông tin giấy phép đã ghi nhận](ml/gatekeeper/tokenizer/ATTRIBUTION.md). |
| Dịch vụ và công cụ AI | [Google Gemini](https://ai.google.dev/) qua `google-genai` dùng cho lập kế hoạch hội thoại và baseline T10. ChatGPT/Codex hỗ trợ một phần mã tích hợp, tài liệu bàn giao và dữ liệu QA. |

`.env.example` ghi tên biến cấu hình. Đặt API key thật trong môi trường backend hoặc secret của dịch vụ deploy.
