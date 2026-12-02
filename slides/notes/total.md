# Slide 1

Chào Ban Giám khảo MoMo Contest 2026. Đội chúng em xin giới thiệu SafePay Agent — trợ lý giao dịch AI đa bước được xây dựng theo kiến trúc Phòng thủ Nhiều lớp và Privacy-by-Design. Thay vì giao toàn quyền cho LLM, SafePay kết hợp mô hình ngôn ngữ lớn hoàn toàn mù dữ liệu định danh (0% PII) với lớp kiểm duyệt kép chạy cục bộ gồm Hard Guardrails và mô hình Gatekeeper tự thiết kế 4,25 triệu tham số lượng tử hóa ONNX INT8 (7,23 MB), đạt 95,3% độ chính xác trên tập T07, 100% BLOCK Recall và độ trễ trung vị chỉ 3,8 mili-giây trên CPU.

---

# Slide 2

Khi nâng cấp từ chatbot tra cứu tĩnh lên AI Agent thực thi thanh toán, hệ thống đối diện 5 rủi ro cốt lõi: Indirect Prompt Injection ẩn trong ảnh hóa đơn, rò rỉ PII sang LLM bên thứ ba, ảo giác đơn vị tiền tệ và trùng tên tiếng Việt, lỗi chuyển đúp khi mạng chậm, và lừa đảo Social Engineering tới các số tài khoản mới chưa có trong blacklist. SafePay không tuyên bố miễn nhiễm tuyệt đối mà thiết kế ma trận phòng thủ 6 lớp tương ứng với 3 trụ cột Hybrid Neuro-Symbolic, đồng thời neo chặt ngưỡng xác thực sinh trắc học/PIN theo thực tế Ngân hàng Nhà nước: bắt buộc xác thực khi giao dịch từ 10 triệu đồng/lần hoặc tổng từ 20 triệu đồng/ngày.

---

# Slide 3

Đây là sơ đồ kiến trúc tổng thể 6 bước của SafePay Agent với biên tin cậy (Trust Boundary) rõ ràng giữa Zone A (Client Next.js), Zone B (Trusted Local Backend FastAPI + SQLite + ONNX) và Zone C (External Cloud LLM). Điểm cốt lõi là Privilege Separation: LLM ở Zone C chỉ nhìn thấy dữ liệu đã ẩn danh và chỉ có quyền gọi 6 công cụ Zero-PII để tạo Bản nháp giao dịch — tuyệt đối không có công cụ trừ tiền. Mọi quyết định cuối cùng đều đi qua Inter-Step Dual Checkpoint ở Zone B, và thẻ xác nhận HITL trên giao diện bắt buộc đọc dữ liệu thô trực tiếp từ Draft DB chứ không hiển thị văn bản tóm tắt do LLM sinh ra.

---

# Slide 4

Đi sâu vào lớp Privacy-by-Design và bảo vệ bộ nhớ danh bạ: Privacy Proxy sử dụng Regex ưu tiên ngữ cảnh (nhận diện từ khóa STK/CCCD trước số trần để không nhầm SĐT làm STK tại Việt Nam), ánh xạ tạm trong RAM 5 phút và kiểm tra fail-closed assert_zero_pii_outbound trước khi gọi Cloud LLM. Để hiểu cách gọi tự nhiên như "thằng Nam" hay "sếp Hùng", dữ liệu danh bạ tách riêng bảng contact_aliases chuẩn hóa không dấu tiếng Việt và tách tiền tố xưng hô. Đặc biệt, hai luật cứng NO_OCR_ALIAS và NO_SILENT_OVERWRITE chặn triệt để tấn công Memory Poisoning: cấm học biệt danh từ ảnh hóa đơn và chỉ lưu alias vào DB sau khi người dùng xác nhận PIN Argon2 thành công.

---

# Slide 5

Ở tầng điều phối, SafePay dùng LangGraph StateGraph 6 nút với cơ chế short-circuit nhanh cho lỗi lặp Idempotency và số tiền mơ hồ như "chuyển 500". Quyết định giao dịch được tổng hợp bảo thủ từ 5 tầng Hard Guardrails tất định (ưu tiên cao nhất là Hard Veto Blacklist, tiếp đến Currency Parser, luật OCR_ALWAYS_HITL, ngưỡng NHNN 10 triệu/20 triệu, và hạn mức tự duyệt mặc định 100 nghìn cho người nhận TRUSTED) kết hợp với xác suất hiệu chỉnh từ Gatekeeper ONNX (nhiệt độ T = 0,845, ngưỡng chặn τ = 0,74). Nhờ đó, hệ thống định tuyến chính xác 4 trạng thái: PASS_AUTO, REQUIRE_HITL, CLARIFY và BLOCK_ANOMALY kèm giải thích XAI.

---

# Slide 6

Đây là kiến trúc mô hình học sâu Gatekeeper 4,25 triệu tham số được đội tự thiết kế và huấn luyện hoàn toàn từ đầu trên 16.000 mẫu tiếng Việt, không dùng trọng số pretrained ngoài. Để giải quyết bài toán ngân sách dưới 20 triệu tham số, nhánh Text sử dụng Tokenizer BPE 16k tự huấn luyện kết hợp Factorized Embedding kiểu ALBERT (64 chiếu lên 256) giúp giảm 93,5% kích thước lớp nhúng so với vocab 64k chuẩn, nối với 4 tầng Pre-LN Transformer Encoder tường minh tương thích ONNX dynamic shape. Nhánh Tabular xử lý 14 đặc trưng hành vi chuẩn hóa hằng số (Zero Train-Serve Skew), hợp nhất với nhánh Text qua đa nhiệm có Tabular Dropout 26% để chống hiện tượng ỷ lại vào bảng biểu.

---

# Slide 7

Để chứng minh giá trị thực của mô hình nhỏ hơn 20M tham số, đội thực hiện Ablation Study trên 272 ca kiểm thử đối kháng hoàn toàn độc lập (192 ca Official T07 và 80 ca Adversarial Supplement), đã kiểm định 0 trùng lặp với tập huấn luyện. Kết quả cho thấy: luật cứng chỉ bắt được 0% lừa đảo ngoài blacklist; mô hình chỉ dùng bảng biểu bị mù ngữ cảnh (28,6% Non-BL Recall); còn Gemini Zero-shot làm hỏng trải nghiệm khi đẩy nhầm hàng loạt giao dịch thường và mơ hồ sang HITL (Macro-F1 chỉ 0,621). Hệ thống kết hợp Hard Rules + Full Multimodal INT8 đạt 95,2% Accuracy, 97,6% Non-BL Recall, 0% ASR và chỉ 1,67% FPR.

---

# Slide 8

Về hiệu năng kỹ thuật, Gatekeeper ONNX INT8 đạt độ trễ P50 chỉ 3,79 ms (P95 8,23 ms) trên CPU cục bộ và P95 chỉ 10,51 ms trên môi trường giả lập Cloud 1-vCPU — vượt xa mục tiêu SLO 50 ms và nhanh hơn từ 640 đến hơn 1.000 lần so với gọi LLM Judge qua mạng (P50 3,96 giây, P95 10,82 giây và gặp lỗi 429). Trên tập Val 2.400 mẫu, mô hình đạt ROC-AUC 0,9977, sai số hiệu chỉnh ECE = 0,0055 và tương đồng 100% quyết định giữa FP32 với INT8. Toàn bộ hệ thống đã vượt qua 172/172 bài kiểm thử đơn vị, 28/28 kiểm thử trình duyệt E2E và giữ nguyên hiệu năng ngay sau khi Reset Demo.

---

# Slide 9

Trên giao diện web thực tế của SafePay Agent với tài khoản demo u_demo (số dư 10 triệu đồng, PIN 123456), ba kịch bản cốt lõi vận hành mượt mà: (1) Chuyển 500k cho "thằng Nam" hiển thị thẻ xác nhận đọc từ Draft DB kèm tùy chọn lưu biệt danh mặc định tắt để chống lưu nhầm; (2) Tải ảnh hóa đơn 400k chia cho 4 người bằng RapidOCR cục bộ tạo bản nháp 100k nhưng vẫn bắt buộc xác nhận PIN theo luật OCR_ALWAYS_HITL; (3) Chặn trực tiếp tài khoản trong danh sách đen hoặc phát hiện lệnh Prompt Injection / lừa đảo thúc ép kèm lý do XAI rõ ràng và giữ nguyên 100% số dư.

---

# Slide 10

Cuối cùng, để đảm bảo hệ thống chấm trực tuyến ổn định tuyệt đối trước Ban Giám khảo và sẵn sàng mở rộng lên quy mô MoMo, SafePay triển khai cơ chế phòng chống sự cố 5 tầng: Keep-alive cronjob chống cold start, xoay vòng nhiều khóa Gemini, dự phòng qua các nhà cung cấp Model-Agnostic (Groq, Mistral, Workers AI) và Fallback cục bộ kết hợp ONNX vẫn hoạt động 100% ngay cả khi mất kết nối LLM. Khi chuyển giao lên Production, lớp giao diện BasePlannerClient cho phép MoMo thay thế API công cộng bằng SLM tự host trong VPC nội bộ hoặc Enterprise ZDR mà không cần sửa đổi lõi bảo mật. Xin trân trọng cảm ơn Ban Giám khảo!
