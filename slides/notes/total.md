# Slide 1

Chào Ban Giám khảo MoMo Contest 2026. Đội chúng em xin giới thiệu SafePay Agent — trợ lý giao dịch AI đa bước được xây dựng theo kiến trúc 3 lớp phòng thủ và Privacy-by-Design. Thay vì giao quyền trực tiếp cho LLM, SafePay kết hợp LLM Planner không thấy dữ liệu định danh (0% PII trên tập test của đội) với lớp kiểm duyệt kép chạy cục bộ gồm Hard Guardrails và mô hình Gatekeeper tự huấn luyện 4,25 triệu tham số (ONNX INT8, 7,23 MB), đạt 95,2% độ chính xác trên 272 ca kiểm thử độc lập, 98,0% BLOCK Recall và độ trễ P50 chỉ 3,8 mili-giây trên CPU mà không phụ thuộc API ngoài.

---

# Slide 2

Khi đưa AI Agent vào thanh toán, hệ thống đối mặt với 5 rủi ro cốt lõi: prompt injection ẩn trong ảnh hóa đơn, rò rỉ PII sang LLM bên thứ ba, mơ hồ ngữ cảnh và đơn vị tiền tiếng Việt, chuyển đúp khi mạng chậm, và lừa đảo xã hội ngoài danh sách đen. SafePay không tuyên bố miễn nhiễm tuyệt đối, mà thiết kế ma trận phòng thủ 6 lớp chống chiếm quyền điều khiển qua prompt injection. Mọi lệnh chuyển tiền hợp lệ trong hệ thống đều chỉ tạo bản nháp và bắt buộc xác thực PIN/HITL — không tự động trừ tiền; với giao dịch vượt 10 triệu đồng/lần hoặc tổng vượt 20 triệu đồng/ngày theo Thông tư 50/2024/TT-NHNN (kế thừa Quyết định 2345), hệ thống kích hoạt thêm bước xác thực sinh trắc học.

---

# Slide 3

Đây là luồng xử lý 6 bước phân tách rõ 3 vùng tin cậy: Zone A (Client Next.js), Zone B (Biên tin cậy cục bộ FastAPI + SQLite + ONNX) và Zone C (Cloud LLM). Điểm mấu chốt là tách biệt đặc quyền: LLM ở Zone C chỉ nhận văn bản đã ẩn danh và chỉ có quyền gọi 6 công cụ Zero-PII để tạo bản nháp — LLM không có quyền trừ tiền. Mọi lệnh hợp lệ đều đi qua lớp kiểm duyệt kép cục bộ ở Zone B để định tuyến 3 trạng thái: REQUIRE_HITL, CLARIFY hoặc BLOCK_ANOMALY. Trên giao diện, thẻ xác nhận HITL đọc trực tiếp dữ liệu gốc từ Draft DB chứ không lấy text tóm tắt của LLM.

---

# Slide 4

Về Privacy-by-Design và bảo vệ bộ nhớ: Privacy Proxy sử dụng Regex ưu tiên ngữ cảnh (nhận diện STK/CCCD trước số trần để tránh nhầm SĐT làm STK tại Việt Nam), ánh xạ tạm trong RAM 5 phút và kiểm tra fail-closed assert_zero_pii_outbound trước khi gọi LLM. Bảng contact_aliases tách riêng giúp chuẩn hóa tiếng Việt không dấu và tách đại từ xưng hô như "thằng Nam", "sếp Hùng". Để chống đầu độc bộ nhớ, luật NO_OCR_ALIAS không cho phép học biệt danh từ hóa đơn OCR ở cả 3 tầng, còn luật NO_SILENT_OVERWRITE giữ nguyên alias trùng trên nhiều liên hệ để chuyển sang CLARIFY hỏi lại người dùng; alias mới chỉ lưu sau khi xác thực PIN Argon2 thành công.

---

# Slide 5

Ở tầng điều phối, LangGraph StateGraph 6 nút xử lý đa bước và có nhánh rẽ nhanh cho lỗi lặp Idempotency hoặc số tiền mơ hồ như "chuyển 500". Lớp Hard Guardrails gồm 4 tầng ưu tiên từ cao xuống thấp: Hard Veto Blacklist, bộ tách tiền tệ tất định & kiểm tra số dư, luật nguồn ảnh OCR_ALWAYS_HITL + NO_OCR_ALIAS, và xác thực HITL bắt buộc kèm ngưỡng NHNN theo Thông tư 50/2024/TT-NHNN. Kết quả được hợp nhất bảo thủ với Gatekeeper ONNX (hạ các ca nghi ngờ chưa đủ ngưỡng 0,74 về REQUIRE_HITL để giảm chặn nhầm), định tuyến gọn về 3 trạng thái: REQUIRE_HITL, CLARIFY và BLOCK_ANOMALY.

---

# Slide 6

Đây là kiến trúc Gatekeeper 4,25 triệu tham số do đội tự thiết kế và huấn luyện hoàn toàn từ đầu trên 16.000 mẫu tổng hợp tiếng Việt, không sử dụng trọng số pretrained bên ngoài. Để đáp ứng trần dưới 20 triệu tham số, nhánh văn bản dùng Tokenizer BPE 16k kết hợp Factorized Embedding (64 chiếu lên 256) giúp giảm 93,5% kích thước lớp nhúng so với vocab 64k chuẩn, nối tiếp với 4 tầng Pre-LN Transformer Encoder. Nhánh hành vi xử lý 14 đặc trưng chuẩn hóa hằng số (Zero Train-Serve Skew) qua MLP 2 lớp rồi hợp nhất đa nhiệm, sau đó lượng tử hóa động từ FP32 16,25 MB xuống ONNX INT8 7,23 MB chạy trực tiếp trên CPU.

---

# Slide 7

Để đánh giá công bằng, đội kiểm thử trên 272 ca độc lập (192 ca Official T07 và 80 ca Suite B), đã kiểm tra 0 trùng lặp và 0 gần trùng với 16.000 mẫu huấn luyện. Trên T07, Rule-only không bắt được ca lừa đảo ngoài blacklist nào (0%), còn Gemini Flash-Lite zero-shot đẩy nhầm nhiều ca thường và ca mơ hồ sang HITL (Macro-F1 chỉ 0,621). Hệ thống kết hợp Hard Rules + Full INT8 đạt 95,2% Accuracy trên 272 ca (T07: 95,3%, 100% BLOCK Recall, 0,0% FPR trên tập test của đội; Suite B: 95,0% Acc, 5,0% FPR). Hạn chế cần nêu rõ là dữ liệu huấn luyện và kiểm thử hiện mới là dữ liệu tổng hợp cho cuộc thi, chưa kiểm chứng trên giao dịch thật của MoMo.

---

# Slide 8

Về hiệu năng trên CPU (đo 300 lượt chạy với batch = 1), Gatekeeper INT8 đạt độ trễ P50 3,79 ms (P95 8,23 ms) trên máy cục bộ và P50 5,85 ms (P95 10,51 ms) trên giả lập Cloud 1-vCPU, đáp ứng tốt ngưỡng SLO dưới 50 ms và không phụ thuộc mạng hay hạn mức API ngoài như khi gọi Gemini Flash-Lite zero-shot (P50 3,96 giây, gặp 5 lỗi 429). Trên tập validation nội bộ T08 Val (2.400 mẫu, tách biệt với 272 ca test độc lập), mô hình đạt 98,4% Accuracy, ROC-AUC 0,998 và 100% đồng nhất FP32–INT8. Toàn hệ thống cũng vượt qua 200+ bài test tự động và giữ kết quả ổn định ngay sau khi Reset Demo.

---

# Slide 9

Trên giao diện SafePay với tài khoản thử u_demo (10 triệu đồng, PIN 123456), 3 kịch bản demo vận hành trực tiếp: (1) Chuyển 500k cho "thằng Nam" tạo bản nháp REQUIRE_HITL, hiển thị thẻ xác nhận đọc từ Draft DB kèm tùy chọn lưu biệt danh mặc định tắt để chỉ lưu sau PIN; (2) Tải ảnh hóa đơn 400k chia cho 4 người bằng RapidOCR cục bộ ra 100k, nhưng vẫn áp dụng OCR_ALWAYS_HITL bắt buộc xác nhận PIN và không lưu biệt danh từ phiếu; (3) Chặn tài khoản danh sách đen hoặc phát hiện prompt injection kèm lý do XAI rõ ràng. Nút Reset Demo luôn sẵn sàng cho giám khảo chấm trực tuyến.

---

# Slide 10

Cuối cùng, để chấm trực tuyến ổn định, hệ thống dùng Keep-Alive ping /health định kỳ, xoay vòng khóa API trên giao diện BasePlannerClient và có chế độ dự phòng cục bộ Always-On Local (DemoPlanCache + Hard Guardrails ∥ Gatekeeper ONNX INT8) tiếp tục vận hành an toàn ngay cả khi mất kết nối LLM ngoài. Trong lộ trình lên Production tại MoMo, đội dự kiến đổi endpoint sang SLM tự host trong VPC hoặc Enterprise ZDR mà không sửa lõi bảo mật, nối eKYC sinh trắc học theo Thông tư 50/2024/TT-NHNN và đánh giá hiệu chỉnh lại mô hình trên dữ liệu giao dịch thực tế của MoMo. Xin cảm ơn Ban Giám khảo!
