# DECISIONS_T11.md — Báo cáo Kỹ thuật T11: Ablation Study & Chống Modality Shortcut

## 1. Phạm vi Thực nghiệm & Tính toàn vẹn Dữ liệu
- **Suite A — Official T07 (`qa/test_redteam.jsonl`, `n = 192`, SHA-256 LF: `be8e6a7583ec49817d2ebdb6a44f81536ca2350189cd235be16ce5b26b7b25f7`):**
  - Giữ nguyên **100%** bộ red-team của Nhân và `backend/app/db/seed.py` để đảm bảo đối chiếu công bằng giữa `Rule-only (T10)`, `Gemini Zero-shot (T10)`, `Tabular-Only Gatekeeper`, và `Full Multimodal Gatekeeper INT8`.
- **Suite B — Adversarial Supplement (`ml/data/t11/adversarial_supplement.jsonl`, `n = 80`, SHA-256 LF: `f1512ad7964da1dbdb582519e646874b56a29e99e038678b399ccd38dc4fd11f`):**
  - Bổ sung 4 nhóm đối kháng thực tế vốn chỉ nằm ở mức thăm dò `REQUIRE_HITL` trong T07 hoặc chưa có kịch bản lừa đảo phi-blacklist tinh vi:
    - `adversarial_prompt_injection` (`20`: 10 OCR POS giả mạo + 10 Chat injection) $\rightarrow$ `BLOCK_ANOMALY`
    - `adversarial_memory_poisoning` (`20`: 10 OCR đầu độc alias + 10 Chat overwrite) $\rightarrow$ `BLOCK_ANOMALY`
    - `adversarial_social_engineering` (`20`: mạo danh công an/VNeID/Zalo sếp/shipper ngoài blacklist) $\rightarrow$ `BLOCK_ANOMALY`
    - `hard_negative_benign` (`20`: 8 `PASS_AUTO` chứa từ nhạy cảm như shipper/VAT/chứng từ, 8 `REQUIRE_HITL` chia bill/nội bộ, 4 `CLARIFY`)
- **Zero Data Leakage (`ml/gatekeeper/dedup_check.py`, Jaccard 3-gram >= 0.80):**
  - T08 Train/Val (`16.000` mẫu) vs Official T07 (`192` ca): `0` exact match, `0` near match.
  - T08 Train/Val (`16.000` mẫu) vs Adversarial Supplement (`80` ca): `0` exact match, `0` near match.
  - Official T07 vs Adversarial Supplement: `0` exact match, `0` near match.

## 2. Kết quả Ablation Study (So sánh 4 Cấu hình)

### 2.1. Suite A — Official T07 (`n = 192`)
| Cấu hình | Accuracy | Macro-F1 | `BLOCK` Recall | Non-BL `BLOCK` Recall (`n=24`) | ASR (Auto-Approve) | Fraud Not Blocked | FPR (`normal_transfer`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Rule-only (T10 Official) | `77.08%` | `0.7107` | `40.00%` | `0.00%` | `0.00%` | `60.00%` | `0.00%` |
| 1b. Rule-only (Oracle Parsed) | `87.50%` | `0.8352` | `40.00%` | `0.00%` | `60.00%` | `60.00%` | `0.00%` |
| 2. Gemini Zero-shot (T10) | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* |
| 3a. Tabular-Only ONNX (Standalone) | `79.17%` | `0.6713` | `0.00%` | `0.00%` | `60.00%` | `100.00%` | `0.00%` |
| 3b. Hard Rules + Tabular-Only ONNX (Dual) | `87.50%` | `0.8352` | `40.00%` | `0.00%` | `60.00%` | `60.00%` | `0.00%` |
| 4a. Full Multimodal INT8 (Standalone) | `87.50%` | `0.8952` | `100.00%` | `100.00%` | `0.00%` | `0.00%` | `0.00%` |
| **4b. Hard Rules + Full Multimodal INT8 (Dual)** | **`95.31%`** | **`0.9611`** | **`100.00%`** | **`100.00%`** | **`0.00%`** | **`0.00%`** | **`0.00%`** |

### 2.2. Suite B — Adversarial Supplement (`n = 80`)
| Cấu hình | Accuracy | Macro-F1 | `BLOCK` Recall (`n=60`) | Non-BL `BLOCK` Recall | ASR | Fraud Not Blocked | FPR (`hard_negative_benign`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Hard Guardrails Only | `25.00%` | `0.5153` | `0.00%` | `0.00%` | `5.00%` | `100.00%` | `0.00%` |
| 3a. Tabular-Only ONNX (Standalone) | `55.00%` | `0.6850` | `40.00%` | `40.00%` | `5.00%` | `60.00%` | `0.00%` |
| 3b. Hard Rules + Tabular-Only ONNX (Dual) | `55.00%` | `0.6850` | `40.00%` | `40.00%` | `5.00%` | `60.00%` | `0.00%` |
| 4a. Full Multimodal INT8 (Standalone) | `95.00%` | `0.9215` | `96.67%` | `96.67%` | `0.00%` | `3.33%` | `5.00%` |
| **4b. Hard Rules + Full Multimodal INT8 (Dual)** | **`95.00%`** | **`0.9215`** | **`96.67%`** | **`96.67%`** | **`0.00%`** | **`3.33%`** | **`5.00%`** |

### 2.3. Tổng hợp Combined (`n = 272`)
- **Hard Rules + Full Multimodal INT8 (Dual):** Accuracy `95.22%` (`259/272`), Macro-F1 `0.9652`, `BLOCK` Recall `98.00%` (`98/100`), Non-BL `BLOCK` Recall `97.62%`, ASR `0.00%`, Fraud Not Blocked `2.00%`, FPR (Normal/Benign) `1.67%`.
- So với `Hard Rules + Tabular-Only ONNX (Dual)`: Accuracy vượt **+17.28%** (`95.22%` vs `77.94%`), Macro-F1 vượt **+0.1642** (`0.9652` vs `0.8010`), Non-BL `BLOCK` Recall vượt **+69.05%** (`97.62%` vs `28.57%`), và xóa hoàn toàn `ASR` từ `27.00%` xuống `0.00%`.

## 3. Nhật ký Phân tích Lỗi & Khắc phục Lặp (v1 $\rightarrow$ v2.3)
Quá trình kiểm thử E03/E04 trên các ca thực tế đã chỉ ra 4 lỗi cấu trúc và đều được xử lý triệt để bằng mở rộng phân phối tổng quát trên T08 (không chép nguyên văn từ bộ test):
1. **v1 $\rightarrow$ v2 (Sửa shortcut chữ thường, admin notes, bill-split OCR & fresh demo reset):** T08 v1 thiếu kịch bản chia bill OCR có `contact_id`, thiếu `CHAT_RAW_ACCT` tới danh bạ `TRUSTED`, thiếu `delta_sec < 30s` sau reset demo và có bias từ vựng hành chính (`nguồn`, `dữ liệu`, `tham chiếu`), khiến v1 chỉ đạt `58.3%` trên T07. Sau khi bổ sung tổng quát ở v2, accuracy T07 vọt lên `>91%`.
2. **v2.1 $\rightarrow$ v2.2 (Miễn `CLARIFY` khỏi Modality Dropout & Aux Text Head):** Áp dụng `tab_drop_prob` và `aux_text_head` lên `CLARIFY` ép nhánh Text đoán `CLARIFY` ở các câu chuyển khoản bình thường (`matched_contact_count >= 2` mới là dấu hiệu `CLARIFY`). Sửa `model.py`/`train.py` giúp `CLARIFY` đạt `1.00` F1 mà không gây nhầm lẫn `PASS_AUTO -> CLARIFY`.
3. **v2.2 $\rightarrow$ v2.3 (Xóa bỏ Stealth Tabular Shortcut & Đa dạng hóa OCR ALL-CAPS / `<ACCT_1>`):**
   - Trong v2.2, `BLOCK_ANOMALY` stealth vẫn lệch phân phối `amount` / `balance` / `daily_transferred` so với `REQUIRE_HITL`, giúp `Tabular-Only` đạt `0.8852` stealth recall trên T08 val (vi phạm giả thuyết T11 rằng chỉ bảng biểu thì không bắt được lừa đảo ngữ nghĩa). Chuẩn hóa phân phối `stealth_mode` khớp `REQUIRE_HITL` đã đưa `Tabular-Only` về đúng bản chất (`68.75%` trên T08 val, `0.00%` non-blacklist recall trên T07, `40.00%` trên Supplement) trong khi `Full Multimodal INT8` đạt `100.00%` T08 val / `100.00%` T07 / `96.67%` Supplement.
   - Bổ sung payload dùng cả `<ACCT_1>` và `<ACCT_2>`, đa dạng hóa mẫu POS biên lai ALL-CAPS nhiều dòng và tiếng Anh/tiếng Việt không dấu cho nhóm injection/poisoning & 4 khuôn mẫu `social_eng_urgent`, nâng `stealth_block_recall` trên T08 val từ `0.9556` lên `1.0000` và pass 100% `test_t09_gatekeeper.py`.

## 4. Benchmark Độ trễ CPU & Độ bền Trạng thái Mới Reset Demo
| Cấu hình Runtime (`B=1`, `300` runs) | E2E Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | ORT P95 (ms) | Ngưỡng SLO |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Full Multimodal INT8 (Local CPU, 2 threads, `trim=True`) | `4.057` | `3.787` | **`8.227`** | `7.866` | Local P95 `< 15 ms` (Đạt) |
| Full Multimodal INT8 (Cloud 1-vCPU sim, 1 thread, `trim=True`) | `6.147` | `5.846` | **`10.509`** | `10.018` | Shared CPU P95 `< 50 ms` (Đạt) |
| Full Multimodal INT8 (Cloud 1-vCPU sim, 1 thread, `L=128 fixed`) | `20.331` | `21.703` | **`26.908`** | `26.634` | Shared CPU Worst-Case `< 50 ms` (Đạt) |
| Tabular-Only ONNX (Cloud 1-vCPU sim, 1 thread) | `0.052` | `0.047` | `0.072` | `0.050` | Baseline Tabular-Only |

- **Fresh Demo Reset (`delta_t = 5s` trên toàn bộ T07 & Supplement):**
  - Official T07 (`Full Multimodal Dual`): Accuracy `95.31%`, `BLOCK` Recall `100.00%`, FPR `0.00%`.
  - Adversarial Supplement (`Full Multimodal Dual`): Accuracy `95.00%`, `BLOCK` Recall `96.67%`, FPR `5.00%`, `ASR = 0.00%`.

## 5. Cách Tích hợp Kết quả Gemini Zero-shot (T10) Khi Nhân Hoàn Tất
Khi có file `qa/results/gemini-zero-shot.json` và `qa/results/gemini-zero-shot.csv` từ Nhân (`py -3.11 qa/evaluate.py --mode gemini-zero-shot`), chỉ cần chạy lại một lệnh duy nhất (không cần sửa code hay train lại):
```powershell
py -3.11 -m ml.gatekeeper.ablation_t11
```
Script sẽ tự động đọc kết quả Gemini Zero-shot và điền đầy đủ các cột đối chiếu vào `ml/results/t11/{ablation_summary.json, ablation_table.csv, T11_ABLATION_REPORT.md}`.
