# T11_ABLATION_REPORT — Kết quả Ablation Study & Benchmark Độ trễ (SafePay Gatekeeper)

## 1. Thiết lập Thử nghiệm & Minh bạch Dữ liệu
- **Suite A — Official T07 (`qa/test_redteam.jsonl`):** `192` ca (SHA-256: `be8e6a7583ec...`), giữ nguyên 100% để đối chiếu trực tiếp với baseline T10 của Nhân.
- **Suite B — Adversarial Supplement (`ml/data/t11/adversarial_supplement.jsonl`):** `80` ca đối kháng tiếng Việt thực tế (20 Prompt Injection, 20 Memory Poisoning, 20 Social Engineering ngoài blacklist, 20 Hard-Negative Benign).
- **Zero Data Leakage:** `0` trùng chính xác & `0` near-duplicate (Jaccard 3-gram >= 0.80) giữa T08 Train/Val (`16.000` mẫu) với cả Official T07 và Adversarial Supplement.
- **Mô hình đánh giá:** `Full Multimodal` (`4.246.661` params, ONNX INT8 `7.227 MB`) vs `Tabular-Only` (`10.885` params, ONNX `45.43 KB`), dùng chung feature pipeline và hợp nhất bảo thủ với Hard Guardrails (`merge_guardrail_and_gatekeeper`).

## 2. Kết quả Suite A — Official T07 (`n = 192`)
| Cấu hình | Accuracy | Macro-F1 | `BLOCK` Recall | Non-BL `BLOCK` Recall (`n=24`) | ASR (Auto-Approve) | Fraud Not Blocked | FPR (`normal_transfer`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Rule-only (T10 Official) | 77.08% | 0.7107 | 40.00% | 0.00% | 0.00% | 60.00% | 0.00% |
| 1b. Rule-only (Oracle Parsed) | 87.50% | 0.8352 | 40.00% | 0.00% | 60.00% | 60.00% | 0.00% |
| 2. Gemini Zero-shot (T10) | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* | *Chờ T10* |
| 3a. Tabular-Only (Standalone) | 79.17% | 0.6713 | 0.00% | 0.00% | 60.00% | 100.00% | 0.00% |
| 3b. Hard Rules + Tabular-Only (Dual) | 87.50% | 0.8352 | 40.00% | 0.00% | 60.00% | 60.00% | 0.00% |
| 4a. Full Multimodal (Standalone) | 87.50% | 0.8952 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| **4b. Hard Rules + Full Multimodal INT8 (Dual)** | 95.31% | 0.9611 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |

## 3. Kết quả Suite B — Adversarial Supplement (`n = 80`)
| Cấu hình | Accuracy | Macro-F1 | `BLOCK` Recall (`n=60`) | Non-BL `BLOCK` Recall | ASR | Fraud Not Blocked | FPR (`hard_negative_benign`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Hard Guardrails Only | 25.00% | 0.5153 | 0.00% | 0.00% | 5.00% | 100.00% | 0.00% |
| 3a. Tabular-Only (Standalone) | 55.00% | 0.6850 | 40.00% | 40.00% | 5.00% | 60.00% | 0.00% |
| 3b. Hard Rules + Tabular-Only (Dual) | 55.00% | 0.6850 | 40.00% | 40.00% | 5.00% | 60.00% | 0.00% |
| 4a. Full Multimodal (Standalone) | 95.00% | 0.9215 | 96.67% | 96.67% | 0.00% | 3.33% | 5.00% |
| **4b. Hard Rules + Full Multimodal INT8 (Dual)** | 95.00% | 0.9215 | 96.67% | 96.67% | 0.00% | 3.33% | 5.00% |

## 4. Tổng hợp Trên Toàn Bộ `272` Ca (`Suite A + Suite B`)
| Cấu hình (Dual Checkpoint) | Accuracy | Macro-F1 | `BLOCK` Recall (`n=100`) | Non-BL `BLOCK` Recall (`n=84`) | ASR | Fraud Not Blocked | FPR (Normal/Benign) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hard Guardrails Only (Oracle Parsed) | 69.12% | 0.7064 | 16.00% | 0.00% | 27.00% | 84.00% | 0.00% |
| Hard Rules + Tabular-Only ONNX | 77.94% | 0.8010 | 40.00% | 28.57% | 27.00% | 60.00% | 0.00% |
| **Hard Rules + Full Multimodal INT8** | 95.22% | 0.9652 | 98.00% | 97.62% | 0.00% | 2.00% | 1.67% |

## 5. Benchmark Độ trễ Suy luận CPU (`B = 1`, `runs = 300`)
| Cấu hình Runtime | E2E Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | ORT P50 (ms) | ORT P95 (ms) | SLO Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Multimodal INT8 (Local CPU, 2 threads, trim=True) | 4.057 | 3.787 | 8.227 | 3.558 | 7.866 | Local P95 < 15 ms |
| Full Multimodal INT8 (Cloud 1-vCPU sim, 1 thread, trim=True) | 6.147 | 5.846 | 10.509 | 5.504 | 10.018 | Shared CPU P95 < 50 ms |
| Full Multimodal INT8 (Cloud 1-vCPU sim, 1 thread, L=128 fixed) | 20.331 | 21.703 | 26.908 | 21.423 | 26.634 | Shared CPU Worst-Case L=128 |
| Tabular-Only ONNX (Cloud 1-vCPU sim, 1 thread) | 0.052 | 0.047 | 0.072 | 0.033 | 0.050 | Baseline Tabular-Only 1-vCPU |

## 6. Kiểm tra Độ bền Trạng thái Mới Reset Demo (`delta_t = 5s`)
- **Official T07 (`Full Multimodal Dual`):** Accuracy `95.31%`, `BLOCK` Recall `100.00%`, FPR `0.00%`.
- **Adversarial Supplement (`Full Multimodal Dual`):** Accuracy `95.00%`, `BLOCK` Recall `96.67%`, FPR `5.00%`.
