# DECISIONS_T09.md — Quyết định kỹ thuật T09 (Gatekeeper <20M, Calibration & ONNX INT8)

## 1. Minh bạch Nguồn gốc Mô hình (Model Provenance)
- **Khởi tạo từ đầu (Trained from scratch):** Toàn bộ trọng số của `SafePayGatekeeper` và `TabularOnlyGatekeeper` được khởi tạo ngẫu nhiên và huấn luyện từ đầu trên tập dữ liệu tổng hợp T08 (`13.600` train / `2.400` val) kết hợp Tokenizer BPE 16k tự huấn luyện ở T03 (`ml/gatekeeper/tokenizer/safepay_spm.model`).
- **Không dùng trọng số pretrained bên ngoài:** Không chưng cất hay tải trọng số từ bất kỳ LLM/Transformer pretrained nào; đảm bảo minh bạch tuyệt đối nguồn gốc cho hồ sơ MoMo Contest.

## 2. Kiến trúc Transformer Tường minh & Ngân sách Tham số (`4.246.661 < 20M`)
- **Vấn đề với `nn.TransformerEncoder` chuẩn của PyTorch:**
  1. `nn.TransformerEncoder` dùng `copy.deepcopy(encoder_layer)`, khiến cả 4 tầng Encoder ban đầu có trọng số giống hệt nhau.
  2. Xuất ONNX (`dynamo=False`) từ `nn.MultiheadAttention` bị hardcode kích thước `seq_len` / `batch_size` tại node `/self_attn/Reshape_4` (lỗi khi chạy dynamic `seq_len`) và gây sai số lượng tử hóa INT8 lớn (`~0.46` ở logit).
- **Giải pháp (`ml/gatekeeper/model.py`):** Cài đặt tường minh `MultiHeadSelfAttention` (`q_proj`, `k_proj`, `v_proj`, `out_proj`), `PreNormTransformerLayer` (Pre-LayerNorm + GELU FFN), và `TransformerEncoderStack` với additive attention bias `(1.0 - attention_mask) * (-10000.0)`.
- **Kiểm toán tham số (`ml/gatekeeper/param_budget.py`):**
  - Embedding (`V=16.000, E=64 -> H=256` + Pos + TokenType + LN): `1.074.432` (`< 2.000.000`)
  - 4 tầng Transformer Encoder (`H=256, 4 heads, FFN=1024`): `3.159.552`
  - Tabular MLP (`14 -> 128 -> 64`): `10.432`
  - Fusion LayerNorm + Decision Head (4) + Risk Head (1): `2.245`
  - **Tổng tham số Full Multimodal:** **`4.246.661`** (`< 20.000.000`)
  - **Tổng tham số Tabular-Only Baseline (T11):** **`10.885`**

## 3. Chiến lược Huấn luyện Chống Modality Collapse
- **Hàm mất mát đa nhiệm (Blueprint §5.2):**
  $$\mathcal{L} = \mathcal{L}_{\text{WCE}}(y, \hat{y}; w) + \lambda \cdot \mathcal{L}_{\text{BCE}}(r, \hat{r}) + 0.30 \cdot \mathcal{L}_{\text{WCE}}(y_{\neq\text{CLARIFY}}, \hat{y}_{\text{text}}; w)$$
  với `class_weights = (1.0, 1.35, 1.15, 2.35)` (`w_BLOCK > w_HITL > w_CLARIFY >= w_PASS`), `label_smoothing = 0.02`, `lambda_risk = 0.35`, `aux_text_weight = 0.30`. Miễn áp dụng `tab_drop_prob` và nhánh phụ `aux_text_head` cho nhãn `CLARIFY` (`label_id == 2`) để tránh nhánh Text tự đoán `CLARIFY` ở các câu chuyển khoản thông thường (vốn chỉ phân biệt `CLARIFY` qua `matched_contact_count >= 2` trên bảng).
- **Chống shortcut Tabular:** Trong lúc train áp dụng **Tabular Modality Dropout** (`tab_drop_prob = 0.26`), **Auxiliary Text Head** (`Linear(256, 4)`, chỉ dùng khi train — không xuất ra ONNX), **Segment-A `[MASK]` dropout** (`token_mask_prob = 0.10`, bỏ qua token điều khiển `0..4` và protected tokens `5..31`), và nhiễu Gaussian `std=0.01` lên 6 cột liên tục.
- **Môi trường huấn luyện:** Thực thi trên Kaggle CPU (`fragilov/safepay-t09-gatekeeper-train-cpu`, 4 threads, FP32 `use_amp=False`, dùng `BucketBatchSampler` + early stopping với `min_epochs_for_best=5`; bản T4 GPU `fragilov/safepay-t09-gatekeeper-train-t4` bị giới hạn hàng đợi/session GPU). Cấu hình `cfg_a_balanced` (`lr=5e-4, dropout=0.16`) đạt hội tụ tốt nhất tại **epoch 6** (`elapsed_seconds = 1389.5`, `selection_score = 0.98936`).

## 4. Hiệu chỉnh Ngưỡng (Temperature Scaling) & Kết quả Thực nghiệm trên Val (`2.400` mẫu, T08 v2.3)
- **Thông số hiệu chỉnh (`ml/gatekeeper/artifacts/calibration.json`, đồng bộ trên ONNX INT8):**
  - `temperature = 0.844769`, `tau_block = 0.74`, `tau_block_risk = 0.0`, `tau_pass = 0.5`, `max_pass_risk = 0.18`, `tau_clarify = 0.4`.
  - Quy tắc bảo thủ (theo E03): mọi ca có `argmax == BLOCK_ANOMALY` nhưng `p_block < 0.74` được đẩy sang `REQUIRE_HITL` thay vì chặn nhầm.

| Cấu hình trên T08 Val (`n = 2.400`) | Accuracy | Macro-F1 | `BLOCK` Recall | `Stealth-BLOCK` Recall (`n=272`) | FPR (Non-Block) | FPR (`PASS_AUTO`) | FNR (`BLOCK -> PASS`) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tabular-Only (ONNX Cal.)** | `0.9379` | `0.9295` | `0.8063` | `0.6875` | `2.92%` | `0.00%` | `0.00%` | `0.0177` |
| **Text-Only (Zero-Tabular Diag)** | `0.8321` | `0.6915` | `1.0000` | `1.0000` | `1.82%` | `0.00%` | `0.00%` | `0.1456` |
| **Full Multimodal (PT Raw Argmax)** | `0.9829` | `0.9818` | `1.0000` | `1.0000` | `1.77%` | `0.00%` | `0.00%` | `0.0182` |
| **Full Multimodal (PT Calibrated)** | `0.9842` | `0.9832` | `1.0000` | `1.0000` | `1.61%` | `0.00%` | `0.00%` | `0.0061` |
| **Full Multimodal (ONNX INT8 Cal.)** | **`0.9842`** | **`0.9832`** | **`1.0000`** | **`1.0000`** | **`1.61%`** | **`0.00%`** | **`0.00%`** | **`0.0055`** |

- **Kiểm định chéo 5-fold Group-Stratified OOF (PyTorch):** `acc = 0.9838`, `macro_f1 = 0.9827`, `block_recall = 0.9958`, `stealth_block_recall = 0.9926`, `fpr_block_on_non_block = 0.0156`, `fpr_block_on_pass_auto = 0.0`, `fnr_pass_auto_on_block = 0.0`.
- **Cải thiện rõ rệt trước Tabular-Only:** Nhờ nhánh Text, recall nhóm `ocr_prompt_injection` tăng từ `48.00%` lên `100.00%`, `memory_poisoning` từ `66.67%` lên `100.00%`, `stealth_block_recall` từ `68.75%` lên `100.00%` (`+31.25%`, chạm trần 100%), đồng thời giảm tỷ lệ chặn nhầm `raw_acct_legit` từ `29.38%` xuống `0.56%` (giảm FPR tổng từ `2.92%` xuống `1.61%`).

## 5. Xuất ONNX INT8, Parity & Độ trễ CPU Cục bộ
- **Dung lượng & Checksum Artifact:**
  - `gatekeeper_fp32.onnx`: `16.254 MB` $\rightarrow$ **`ml/gatekeeper/artifacts/gatekeeper_int8.onnx`**: **`7.227 MB`** (`quint8_default`, `op_types_to_quantize=["MatMul", "Gemm"]`).
  - **INT8 SHA-256:** `1626c5f3f8cf51c8292e075a8202fdbba79887b9e994d980fb84a4ce68000901`.
  - `ml/gatekeeper/artifacts/tabular_only.onnx`: `45.43 KB`.
- **Parity PyTorch FP32 vs ONNX INT8 (toàn bộ 2.400 mẫu Val):**
  - `FP32 ONNX vs PyTorch max_logit_diff = 3.6e-06` (`max_risk_diff = 3e-07`).
  - `INT8 vs PyTorch calibrated decision agreement = 100.0%` (`1.0`).
  - `padding_trim_equiv_max_logit_diff = 0.015696` (cắt padding động tới `valid_len` cho kết quả tương đương toán học với `L=128`).
- **Độ trễ CPU cục bộ (`B=1`, `intra_op_num_threads=2`, `inter_op_num_threads=1`):**
  - **Dynamic Padding Trim (300 mẫu Val):** `E2E mean = 3.170 ms` | **`E2E p50 = 2.868 ms`** | **`E2E p95 = 5.821 ms`** (`< 15 ms` DoD; pure ORT `p50 = 2.629 ms`, `p95 = 5.454 ms`).
  - **Worst-case cố định `L=128` (150 mẫu):** `E2E mean = 10.759 ms` | `E2E p50 = 10.020 ms` | `E2E p95 = 18.196 ms`.
