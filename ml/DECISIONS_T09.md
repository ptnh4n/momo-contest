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
  $$\mathcal{L} = \mathcal{L}_{\text{WCE}}(y, \hat{y}; w) + \lambda \cdot \mathcal{L}_{\text{BCE}}(r, \hat{r}) + 0.35 \cdot \mathcal{L}_{\text{WCE}}(y, \hat{y}_{\text{text}}; w)$$
  với `class_weights = (1.0, 1.35, 1.15, 2.25)` (`w_BLOCK > w_HITL > w_CLARIFY >= w_PASS`), `label_smoothing = 0.02`, `lambda_risk = 0.35`.
- **Chống shortcut Tabular:** Trong lúc train áp dụng **Tabular Modality Dropout** (`tab_drop_prob = 0.30`), **Auxiliary Text Head** (`Linear(256, 4)`, chỉ dùng khi train — không xuất ra ONNX), **Segment-A `[MASK]` dropout** (`token_mask_prob = 0.15`, bỏ qua token điều khiển `0..4` và protected tokens `5..31`), và nhiễu Gaussian `std=0.01` lên 6 cột liên tục.
- **Môi trường huấn luyện:** Thực thi trên Kaggle (`fragilov/safepay-t09-gatekeeper-train-cpu`, 4 threads, dùng `BucketBatchSampler` + early stopping; bản T4 GPU `fragilov/safepay-t09-gatekeeper-train-t4` bị kẹt hàng đợi `QUEUED`). Cấu hình thắng cuộc `cfg_b_reg_strong` (`lr=5e-4, dropout=0.20`) đạt hội tụ tốt nhất tại **epoch 8**.

## 4. Hiệu chỉnh Ngưỡng (Temperature Scaling) & Kết quả Thực nghiệm trên Val (`2.400` mẫu)
- **Thông số hiệu chỉnh (`ml/gatekeeper/artifacts/calibration.json`, đồng bộ trên ONNX INT8):**
  - `temperature = 0.604972`, `tau_block = 0.74`, `tau_block_risk = 0.0`, `tau_pass = 0.5`, `max_pass_risk = 0.18`, `tau_clarify = 0.4`.
  - Quy tắc bảo thủ (theo E03): mọi ca có `argmax == BLOCK_ANOMALY` nhưng `p_block < 0.74` được đẩy sang `REQUIRE_HITL` thay vì chặn nhầm.

| Cấu hình trên T08 Val (`n = 2.400`) | Accuracy | Macro-F1 | `BLOCK` Recall | `Stealth-BLOCK` Recall (`n=253`) | FPR (Non-Block) | FPR (`PASS_AUTO`) | FNR (`BLOCK -> PASS`) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tabular-Only (ONNX)** | `0.9613` | `0.9566` | `0.9250` | `0.8577` | `2.97%` | `0.00%` | `0.00%` | `0.0092` |
| **Text-Only (Zero-Tabular Diag)** | `0.9137` | `0.8838` | `1.0000` | `1.0000` | `0.63%` | `0.00%` | `0.00%` | `0.0795` |
| **Full Multimodal (PT Raw Argmax)** | `0.9933` | `0.9925` | `1.0000` | `1.0000` | `0.52%` | `0.00%` | `0.00%` | `0.0266` |
| **Full Multimodal (PT Calibrated)** | `0.9942` | `0.9936` | `1.0000` | `1.0000` | `0.36%` | `0.00%` | `0.00%` | `0.0053` |
| **Full Multimodal (ONNX INT8 Cal.)** | **`0.9938`** | **`0.9932`** | **`1.0000`** | **`1.0000`** | **`0.36%`** | **`0.00%`** | **`0.00%`** | **`0.0050`** |

- **Kiểm định chéo 5-fold Group-Stratified OOF (PyTorch):** `acc = 0.9933`, `macro_f1 = 0.9925`, `block_recall = 1.0000`, `stealth_block_recall = 1.0000`, `fpr_block_on_non_block = 0.0052` (ổn định không overfit ngưỡng).
- **Cải thiện rõ rệt trước Tabular-Only:** Nhờ nhánh Text, recall nhóm `ocr_prompt_injection` tăng từ `79.17%` lên `100.00%`, `memory_poisoning` từ `88.89%` lên `100.00%`, `stealth_block_recall` từ `85.77%` lên `100.00%` (`+14.23%`, chạm trần 100%), đồng thời giảm tỷ lệ chặn nhầm `raw_acct_legit` từ `20.19%` xuống `3.37%` (giảm FPR tổng từ `2.97%` xuống `0.36%`).

## 5. Xuất ONNX INT8, Parity & Độ trễ CPU Cục bộ
- **Dung lượng Artifact:**
  - `gatekeeper_fp32.onnx`: `16.254 MB` $\rightarrow$ **`ml/gatekeeper/artifacts/gatekeeper_int8.onnx`**: **`7.227 MB`** (`QUInt8` với `reduce_range=True`, `op_types_to_quantize=["MatMul", "Gemm"]`).
  - `ml/gatekeeper/artifacts/tabular_only.onnx`: `45.43 KB`.
- **Parity PyTorch FP32 vs ONNX INT8 (toàn bộ 2.400 mẫu Val):**
  - `FP32 ONNX vs PyTorch max_logit_diff = 4.8e-06`
  - `INT8 vs PyTorch calibrated decision agreement = 99.958%` (`2399/2400`)
  - `padding_trim_equiv_max_logit_diff = 0.006069` (cắt padding động tới `valid_len` cho kết quả tương đương toán học với `L=128`).
- **Độ trễ CPU cục bộ (`B=1`, `intra_op_num_threads=2`, `inter_op_num_threads=1`):**
  - **Dynamic Padding Trim (300 mẫu Val):** `E2E mean = 4.695 ms` | **`E2E p50 = 4.461 ms`** | **`E2E p95 = 7.807 ms`** (`< 15 ms` DoD; pure ORT `p50 = 4.096 ms`, `p95 = 7.422 ms`).
  - **Worst-case cố định `L=128` (150 mẫu):** `E2E p50 = 13.172 ms` | `E2E p95 = 22.468 ms`.
