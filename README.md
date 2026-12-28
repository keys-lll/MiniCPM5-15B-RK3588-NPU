# MiniCPM5-15B-A2.5B on RK3588（CPU + 3-Core NPU MoE）

在 **Rockchip RK3588 / RK3588S（16 GB RAM）** 上部署 **`openbmb/MiniCPM5-15B-A2.5B`** 與 **`DSpark`** 多分支推測解碼（Tree Speculative Decoding）的獨立邊緣推論引擎、離線量化打包工具與 Ollama 相容 HTTP 串流轉接層。

- 🤗 **預打包權重下載（免自行轉檔，8.6 GB）**：https://huggingface.co/Liao00a00/MiniCPM5-15B-A2.5B-RK3588-RKP4
- 🚗 **實際應用專案（AMSC AI 智慧座艙）**：https://github.com/keys-lll/amsc-ai ｜ [線上展示網站](https://keys-lll.github.io/amsc-ai/)
- 📜 **開源授權**：[Apache License 2.0](LICENSE)（推論引擎、打包腳本與上游 MiniCPM5 / DSpark 模型權重皆為 Apache-2.0）

---

## RK3588S 實測效能與加速展示

測試平台：**Rockchip RK3588S**（4× Cortex-A76 @ 2.4 GHz + 4× Cortex-A55 + 3-Core RKNPU，16 GB LPDDR4X 鎖定 2112 MHz / 實測頻寬 ~19.9 GB/s）。

### 1. 優化前（純 CPU）vs. 優化後（2M-W4A8 CPU+NPU + 預載常駐）

| 指標 | 優化前 | 優化後（本引擎） | 提升幅度 |
| :--- | :--- | :--- | :--- |
| **首字回應延遲（TTFT）** | ~3–5s+（純 CPU） | **`0.77s`**（開機預載 + 1-token 預熱） | **縮短 4–6×** |
| **繁中完整回覆（25 字）** | ~5–10s+（純 CPU） | **`2.36s`**（逐字串流輸出） | **提速 3–4×** |
| **模型載入時間** | 首次請求冷啟動等待 | **`3.7–4.1s` 開機預載（使用時 0s）** | **零冷啟動** |
| **Prefill 吞吐量（3-Core NPU）** | — | **`66.98 tok/s`**（最高 **`73.69 tok/s`**） | 15B MoE 即時預填 |

### 2. Baseline（2M-W4A8 CPU+NPU）vs. DSpark-Tree（`--dspark-tree`）逐題實測

在 60 題公開測試集（`pub60`，`max_gen=256`）上，Baseline 2M-W4A8 平均 Prefill **`66.98 tok/s`**、Decode **`11.98 tok/s`**（載入 `3.72s`）；開啟 `--dspark-tree` 多分支推測解碼後，Decode 速度進一步提升 **`1.48× – 1.75×`**：

| 測試題目 | Baseline Decode | DSpark-Tree Decode | 單步平均接受長度 | 加速倍率 |
| :--- | :---: | :---: | :---: | :---: |
| `HumanEval_42` | `11.35 tok/s` | **`16.90 tok/s`** | `4.85 tok/step` | **`1.49×`** |
| `HumanEval_41` | `11.57 tok/s` | **`17.13 tok/s`** | `5.03 tok/step` | **`1.48×`** |
| `HumanEval_91` | `11.31 tok/s` | **`18.19 tok/s`** | `5.23 tok/step` | **`1.61×`** |
| `HumanEval_9` | `11.32 tok/s` | **`19.82 tok/s`** | `5.62 tok/step` | **`1.75×`** |
| `logiqa_1` | `12.69 tok/s` | **`13.71 tok/s`** | `3.00 tok/step` | **`1.08×`** |
| `mgsm_1` | `11.55 tok/s` | **`11.74 tok/s`** | `2.94 tok/step` | **`1.02×`** |

---

## 核心技術架構

- **模型規格**：28 層 Sparse MoE（Layer 0 Dense，Layers 1–27 為 160 選 16 專家 + 1 共享專家，總參數 15B、單步激活 2.5B）。
- **異質運算分工**：
  - **3-Core RKNPU（2M-W4A8 + QuaRot H2048 + RKP4）**：執行 Attention（QKV / O）、Layer 0 Dense、Shared Expert 與 10-chunk `lm_head` 矩陣運算。
  - **4× Cortex-A76 CPU（ARMv8.2 SDOT `vdotq_s32`）**：執行 16-of-160 Routed Experts 推論。
  - **DSpark Tree Speculative Decoding（`--dspark-tree`）**：5 層輕量 Draft 模型（`minicpm5_dspark_rkp4.bin`，285 MB）於 NPU 進行多分支草稿驗證。

---

## 倉庫檔案說明

| 檔案 | 說明 |
| :--- | :--- |
| `minicpm5_15b_npu.cpp` | RK3588 CPU + 3-Core NPU MoE 推論引擎本體（支援 `--draft` / `--dspark` / `--dspark-tree`） |
| `convert_experts_to_rkp4.cpp` | 將 row-major INT4 專家權重（`RME4`）零重新量化重排為 3-Core NPU INT4 原生佈局（`RMP4`） |
| `pack_minicpm5_15b_rkp4.py` | 串流讀取 Q4_K_M GGUF（峰值 RAM < 1.5 GB），套用 QuaRot H2048 旋轉並輸出 RKE1/RMR1/RKP4/RME4 |
| `pack_dspark_rkp4.py` | 將官方 `MiniCPM5-15B-A2.5B-DSpark`（`model.safetensors`）打包為 `minicpm5_dspark_rkp4.bin`（`RKD5`） |
| `minicpm_adapter.py` | Ollama 相容 HTTP / NDJSON 串流轉接層（支援開機預載預熱與 ChatML 非思考模式） |
| `config.json` | `openbmb/MiniCPM5-15B-A2.5B` 模型設定檔 |

---

## 硬體與環境需求

- **開發板**：Rockchip RK3588 / RK3588S，**16 GB RAM**（可用 RAM 需 ≥ 10 GB）
- **系統與驅動**：Linux aarch64（Kernel 5.10+），已安裝 Rockchip RKNN Runtime（`librknnrt.so` 與 `rknn_matmul_api.h`，請自官方 [rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) 取得）
- **工具**：`g++`（支援 `-march=armv8.2-a+dotprod+fp16`）、Python 3.10+、`numpy`、`tokenizers`

---

## 快速部署步驟

### 步驟一：取得預打包模型權重（推薦，免轉檔）

直接從 Hugging Face 下載已打包好的 `packed_rkp4/`（約 8.6 GB）：

```bash
pip install -U huggingface_hub
hf download Liao00a00/MiniCPM5-15B-A2.5B-RK3588-RKP4 --local-dir /userdata/minicpm5_15b
```

<details>
<summary>或展開查看：從上游官方模型自行離線打包（方式 B）</summary>

1. 從 Hugging Face 取得 `openbmb/MiniCPM5-15B-A2.5B`（轉為 `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` 並保留 `tokenizer.json`）與 `openbmb/MiniCPM5-15B-A2.5B-DSpark`（`model.safetensors`）。
2. 執行以下打包指令：
```bash
mkdir -p /userdata/minicpm5_15b/packed_rkp4
g++ -O3 -std=c++17 convert_experts_to_rkp4.cpp -o convert_experts_to_rkp4

python3 pack_minicpm5_15b_rkp4.py \
  /userdata/minicpm5_15b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  /userdata/minicpm5_15b/packed_rkp4

./convert_experts_to_rkp4 \
  /userdata/minicpm5_15b/packed_rkp4/minicpm5_experts_q4.bin \
  /userdata/minicpm5_15b/packed_rkp4/minicpm5_experts_rkp4.bin
rm -f /userdata/minicpm5_15b/packed_rkp4/minicpm5_experts_q4.bin

python3 pack_dspark_rkp4.py \
  /userdata/minicpm5_15b/dspark/model.safetensors \
  /userdata/minicpm5_15b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  /userdata/minicpm5_15b/packed_rkp4/minicpm5_dspark_rkp4.bin
```
</details>

### 步驟二：編譯 RK3588 C++ 推論引擎

```bash
g++ -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16 \
  minicpm5_15b_npu.cpp -o /userdata/minicpm5_15b/minicpm5_15b_npu \
  -I/usr/include -L/usr/lib -lrknnrt -lpthread -ldl
```

### 步驟三：鎖定效能頻率並啟動推論服務

```bash
# 建議鎖定 A76 大核與 NPU 為 performance 模式
for c in 4 5 6 7; do echo performance | sudo tee /sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor; done
echo performance | sudo tee /sys/class/devfreq/fdab0000.npu/governor

# 啟動 Ollama 相容 HTTP / NDJSON 串流服務（自動預載 + 1-token 預熱）
ulimit -n 65536
python3 minicpm_adapter.py \
  --host 127.0.0.1 \
  --port 8088 \
  --model-name minicpm5-15b \
  --mode dspark-tree \
  --max-tokens 160
```

### 步驟四：API 測試

```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-15b","prompt":"請用繁體中文簡短介紹 RK3588 邊緣運算的優勢","stream":false}'
```

---

## 授權與致謝

- 上游主模型：[OpenBMB / MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)（Apache-2.0）
- 推測解碼模型：OpenBMB MiniCPM5-15B-A2.5B-DSpark（Apache-2.0）
- 本倉庫推論引擎與打包工具：[Apache License 2.0](LICENSE)
