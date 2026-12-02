# 用 EvalScope 評測 Ollama 模型

這個範例透過 Ollama 的 OpenAI 相容 API，使用 EvalScope 對本機模型執行 GSM8K 小樣本評測。模型不會載入到 Python 或 Transformers；推論由 Ollama 服務負責。

## 環境需求

- Windows、Python 3.11
- Ollama 已安裝並啟動
- 本機已有要評測的模型
- 網路連線：EvalScope 第一次執行時需要取得評測資料集

這個範例的虛擬環境建立在本資料夾的 `.venv`，不會和 repository 其他範例共用。

## 安裝

如果 PowerShell 目前位於 repository 根目錄，先切換到本範例資料夾：

```powershell
Set-Location .\examples\0005-hello-EvalScope
```

接著在 `examples/0005-hello-EvalScope` 目錄建立環境並安裝依賴：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

## 確認 Ollama

```powershell
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

本範例預設評測 `qwen3.5:4b`。如果本機模型名稱不同，請把下方 `--model` 的值改成 `ollama list` 顯示的名稱。

## 執行小樣本評測

在 `examples/0005-hello-EvalScope` 目錄執行：

```powershell
.\.venv\Scripts\evalscope.exe eval --model qwen3.5:4b --api-url http://127.0.0.1:11434/v1 --api-key ollama --eval-type openai_api --datasets gsm8k --limit 5 --work-dir .\outputs
```

`--api-key ollama` 是佔位值；本機 Ollama API 不驗證這個 key。評測結果會顯示在終端機，詳細輸出寫到本資料夾的 `outputs`。

`--limit 5` 是連線與流程測試，不足以代表模型整體能力。要擴大評測，可增加 limit 或移除該參數；資料集越大，執行時間也越長。

## Ollama Context Length

ARC-AGI-2 的題目提示較長，Ollama 預設可用的 context 可能不足。請在 Ollama 桌面程式開啟 **Settings**，將 **Context Length** 設為至少 **16k（16384 tokens）**，再執行評測。設定會增加記憶體用量。

執行 `ollama ps`，確認模型載入後 `CONTEXT` 欄位至少為 `16384`（或顯示 `16k`）。若仍顯示舊值，請讓模型重新載入後再確認。

`--generation-config` 的 `max_tokens` 是模型**輸出長度上限**，不會增加 Ollama 的 context 長度。此版本的 CLI 使用逗號分隔 `key=value`，例如：

```powershell
--generation-config temperature=0,max_tokens=4096
```

## 同時評測 ARC-AGI-2 和 GSM8K

在 `--datasets` 後列出多個資料集，即可在同一個 run 中評測；`--limit 5` 是每個資料集各取 5 題：

```powershell
.\.venv\Scripts\evalscope.exe eval --model qwen3.5:4b --model-id qwen3.5-4b --api-url http://127.0.0.1:11434/v1 --api-key ollama --eval-type openai_api --datasets arc_agi_2 gsm8k --limit 5 --generation-config temperature=0,max_tokens=4096 --work-dir .\outputs
```

ARC-AGI-2 的公開 test set 有 120 題；正式評測時移除 `--limit 5`。GSM8K 也會跑完整資料集，因此總耗時會增加。兩個資料集的分數是各自計算，請分開比較。

## 比較兩個 Ollama 模型

`evalscope eval` 的 `--model` 一次指定一個模型。要比較兩個模型在相同基準的分數，分別執行兩次評測，並使用相同資料集、樣本數與生成設定。以下範例同時測 ARC-AGI-2 和 GSM8K；模型名稱取自 `ollama list`，請依本機清單調整。

```powershell
.\.venv\Scripts\evalscope.exe eval --model "hf.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive:latest" --model-id "qwen3.5-4b-uncensored" --api-url http://127.0.0.1:11434/v1 --api-key ollama --eval-type openai_api --datasets arc_agi_2 gsm8k --limit 5 --generation-config temperature=0,max_tokens=4096 --work-dir .\outputs
```

```powershell
.\.venv\Scripts\evalscope.exe eval --model "qwen3.5:4b" --model-id "qwen3.5-4b" --api-url http://127.0.0.1:11434/v1 --api-key ollama --eval-type openai_api --datasets arc_agi_2 gsm8k --limit 5 --generation-config temperature=0,max_tokens=4096 --work-dir .\outputs
```

兩次執行會在 `outputs` 下各自建立帶時間戳的結果資料夾。每個模型都有自己的 `report.html`；要在同一個頁面並排比較，使用 EvalScope Dashboard：

```powershell
.\.venv\Scripts\python.exe -m pip install "evalscope[service]==1.15.1"
.\.venv\Scripts\evalscope.exe service --outputs .\outputs
```

開啟終端機顯示的網址（預設 `http://127.0.0.1:9000`），在報告列表勾選兩份評測結果並按 **Compare**。Dashboard 可比較 2–3 份報告。若之前已用相同資料集與設定評測其中一個模型，可以直接重用該報告，只需評測另一個模型。

## 本次實測結果

使用 EvalScope 1.15.1、Ollama `qwen3.5:4b`（4.2B、Q4_K_M）和 GSM8K `main` 子集，抽測 5 題：

| 指標 | 結果 |
| --- | ---: |
| 正確題數 | 3 / 5 |
| Accuracy | 60% |
| 平均輸出速度 | 15.39 tokens/s |
| 平均請求延遲 | 153.172 秒 |

這只是小樣本 smoke test，不代表正式 benchmark 成績。延遲是本次本機環境與 EvalScope 預設 API batch 設定下的觀察值；不同硬體、批次大小和模型生成長度都會影響結果。完整 HTML 與 JSON 報告位於 `outputs/<時間戳>/reports/`。

## 常見問題

- **連線失敗**：確認 Ollama 桌面程式正在執行，並可存取 `http://127.0.0.1:11434`。
- **找不到模型**：用 `ollama list` 確認名稱與 tag，並更新 `--model`。
- **找不到資料集或下載失敗**：第一次評測需要網路取得 GSM8K 資料集。
- **中文或答案格式不符合預期**：GSM8K 是英文數學題；不同模型的回答格式可能影響自動評分。先查看輸出中的 prediction，再判讀分數。

## 參考

- [EvalScope Quick Start](https://evalscope.readthedocs.io/en/latest/get_started/basic_usage.html)
- [Ollama OpenAI 相容 API](https://docs.ollama.com/api/openai-compatibility)
