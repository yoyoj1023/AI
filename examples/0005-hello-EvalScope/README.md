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
