# Transformers 經典基礎範例

這個專案以幾個小程式示範 Hugging Face Transformers 第 2 章的核心流程：使用 `pipeline`、載入模型與 Tokenizer、將文字轉成模型輸入，以及讀取模型輸出。每支程式都可以獨立執行。

## 建立環境

請在此專案目錄中，以 Python 3.10 或更新版本建立 `.venv`。以下指令適用於 Windows PowerShell：

```powershell
cd C:\VScode\github\AI\examples\0004-using-transformers
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

完成後執行任一範例，例如：

```powershell
python .\01_pipeline_classification.py
```

使用完畢可執行 `deactivate` 離開虛擬環境。

## 範例導覽

| 檔案 | 重點 |
| --- | --- |
| `01_pipeline_classification.py` | 用 `pipeline` 做情緒分類，並一次處理多筆文字。 |
| `02_tokenizer.py` | 觀察文字如何轉成 token ID，以及 padding、truncation 和 attention mask。 |
| `03_model_inference.py` | 載入模型設定、Tokenizer 與分類模型，從 logits 算出預測。 |
| `04_batch_inference.py` | 將多筆文字整理成 batch，一次交給模型推論。 |

`pipeline` 會包裝模型載入、輸入處理和輸出整理；需要了解或控制各步驟時，可以直接使用 Tokenizer 和模型。

## 注意事項

- 第一次執行各範例時會從 Hugging Face Hub 下載對應模型；需要網路連線，並預留磁碟空間。
- 範例可在 CPU 上執行，但推論速度會比 GPU 慢。
- 範例模型主要處理英文；中文輸入不一定可靠。模型預測分數也不代表答案正確的保證。
