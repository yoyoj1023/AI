import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


checkpoint = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
# Config 描述模型架構等設定；Auto 類別會依 checkpoint 選擇對應實作。
config = AutoConfig.from_pretrained(checkpoint)
print(f"Model architecture: {config.architectures[0]}")

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, config=config)
# eval() 和 inference_mode() 用於推論，不計算訓練梯度。
model.eval()

text = "The examples make this topic much easier to understand."
inputs = tokenizer(text, return_tensors="pt", truncation=True)

with torch.inference_mode():
    # logits 是模型原始分數，softmax 轉成各分類的機率。
    logits = model(**inputs).logits
    probabilities = torch.softmax(logits, dim=-1)[0]

class_id = probabilities.argmax().item()
label = model.config.id2label[class_id]
score = probabilities[class_id].item()

print(f"Text: {text}")
print(f"Prediction: {label} ({score:.3f})")
