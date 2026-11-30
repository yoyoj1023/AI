import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


checkpoint = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
model.eval()

texts = [
    "Transformers are easy to use.",
    "The setup was confusing and frustrating.",
]
# 不同長度的輸入會補齊到 batch 中最長句子的長度。
inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")

with torch.inference_mode():
    # attention_mask 讓模型忽略補齊用的 padding token。
    logits = model(**inputs).logits
    probabilities = torch.softmax(logits, dim=-1)

for text, scores in zip(texts, probabilities):
    class_id = scores.argmax().item()
    label = model.config.id2label[class_id]
    print(f"{label} ({scores[class_id].item():.3f}): {text}")
