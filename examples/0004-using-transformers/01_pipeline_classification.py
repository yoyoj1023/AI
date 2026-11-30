from transformers import pipeline


# pipeline 會自動處理 Tokenizer、模型推論和輸出整理。
classifier = pipeline(
    "text-classification",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)

texts = [
    "I really enjoyed learning about Transformers.",
    "This movie was disappointing.",
]

# 傳入文字清單即可一次處理多筆輸入。
for text, result in zip(texts, classifier(texts)):
    print(f"{result['label']} ({result['score']:.3f}): {text}")
