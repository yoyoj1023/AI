from transformers import AutoTokenizer


checkpoint = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
# Tokenizer 必須和模型使用相容的 checkpoint。
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

texts = [
    "Transformers turn text into tokens.",
    "A tokenizer also prepares model inputs.",
]
# padding 對齊 batch 長度，truncation 則避免輸入超過模型限制。
inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    return_tensors="pt",
)

# input_ids 是 token 編號；attention_mask 標示哪些位置不是 padding。
print("input_ids:")
print(inputs["input_ids"])
print("\nattention_mask:")
print(inputs["attention_mask"])
# 解碼可將 token 編號轉回可讀文字。
print("\nDecoded first input:")
print(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True))
