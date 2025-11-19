from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("facebook/seamless-m4t-v2-large")

source_texts = "Hello, how are you?"

enc = tokenizer(
    source_texts,                 # list of str
    padding=True,      
    src_lang="vie",           # hoặc padding="longest"/"max_length"
    truncation=True,
    return_tensors="pt"
)

print(enc.input_ids)