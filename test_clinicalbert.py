from transformers import AutoTokenizer, AutoModel

print("Loading ClinicalBERT...")

tokenizer = AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
model = AutoModel.from_pretrained("medicalai/ClinicalBERT")

print("ClinicalBERT loaded successfully!")

text = "Patient presents with fatigue, dizziness and weight loss."

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=256
)

outputs = model(**inputs)

print("Input processed successfully!")
print("Output shape:", outputs.last_hidden_state.shape)