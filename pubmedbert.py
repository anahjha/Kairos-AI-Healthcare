import torch
from transformers import AutoTokenizer, AutoModel


# ============================================================
# PUBMEDBERT CONFIGURATION
# ============================================================

MODEL_NAME = (
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
)


# ============================================================
# LOAD PUBMEDBERT
# ============================================================

print("Loading PubMedBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

model.eval()

print("PubMedBERT loaded!")


# ============================================================
# CREATE BIOMEDICAL EMBEDDING
# ============================================================

def get_embedding(text):
    """
    Convert biomedical text into a normalized
    PubMedBERT embedding using mean pooling.
    """

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]

    mask = attention_mask.unsqueeze(-1).expand(
        token_embeddings.size()
    ).float()

    summed = torch.sum(
        token_embeddings * mask,
        dim=1
    )

    counts = torch.clamp(
        mask.sum(dim=1),
        min=1e-9
    )

    embedding = summed / counts

    embedding = torch.nn.functional.normalize(
        embedding,
        p=2,
        dim=1
    )

    return embedding


# ============================================================
# PROCESS CLINICALBERT OUTPUT
# ============================================================

def process_medical_data(medical_data):
    """
    Process the medical information extracted by ClinicalBERT.

    ClinicalBERT provides:
        - symptoms
        - PubMed query

    PubMedBERT converts this information into a
    biomedical representation.
    """

    symptoms = medical_data.get("symptoms", [])
    pubmed_query = medical_data.get("pubmed_query", "")

    symptom_text = ", ".join(symptoms)

    medical_text = f"""
Medical symptoms:
{symptom_text if symptom_text else "No specific symptoms identified."}

Medical query:
{pubmed_query if pubmed_query else "No specific medical query generated."}
"""

    embedding = get_embedding(medical_text)

    return {
        "medical_text": medical_text.strip(),
        "embedding": embedding
    }