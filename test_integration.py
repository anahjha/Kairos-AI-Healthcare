import requests
import xml.etree.ElementTree as ET
import torch
from transformers import AutoTokenizer, AutoModel

# -----------------------------
# 1. Load ClinicalBERT
# -----------------------------

print("Loading ClinicalBERT...")

tokenizer = AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
model = AutoModel.from_pretrained("medicalai/ClinicalBERT")

print("ClinicalBERT loaded!\n")


# -----------------------------
# 2. Search PubMed
# -----------------------------

query = "fatigue dizziness weight loss"

search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

search_params = {
    "db": "pubmed",
    "term": query,
    "retmode": "json",
    "retmax": 5
}

search_response = requests.get(search_url, params=search_params)
search_data = search_response.json()

pmids = search_data["esearchresult"]["idlist"]

print("PubMed search successful!")
print("PMIDs:", pmids)


# -----------------------------
# 3. Retrieve PubMed abstracts
# -----------------------------

fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

fetch_params = {
    "db": "pubmed",
    "id": ",".join(pmids),
    "retmode": "xml"
}

fetch_response = requests.get(fetch_url, params=fetch_params)

root = ET.fromstring(fetch_response.text)


# -----------------------------
# 4. Use ClinicalBERT
# -----------------------------

print("\nAnalyzing PubMed articles with ClinicalBERT...\n")

# Represent the user's symptoms
query_inputs = tokenizer(
    query,
    return_tensors="pt",
    truncation=True,
    max_length=256
)

with torch.no_grad():
    query_output = model(**query_inputs)

query_embedding = query_output.last_hidden_state[:, 0, :]


# Analyze each PubMed article
for article in root.findall(".//PubmedArticle"):

    pmid = article.findtext(".//PMID")
    title = article.findtext(".//ArticleTitle")

    abstract_parts = article.findall(".//AbstractText")

    abstract = " ".join(
        part.text for part in abstract_parts
        if part.text
    )

    if not abstract:
        continue

    abstract_inputs = tokenizer(
        abstract,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    with torch.no_grad():
        abstract_output = model(**abstract_inputs)

    abstract_embedding = abstract_output.last_hidden_state[:, 0, :]

    # Calculate similarity
    similarity = torch.nn.functional.cosine_similarity(
        query_embedding,
        abstract_embedding
    ).item()

    print("PMID:", pmid)
    print("TITLE:", title)
    print("RELEVANCE SCORE:", round(similarity, 4))
    print("-" * 80)