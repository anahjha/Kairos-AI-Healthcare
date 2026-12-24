import torch
from transformers import AutoTokenizer, AutoModel


# ============================================================
# CLINICALBERT CONFIGURATION
# ============================================================

MODEL_NAME = "medicalai/ClinicalBERT"


# ============================================================
# LOAD CLINICALBERT
# ============================================================

print("Loading ClinicalBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

model.eval()

print("ClinicalBERT loaded!")


# ============================================================
# MEDICAL CONCEPTS
# ============================================================

MEDICAL_CONCEPTS = {
    "fatigue": [
        "fatigue",
        "tiredness",
        "feeling tired",
        "exhaustion",
        "feeling exhausted",
        "low energy"
    ],

    "dizziness": [
        "dizziness",
        "dizzy",
        "lightheadedness",
        "feeling lightheaded",
        "feeling faint"
    ],

    "weight loss": [
        "weight loss",
        "losing weight",
        "lost weight",
        "unintentional weight loss",
        "unexplained weight loss"
    ],

    "fever": [
        "fever",
        "high temperature",
        "elevated temperature"
    ],

    "cough": [
        "cough",
        "coughing"
    ],

    "shortness of breath": [
        "shortness of breath",
        "difficulty breathing",
        "breathing difficulty",
        "breathlessness"
    ],

    "chest pain": [
        "chest pain",
        "pain in my chest",
        "chest discomfort"
    ],

    "headache": [
        "headache",
        "head pain"
    ],

    "nausea": [
        "nausea",
        "feeling nauseous",
        "feeling sick"
    ],

    "vomiting": [
        "vomiting",
        "throwing up",
        "threw up"
    ],

    "abdominal pain": [
        "abdominal pain",
        "stomach pain",
        "pain in my stomach"
    ],

    "diarrhea": [
        "diarrhea",
        "loose stools"
    ],

    "sore throat": [
        "sore throat",
        "throat pain",
        "painful throat"
    ],

    "runny nose": [
        "runny nose",
        "nose running"
    ]
}


# ============================================================
# CREATE TEXT EMBEDDING
# ============================================================

def get_embedding(text):
    """
    Convert medical text into a ClinicalBERT embedding.
    """

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # CLS representation
    embedding = outputs.last_hidden_state[:, 0, :]

    # Normalize for cosine similarity
    embedding = torch.nn.functional.normalize(
        embedding,
        p=2,
        dim=1
    )

    return embedding


# ============================================================
# CLINICALBERT SEMANTIC SIMILARITY
# ============================================================

def calculate_similarity(text1, text2):
    """
    Calculate semantic similarity between two pieces of text.
    """

    embedding1 = get_embedding(text1)
    embedding2 = get_embedding(text2)

    similarity = torch.nn.functional.cosine_similarity(
        embedding1,
        embedding2
    ).item()

    return similarity


# ============================================================
# EXTRACT MEDICAL CONCEPTS
# ============================================================

def extract_medical_data(user_message):
    """
    Use ClinicalBERT to identify medically relevant concepts
    from a patient's natural-language description.

    Returns structured information that can later be sent
    to PubMed.
    """

    user_text = user_message.lower()

    detected_concepts = []
    concept_scores = []

    # --------------------------------------------------------
    # First check explicit medical phrases.
    # This gives reliable matches for obvious symptoms.
    # --------------------------------------------------------

    for concept, phrases in MEDICAL_CONCEPTS.items():

        matched_phrase = None

        for phrase in phrases:

            if phrase in user_text:
                matched_phrase = phrase
                break

        if matched_phrase:

            # ClinicalBERT confirms semantic relevance
            score = calculate_similarity(
                user_message,
                concept
            )

            detected_concepts.append(concept)

            concept_scores.append({
                "concept": concept,
                "matched_phrase": matched_phrase,
                "similarity": round(score, 4)
            })

    # --------------------------------------------------------
    # If no direct concepts were found, use ClinicalBERT
    # semantic similarity against the concept vocabulary.
    # --------------------------------------------------------

    if not detected_concepts:

        for concept in MEDICAL_CONCEPTS.keys():

            score = calculate_similarity(
                user_message,
                concept
            )

            concept_scores.append({
                "concept": concept,
                "matched_phrase": None,
                "similarity": round(score, 4)
            })

        # Sort by semantic similarity
        concept_scores.sort(
            key=lambda x: x["similarity"],
            reverse=True
        )

        # Keep only the strongest candidates
        # and require a reasonable similarity.
        for item in concept_scores[:3]:

            if item["similarity"] >= 0.65:
                detected_concepts.append(
                    item["concept"]
                )

    # Remove duplicates while preserving order
    detected_concepts = list(
        dict.fromkeys(detected_concepts)
    )

    # --------------------------------------------------------
    # BUILD PUBMED SEARCH QUERY
    # --------------------------------------------------------
    #
    # Instead of:
    #
    #     fatigue dizziness
    #
    # use:
    #
    #     "fatigue" AND "dizziness"
    #
    # This makes PubMed search for papers relevant to the
    # combination of detected medical concepts.
    # --------------------------------------------------------

    if detected_concepts:

        pubmed_query = " AND ".join(
            f'"{concept}"'
            for concept in detected_concepts
        )

    else:

        pubmed_query = ""

    # --------------------------------------------------------
    # Structured output
    # --------------------------------------------------------

    medical_data = {
        "original_text": user_message,
        "symptoms": detected_concepts,
        "pubmed_query": pubmed_query,
        "clinicalbert_scores": concept_scores
    }

    return medical_data


# ============================================================
# OLD PAPER RANKING FUNCTION
# ============================================================
# Kept temporarily so we don't lose the previous working code.
# We will not use this in the new pipeline.
# ============================================================

def rank_papers(query, papers):

    ranked_papers = []

    for paper in papers:

        text = (
            paper["title"]
            + ". "
            + paper["abstract"]
        )

        score = calculate_similarity(
            query,
            text
        )

        paper_with_score = paper.copy()

        paper_with_score["relevance_score"] = score

        ranked_papers.append(
            paper_with_score
        )

    ranked_papers.sort(
        key=lambda paper: paper["relevance_score"],
        reverse=True
    )

    return ranked_papers