import time

from clinicalbert import extract_medical_data
from pubmedbert import process_medical_data
from medgemma import ask_medgemma


# ============================================================
# CLINICALBERT → PUBMEDBERT
# ============================================================

def get_medical_analysis(user_message):
    """
    Medical processing pipeline:

    User
        ↓
    ClinicalBERT
        ↓
    PubMedBERT

    Returns:
        medical_data
        pubmedbert_result
        clinicalbert_time
        pubmedbert_time
    """

    # ========================================================
    # 1. CLINICALBERT
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 1: CLINICALBERT")
    print("=" * 70)

    clinical_start = time.perf_counter()

    medical_data = extract_medical_data(user_message)

    clinical_end = time.perf_counter()

    clinicalbert_time = clinical_end - clinical_start

    symptoms = medical_data.get("symptoms", [])
    pubmed_query = medical_data.get("pubmed_query", "")

    print("\nDetected medical concepts:")

    if symptoms:
        for symptom in symptoms:
            print(f"  - {symptom}")
    else:
        print("  No specific medical concepts detected.")

    if pubmed_query:
        print("\nMedical query generated:")
        print(f"  {pubmed_query}")

    print(
        f"\nClinicalBERT processing time: "
        f"{clinicalbert_time:.4f} seconds"
    )

    # ========================================================
    # 2. PUBMEDBERT
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 2: PUBMEDBERT")
    print("=" * 70)

    print("Processing medical information with PubMedBERT...")

    pubmedbert_start = time.perf_counter()

    pubmedbert_result = process_medical_data(
        medical_data
    )

    pubmedbert_end = time.perf_counter()

    pubmedbert_time = (
        pubmedbert_end - pubmedbert_start
    )

    print("PubMedBERT processing complete.")

    print(
        f"PubMedBERT processing time: "
        f"{pubmedbert_time:.4f} seconds"
    )

    return (
        medical_data,
        pubmedbert_result,
        clinicalbert_time,
        pubmedbert_time
    )


# ============================================================
# BUILD MEDGEMMA PROMPT
# ============================================================

def build_medgemma_prompt(
    user_message,
    medical_data,
    pubmedbert_result
):
    """
    Build the medical-information prompt sent to MedGemma.
    """

    symptoms = ", ".join(
        medical_data.get("symptoms", [])
    )

    medical_text = pubmedbert_result.get(
        "medical_text",
        ""
    )

    prompt = f"""
The user provided the following medical question or
symptom description:

{user_message}

ClinicalBERT identified these medical concepts:

{symptoms if symptoms else "No specific medical concepts identified."}

PubMedBERT processed the following biomedical information:

{medical_text}

Use the processed medical information to provide a
cautious, general medical-information response.

IMPORTANT SAFETY INSTRUCTIONS:

- Do not diagnose the user.
- Do not claim that the user definitely has a disease.
- Clearly distinguish possible causes from confirmed diagnoses.
- Do not invent medical facts, statistics, references, or test results.
- Do not assume medical history, medications, age, or other information
  that the user has not provided.
- Ask relevant follow-up questions when appropriate.
- If symptoms could indicate an emergency, recommend appropriate
  urgent medical evaluation.
- Keep the answer concise and understandable.
- Medical information is supporting context, not proof of the
  user's condition.
- Always make clear that this is general medical information and
  not a substitute for evaluation by a qualified healthcare professional.

Provide a cautious and understandable response.
"""

    return prompt


# ============================================================
# MAIN MEDICAL ASSISTANT
# ============================================================

def main():

    print("=" * 70)
    print("      CLINICALBERT + PUBMEDBERT + MEDGEMMA")
    print("=" * 70)

    print(
        "\nMake sure LM Studio is running with MedGemma loaded."
    )

    print("Type 'exit' to quit.\n")

    conversation_history = []

    while True:

        user_message = input("You: ").strip()

        if not user_message:
            continue

        if user_message.lower() == "exit":

            print("\nGoodbye.")
            break

        # ====================================================
        # TOTAL PIPELINE START
        # ====================================================

        total_start = time.perf_counter()

        # ====================================================
        # CLINICALBERT → PUBMEDBERT
        # ====================================================

        (
            medical_data,
            pubmedbert_result,
            clinicalbert_time,
            pubmedbert_time
        ) = get_medical_analysis(
            user_message
        )

        # ====================================================
        # 3. MEDGEMMA
        # ====================================================

        print("\n" + "=" * 70)
        print("STEP 3: MEDGEMMA")
        print("=" * 70)

        medgemma_prompt = build_medgemma_prompt(
            user_message,
            medical_data,
            pubmedbert_result
        )

        print(
            "\nSending processed medical information to MedGemma..."
        )

        # ----------------------------------------------------
        # MEDGEMMA TIME
        # ----------------------------------------------------

        medgemma_start = time.perf_counter()

        result = ask_medgemma(
            medgemma_prompt,
            conversation_history
        )

        medgemma_end = time.perf_counter()

        medgemma_time = (
            medgemma_end - medgemma_start
        )

        # ====================================================
        # HANDLE MEDGEMMA RESULT
        # ====================================================

        if isinstance(result, tuple):

            response = result[0]

            completion_tokens = (
                result[1]
                if len(result) > 1
                else None
            )

            tps = (
                result[2]
                if len(result) > 2
                else None
            )

        else:

            response = result
            completion_tokens = None
            tps = None

        # ====================================================
        # TOTAL PIPELINE TIME
        # ====================================================

        total_end = time.perf_counter()

        total_time = (
            total_end - total_start
        )

        # ====================================================
        # DISPLAY RESPONSE
        # ====================================================

        print("\nMedGemma:")
        print(response)

        # ====================================================
        # PERFORMANCE RESULTS
        # ====================================================

        print("\n" + "=" * 70)
        print("                 PERFORMANCE")
        print("=" * 70)

        print(
            f"ClinicalBERT time : "
            f"{clinicalbert_time:.4f} seconds"
        )

        print(
            f"PubMedBERT time   : "
            f"{pubmedbert_time:.4f} seconds"
        )

        print(
            f"MedGemma time     : "
            f"{medgemma_time:.4f} seconds"
        )

        print(
            f"Total pipeline    : "
            f"{total_time:.4f} seconds"
        )

        if completion_tokens is not None:
            print(
                f"MedGemma output tokens : "
                f"{completion_tokens}"
            )
        else:
            print(
                "MedGemma output tokens : "
                "Not provided"
            )

        if tps is not None:
            print(
                f"MedGemma TPS            : "
                f"{tps:.2f} tokens/second"
            )
        else:
            print(
                "MedGemma TPS            : "
                "Not available"
            )

        print("=" * 70)

        print("\n")

        # ====================================================
        # SAVE CONVERSATION HISTORY
        # ====================================================

        conversation_history.append(
            {
                "role": "user",
                "content": user_message
            }
        )

        conversation_history.append(
            {
                "role": "assistant",
                "content": response
            }
        )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()