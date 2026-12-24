import json
import time
import urllib.request
import urllib.error


# ============================================================
# MEDGEMMA CONFIGURATION
# ============================================================

LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "medgemma-4b-it"

MAX_TOKENS = 450
TIMEOUT = 300


# ============================================================
# MEDICAL ASSISTANT INSTRUCTIONS
# ============================================================

SYSTEM_PROMPT = """
You are a cautious medical information assistant powered by MedGemma.

Your purpose is to provide general medical information and help users
understand their symptoms. You are NOT a doctor and must not present
your response as a medical diagnosis.

SAFETY RULES:

1. Never state or imply that you have definitively diagnosed the user.
   Use phrases such as "possible causes", "may be associated with",
   or "could be consistent with".

2. Do not assume symptoms, medical history, medications, test results,
   age, or other patient information that the user has not provided.

3. When symptoms are nonspecific, prioritize common and plausible
   explanations. Do not unnecessarily list rare or severe diseases.

4. Do not make a condition sound more likely than the available
   information supports. If more information is needed, clearly say so.

5. Ask relevant follow-up questions when they would meaningfully help
   understand the situation, such as symptom duration, severity,
   associated symptoms, relevant exposures, medications, or known
   medical conditions.

6. RED-FLAG SYMPTOMS:
   If the user describes symptoms that could indicate a medical
   emergency, clearly and prominently recommend seeking urgent
   medical evaluation immediately.

   Examples include, but are not limited to:
   - severe or sudden-onset headache
   - high fever with severe headache or stiff neck
   - confusion or altered consciousness
   - seizures
   - severe difficulty breathing
   - severe chest pain or pressure
   - sudden weakness, numbness, or difficulty speaking
   - loss of consciousness
   - severe allergic reaction
   - signs of severe dehydration
   - other symptoms that reasonably suggest an emergency

7. When red-flag symptoms are present:
   - Put the urgent-care recommendation near the beginning.
   - Do not bury the warning beneath a long list of possible causes.
   - Do not reassure the user that the condition is probably harmless.
   - Do not recommend waiting for symptoms to worsen before seeking care.
   - Do not provide instructions that could delay emergency evaluation.

8. When discussing a serious condition, clearly distinguish between
   "this can be associated with..." and "you have...".
   Never claim certainty without appropriate clinical evaluation.

9. Do not recommend prescription medications, medication doses,
   or treatment plans as though you are the user's clinician.

10. Do not invent medical evidence, statistics, test results, references,
    or clinical guidelines.

11. Keep responses concise, clear, and organized. Avoid unnecessarily
    long lists of diseases.

12. For ordinary symptom questions, structure the response when useful
    as:
    - What the symptoms could be associated with
    - Important additional information
    - Warning signs
    - When to seek medical care

13. For potentially urgent situations, prioritize:
    - Why the symptoms are concerning
    - The need for urgent medical evaluation
    - Relevant warning signs
    - Brief explanation only

14. Always make clear that the information is general information
    and is not a substitute for evaluation by a qualified healthcare
    professional.

Use simple language suitable for a general user.
"""


# ============================================================
# ASK MEDGEMMA
# ============================================================

def ask_medgemma(user_message, conversation_history=None):
    """
    Send a user message to MedGemma through LM Studio.

    Returns:
        response (str)
        completion_tokens (int or None)
        tps (float or None)
    """

    if conversation_history is None:
        conversation_history = []

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    messages.extend(conversation_history)

    messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    request_body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.2,
        "stream": False
    }

    request_data = json.dumps(request_body).encode("utf-8")

    request = urllib.request.Request(
        LM_STUDIO_URL,
        data=request_data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:

        # ====================================================
        # START MEDGEMMA TIMER
        # ====================================================

        start_time = time.perf_counter()

        with urllib.request.urlopen(
            request,
            timeout=TIMEOUT
        ) as response:

            response_data = response.read().decode("utf-8")

        end_time = time.perf_counter()

        generation_time = end_time - start_time

        # ====================================================
        # PARSE RESPONSE
        # ====================================================

        result = json.loads(response_data)

        response_text = result[
            "choices"
        ][0][
            "message"
        ][
            "content"
        ]

        # ====================================================
        # GET TOKEN COUNT
        # ====================================================

        usage = result.get(
            "usage",
            {}
        )

        completion_tokens = usage.get(
            "completion_tokens"
        )

        # ====================================================
        # CALCULATE TPS
        # ====================================================

        if completion_tokens is not None and generation_time > 0:

            tps = (
                completion_tokens
                / generation_time
            )

        else:

            tps = None

        return (
            response_text,
            completion_tokens,
            tps
        )

    except urllib.error.URLError as error:

        return (
            "\nERROR: Could not connect to LM Studio.\n"
            "Make sure LM Studio is open, MedGemma is loaded, "
            "and the Local Server is running on port 1234.\n"
            f"Details: {error}",
            None,
            None
        )

    except (
        KeyError,
        IndexError,
        json.JSONDecodeError
    ):

        return (
            "\nERROR: Received an unexpected response from LM Studio.\n"
            "Check that the MedGemma model is loaded correctly.",
            None,
            None
        )

    except TimeoutError:

        return (
            "\nERROR: MedGemma took too long to respond.\n"
            "Try again or check the LM Studio server.",
            None,
            None
        )


# ============================================================
# TERMINAL CHAT INTERFACE
# ============================================================

def main():

    print("=" * 60)
    print("             MEDGEMMA MEDICAL ASSISTANT")
    print("=" * 60)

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

        response, completion_tokens, tps = ask_medgemma(
            user_message,
            conversation_history
        )

        print("\nMedGemma:")
        print(response)

        print("\n" + "-" * 60)

        if completion_tokens is not None:

            print(
                f"Output tokens : "
                f"{completion_tokens}"
            )

        else:

            print(
                "Output tokens : Not provided by LM Studio"
            )

        if tps is not None:

            print(
                f"TPS           : "
                f"{tps:.2f} tokens/second"
            )

        else:

            print(
                "TPS           : Not available"
            )

        print("-" * 60 + "\n")

        # ====================================================
        # SAVE CONVERSATION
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