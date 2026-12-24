import torch
import psutil
import os
import time
from transformers import AutoTokenizer, AutoModel


MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

process = psutil.Process(os.getpid())


def ram_mb():
    return process.memory_info().rss / (1024 ** 2)


print("=" * 60)
print("PUBMEDBERT RESOURCE BENCHMARK")
print("=" * 60)

# ------------------------------------------------------------
# 1. SYSTEM BEFORE MODEL
# ------------------------------------------------------------

print("\n[1] BEFORE LOADING MODEL")

ram_start = ram_mb()

print(f"Process RAM: {ram_start:.2f} MB")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")


# ------------------------------------------------------------
# 2. LOAD MODEL
# ------------------------------------------------------------

print("\n[2] LOADING PUBMEDBERT...")

load_start = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

model.eval()

load_time = time.perf_counter() - load_start

ram_loaded = ram_mb()

print("PubMedBERT loaded!")

print(f"Loading time: {load_time:.2f} seconds")
print(f"RAM after loading: {ram_loaded:.2f} MB")
print(f"RAM used by loading: {ram_loaded - ram_start:.2f} MB")

print("\nModel device:")
print(next(model.parameters()).device)


# ------------------------------------------------------------
# 3. TEST INPUT
# ------------------------------------------------------------

text = """
Medical symptoms:
fever, persistent cough, chest discomfort, fatigue

Medical query:
possible respiratory infection and differential diagnosis
"""

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=256
)

print("\n[3] INPUT INFORMATION")

print(f"Input tokens: {inputs['input_ids'].shape[1]}")
print(f"Maximum sequence length: 256")
print(f"Input device: {inputs['input_ids'].device}")


# ------------------------------------------------------------
# 4. WARM-UP
# ------------------------------------------------------------

print("\n[4] WARMING UP MODEL...")

with torch.no_grad():
    _ = model(**inputs)

print("Warm-up complete.")


# ------------------------------------------------------------
# 5. BENCHMARK
# ------------------------------------------------------------

print("\n[5] RUNNING BENCHMARK")
print("Running 10 inference passes...\n")

times = []
ram_values = []

for i in range(10):

    start_ram = ram_mb()
    start = time.perf_counter()

    with torch.no_grad():
        outputs = model(**inputs)

    end = time.perf_counter()
    end_ram = ram_mb()

    inference_time = end - start

    times.append(inference_time)
    ram_values.append(end_ram)

    print(
        f"Run {i + 1:02d}: "
        f"{inference_time:.4f} sec | "
        f"RAM: {end_ram:.2f} MB"
    )


# ------------------------------------------------------------
# 6. RESULTS
# ------------------------------------------------------------

average_time = sum(times) / len(times)
minimum_time = min(times)
maximum_time = max(times)

average_ram = sum(ram_values) / len(ram_values)

tokens = inputs["input_ids"].shape[1]

tokens_per_second = tokens / average_time

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"Device: {next(model.parameters()).device}")

print(f"\nAverage inference time: {average_time:.4f} seconds")
print(f"Fastest inference:       {minimum_time:.4f} seconds")
print(f"Slowest inference:       {maximum_time:.4f} seconds")

print(f"\nAverage process RAM:      {average_ram:.2f} MB")
print(f"Peak process RAM:        {max(ram_values):.2f} MB")

print(f"\nInput tokens:             {tokens}")
print(f"Throughput:               {tokens_per_second:.2f} tokens/sec")

print("\nGPU:")
if torch.cuda.is_available():
    print("CUDA available")
    print(
        f"GPU memory allocated: "
        f"{torch.cuda.memory_allocated() / 1024**2:.2f} MB"
    )
else:
    print("CUDA unavailable — PubMedBERT is running on CPU.")

print("=" * 60)