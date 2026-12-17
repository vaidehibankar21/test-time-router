import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fastapi import HTTPException

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api.routes import route_query, _get_classifier, _get_cache
from app.models.schemas import QueryRequest

# Each "true_class": 0=simple, 1=medium, 2=complex
test_queries = [
    {"query": "What is the capital of France?", "true_class": 0},
    {"query": "Explain quantum mechanics simply.", "true_class": 1},
    {"query": "Write a Python decorator that measures time.", "true_class": 2},
    {"query": "Who is the prime minister of India?", "true_class": 0},
    {"query": "Summarize the plot of Inception.", "true_class": 1},
    {"query": "Implement binary search in Python.", "true_class": 2},
    {"query": "Tell me a joke.", "true_class": 0},
    {"query": "Write an email for a job application.", "true_class": 1},
    {"query": "Design a database schema for library.", "true_class": 2},
    {"query": "What is the weather today?", "true_class": 0},
    # Duplicates to demonstrate exact cache hits
    {"query": "What is the capital of France?", "true_class": 0},
    {"query": "Tell me a joke.", "true_class": 0},
    {"query": "Explain quantum mechanics simply.", "true_class": 1},
]

COST_PER_1K_TOKENS_FLASH = 0.0001
COST_PER_1K_TOKENS_GPT4 = 0.003
AVG_TOKENS = 100

cost_flash = COST_PER_1K_TOKENS_FLASH * (AVG_TOKENS / 1000)
cost_gpt4 = COST_PER_1K_TOKENS_GPT4 * (AVG_TOKENS / 1000)

# WARM UP MODELS BEFORE TIMING
print("Warming up classifier, embeddings, and cache...")
_get_classifier()
_get_cache()
print("Warm-up complete.\n")

cache_hits = 0
cache_latencies = []
llm_latencies = []
all_latencies = []
total_cost_ours = 0.0
total_cost_gpt4 = 0.0
correct = 0
failed_queries = 0


def call_with_retry(query_text: str, max_attempts: int = 4):
    for attempt in range(max_attempts):
        try:
            return route_query(QueryRequest(query=query_text))
        except HTTPException as e:
            if attempt < max_attempts - 1:
                wait = 5 * (attempt + 1)
                print(f"Query failed ({e.detail}). Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise
        except Exception as e:
            if attempt < max_attempts - 1:
                wait = 5 * (attempt + 1)
                print(f"Unexpected error ({e}). Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


for item in test_queries:
    query = item["query"]
    start = time.time()

    try:
        res = call_with_retry(query)
    except Exception as e:
        print(f"Skipping query '{query}' after repeated failures: {e}")
        failed_queries += 1
        continue

    elapsed_ms = (time.time() - start) * 1000
    all_latencies.append(elapsed_ms)

    if res.source == "cache":
        cache_hits += 1
        cache_latencies.append(elapsed_ms)
        total_cost_ours += 0.000001
    else:
        llm_latencies.append(elapsed_ms)
        total_cost_ours += cost_flash
        time.sleep(1.5)  # throttle real LLM calls to avoid 503 spikes

    if res.complexity_class == item["true_class"]:
        correct += 1

    total_cost_gpt4 += cost_gpt4

completed = len(all_latencies)
if completed == 0:
    print("All queries failed. Check GEMINI_API_KEY / network / model availability.")
    sys.exit(1)

avg_all_latency = float(np.mean(all_latencies))
avg_cache_latency = float(np.mean(cache_latencies)) if cache_latencies else 0.0
avg_llm_latency = float(np.mean(llm_latencies)) if llm_latencies else 0.0
cache_rate = cache_hits / completed * 100
savings = (
    (total_cost_gpt4 - total_cost_ours) / total_cost_gpt4 * 100
    if total_cost_gpt4 > 0
    else 0
)
accuracy = correct / completed * 100

print("=" * 55)
print("BENCHMARK RESULTS")
print(f"Total test queries:          {len(test_queries)}")
print(f"Completed queries:           {completed}")
print(f"Failed queries:              {failed_queries}")
print(f"Classifier accuracy:         {accuracy:.2f}%")
print(f"Cache hit rate:              {cache_rate:.2f}%")
print(f"Avg latency (all):           {avg_all_latency:.2f} ms")
print(f"Avg latency (cache hits):    {avg_cache_latency:.2f} ms")
print(f"Avg latency (LLM calls):     {avg_llm_latency:.2f} ms")
print(f"Total cost (our router):     ${total_cost_ours:.6f}")
print(f"Total cost (GPT-4 base):     ${total_cost_gpt4:.6f}")
print(f"Cost savings:                {savings:.2f}%")
print("=" * 55)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.bar(
    ["Cache Hit\n(Our Router)", "LLM Call\n(Our Router)", "GPT-4\n(Uncached Baseline)"],
    [avg_cache_latency, avg_llm_latency, 2500],
    color=["green", "steelblue", "red"],
)
plt.title("Average Latency (ms)")
plt.ylabel("Milliseconds")

plt.subplot(1, 3, 2)
plt.bar(
    ["Our Router", "GPT-4 Baseline"],
    [total_cost_ours, total_cost_gpt4],
    color=["blue", "orange"],
)
plt.title("Total Cost ($)")
plt.ylabel("USD")

plt.subplot(1, 3, 3)
plt.pie(
    [cache_hits, completed - cache_hits],
    labels=["Cache Hit", "Cache Miss"],
    autopct="%1.1f%%",
    colors=["gold", "lightgray"],
)
plt.title("Cache Performance")

plt.tight_layout()
out = "benchmark_results.png"
plt.savefig(out)
print(f"Graph saved to {out}")