import json, time, numpy as np, matplotlib.pyplot as plt
import sys, os
# Python ko root folder dhundhne ke liye
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api.routes import route_query
from app.models.schemas import QueryRequest

# Test queries (Manually likhi hui 10 queries)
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
]

# Costs (Simulated per 100 tokens)
# Gemini Flash: $0.0001, Gemini Pro: $0.001, GPT-4 (Baseline): $0.003
avg_tokens = 100
cost_flash = 0.0001 * (avg_tokens / 1000)
cost_pro = 0.001 * (avg_tokens / 1000)
cost_gpt4 = 0.003 * (avg_tokens / 1000)

results = []
cache_hits = 0
total_latency = []
total_cost_ours = 0
total_cost_gpt4_baseline = 0  # Agar sab query GPT-4 se karte

for item in test_queries:
    query = item["query"]
    
    start = time.time()
    res = route_query(QueryRequest(query=query))
    latency = (time.time() - start) * 1000
    total_latency.append(latency)
    
    if res.source == "cache":
        cache_hits += 1
        total_cost_ours += 0.000001  # Cache hit means almost free
    else:
        # Actual cost based on model used
        if "flash" in res.model:
            total_cost_ours += cost_flash
        else:
            total_cost_ours += cost_pro
    
    # Baseline GPT-4 cost (agar hum directly expensive model use karte)
    total_cost_gpt4_baseline += cost_gpt4

# Calculations
avg_latency = np.mean(total_latency)
cache_rate = (cache_hits / len(test_queries)) * 100
cost_saving = ((total_cost_gpt4_baseline - total_cost_ours) / total_cost_gpt4_baseline) * 100

print("="*50)
print("📊 BENCHMARK RESULTS")
print(f"Total Test Queries: {len(test_queries)}")
print(f"Cache Hit Rate: {cache_rate:.2f}%")
print(f"Avg Latency (Our Router): {avg_latency:.2f} ms")
print(f"Total Cost (Our Router): ${total_cost_ours:.6f}")
print(f"Total Cost (GPT-4 Baseline): ${total_cost_gpt4_baseline:.6f}")
print(f"💰 Cost Savings: {cost_saving:.2f}%")

# ---------- Graphs ----------
plt.figure(figsize=(15, 5))

# Graph 1: Latency
plt.subplot(1, 3, 1)
plt.bar(["Our System", "GPT-4 (Simulated)"], [avg_latency, 500], color=['green', 'red'])
plt.title("Average Latency (ms)")
plt.ylabel("Milliseconds")

# Graph 2: Cost
plt.subplot(1, 3, 2)
plt.bar(["Our System", "GPT-4 Baseline"], [total_cost_ours, total_cost_gpt4_baseline], color=['blue', 'orange'])
plt.title("Total Cost ($)")
plt.ylabel("Cost in USD")

# Graph 3: Cache Performance (Pie Chart)
plt.subplot(1, 3, 3)
labels = ['Cache Hit', 'Cache Miss']
sizes = [cache_hits, len(test_queries) - cache_hits]
colors = ['gold', 'lightgray']
plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors)
plt.title("Cache Performance")

plt.tight_layout()
plt.savefig("benchmark_results.png")  # File save ho jayegi
print("📈 Graph saved as 'benchmark_results.png'")