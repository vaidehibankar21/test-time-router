# 🚀 Test-Time Router

**An intelligent, cost-aware LLM routing system powered by DistilBERT, Gemini 2.5 Flash, FastAPI, and a two-tier semantic caching architecture.**

Test-Time Router is a machine learning-powered query routing system that classifies incoming user queries into three complexity levels — **Simple, Medium, and Complex** — using a fine-tuned DistilBERT classifier.

It combines intelligent query classification, LLM orchestration, and semantic caching to reduce redundant API calls, improve response efficiency, and optimize LLM usage costs.

---

## 📌 Architecture

The system follows a modular architecture consisting of a FastAPI backend, a two-tier caching layer, a DistilBERT complexity classifier, a model router, and a Gemini LLM client.

![Test-Time Router Architecture](assets/architecture.png)

### Architecture Workflow

1. **Client Request:** A client submits a query through the `POST /route` endpoint.
2. **FastAPI Backend:** Receives and validates the incoming JSON request.
3. **Tier 1 – Exact Cache:** Checks Redis or in-memory storage using an MD5-based query key.
4. **Tier 2 – Semantic Cache:** Searches FAISS for semantically similar queries using `all-MiniLM-L6-v2`. A similarity score greater than 0.92 is considered a cache match.
5. **Cache Hit:** Returns the previously stored response without making another LLM API call.
6. **Cache Miss:** Passes the query to the fine-tuned DistilBERT classifier.
7. **Complexity Classification:** Predicts one of three classes: Simple (0), Medium (1), or Complex (2).
8. **Model Router:** Determines the model routing configuration based on the predicted complexity.
9. **Gemini Client:** Sends the request to Gemini 2.5 Flash using the Google GenAI SDK, with retry and exponential backoff handling for temporary 503 errors.
10. **Cache Storage:** Stores the query embedding and generated response for future reuse.
11. **Response:** Returns a structured RouteResponse containing the response, source, model, complexity class, and latency.

---

## ✨ Key Features

- **DistilBERT Complexity Classification:** Classifies user queries into Simple, Medium, and Complex categories.
- **Intelligent LLM Routing:** Uses a dedicated routing module to manage model selection based on query complexity.
- **Two-Tier Caching:** Combines exact-match and semantic caching to avoid unnecessary LLM requests.
- **Exact Query Matching:** Uses MD5-based cache keys with Redis and an in-memory fallback.
- **Semantic Similarity Search:** Uses FAISS and Sentence Transformers (`all-MiniLM-L6-v2`) to identify similar queries.
- **Fault-Tolerant Gemini Client:** Implements retry logic, exponential backoff, and jitter for temporary 503 UNAVAILABLE errors.
- **REST API:** Provides a FastAPI endpoint with Pydantic v2 request validation and structured responses.
- **Performance Benchmarking:** Measures classifier accuracy, cache hit rate, response latency, and estimated cost savings.
- **Docker Support:** Supports containerized deployment.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.13 |
| Backend Framework | FastAPI 0.111.0 |
| ASGI Server | Uvicorn 0.30.1 |
| Data Validation | Pydantic 2.10+ |
| Machine Learning | PyTorch 2.6.0, Scikit-learn |
| NLP / Classification | Hugging Face Transformers, DistilBERT |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Vector Search | FAISS-CPU 1.13.2 |
| Caching | Redis 5.0.4, In-Memory Cache |
| LLM | Gemini 2.5 Flash |
| LLM Integration | Google GenAI SDK |
| Data Processing | NumPy 2.x |
| Document Processing | LangChain Community, LangChain Text Splitters |
| Visualization | Matplotlib |
| Testing | Pytest, HTTPX |
| Containerization | Docker |

---

## 📂 Project Structure

```text
test-time-router/
│
├── app/
│   ├── __init__.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py
│   │
│   └── services/
│       ├── __init__.py
│       ├── cache.py
│       ├── classifier.py
│       ├── embeddings.py
│       ├── ingestion.py
│       ├── llm_client.py
│       ├── router.py
│       └── vector_store.py
│
├── assets/
│   ├── architecture.png
│   ├── root.png
│   ├── route_llm.png
│   ├── route_cache.png
│   ├── swagger.png
│   ├── benchmark_terminal.png
│   └── benchmark_results.png
│
├── data/
│   ├── raw/
│   │   └── sample.txt
│   └── processed/
│       └── complexity_dataset.json
│
├── models/
│   └── classifier/
│       └── final/
│
├── scripts/
│   ├── benchmark.py
│   ├── fine_tune_bert.py
│   ├── generate_dataset.py
│   └── test_faiss.py
│
├── tests/
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `main.py` | FastAPI application entry point |
| `routes.py` | API endpoint and request orchestration |
| `config.py` | Environment configuration and validation |
| `schemas.py` | Pydantic request and response models |
| `cache.py` | Exact and semantic caching implementation |
| `classifier.py` | DistilBERT classification wrapper |
| `embeddings.py` | Sentence Transformer embedding generation |
| `llm_client.py` | Gemini API integration and retry handling |
| `router.py` | Complexity-based model routing |
| `vector_store.py` | FAISS vector storage |
| `benchmark.py` | Performance and cost benchmarking |
| `fine_tune_bert.py` | DistilBERT fine-tuning |
| `generate_dataset.py` | Synthetic classification dataset generation |

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.13
- Git
- Google Gemini API key
- Docker (optional)
- Redis (optional)

### 1. Clone the Repository

```powershell
git clone https://github.com/<your-username>/test-time-router.git

cd test-time-router
```

### 2. Create a Virtual Environment

```powershell
python -m venv venv313
```

Activate the environment:

```powershell
.\venv313\Scripts\Activate.ps1
```

For Linux/macOS:

```bash
python3 -m venv venv313
source venv313/bin/activate
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

**Windows Note:** If Windows Smart App Control blocks executable files during installation, use compatible pre-built wheels and launch Uvicorn through Python:

```powershell
python -m uvicorn app.main:app --reload
```

### 4. Configure Environment Variables

Create a `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Configure the following variables:

```env
GEMINI_API_KEY=your_gemini_api_key_here
REDIS_URL=redis://localhost:6379
TEST_MODE=FALSE
```

Replace the placeholder with your actual Gemini API key.

**Security:** Never commit your `.env` file or expose your API key in a public repository.

### 5. Start Redis (Optional)

Redis can be started using Docker:

```powershell
docker run -d -p 6379:6379 redis:7-alpine
```

If Redis is unavailable, the application automatically falls back to in-memory caching.

### 6. Generate Dataset and Fine-Tune DistilBERT

Run the dataset generation script:

```powershell
python scripts/generate_dataset.py
```

Fine-tune the classifier:

```powershell
python scripts/fine_tune_bert.py
```

The generated dataset is saved in:

```text
data/processed/complexity_dataset.json
```

The trained classifier is saved in:

```text
models/classifier/final/
```

This is a one-time setup unless you want to regenerate the dataset or retrain the classifier.

### 7. Run the Application

Start the FastAPI server:

```powershell
python -m uvicorn main:app --reload
```

The application will run at:

**API:** http://127.0.0.1:8000

**Swagger Documentation:** http://127.0.0.1:8000/docs

---

## 🔌 API Documentation

### 1. GET /

Returns a basic application status message.

**Example Response:**

```json
{
  "message": "Test-Time-Router is running."
}
```

### 2. GET /health

Checks whether the API is running.

**Example Response:**

```json
{
  "status": "ok"
}
```

### 3. POST /route

The primary endpoint. Accepts a user query and processes it through the caching, classification, and LLM routing pipeline.

**Request:**

```json
{
  "query": "What is the capital of France?"
}
```

**Response – Cache Miss (LLM):**

```json
{
  "response": "The capital of France is Paris.",
  "source": "llm",
  "model": "gemini-2.5-flash",
  "complexity_class": 0,
  "latency_ms": 7939.33
}
```

**Response – Cache Hit:**

```json
{
  "response": "The capital of France is Paris.",
  "source": "cache",
  "model": "cached",
  "complexity_class": -1,
  "latency_ms": 133.32
}
```

The values above are example responses. Actual latency and classification results depend on the request, cache state, and API conditions.

---

## 🧪 Testing the API

Once the server is running, use the following PowerShell commands.

### Health Check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### First Request – LLM Route

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/route `
  -ContentType "application/json" `
  -Body '{"query":"What is the capital of France?"}'
```

### Second Request – Exact Cache Hit

Send the same query again:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/route `
  -ContentType "application/json" `
  -Body '{"query":"What is the capital of France?"}'
```

The system should return the stored response if the cache entry is available.

### Semantic Cache Test

Try a semantically similar query:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/route `
  -ContentType "application/json" `
  -Body '{"query":"What is the capital city of France?"}'
```

If the semantic similarity score exceeds 0.92 and a matching entry exists, the cached response can be returned.

---

## 📊 Benchmark Results

Run the benchmark script:

```powershell
python scripts/benchmark.py
```

### Sample Benchmark Results

The following results were obtained from a test run containing 13 queries.

| Metric | Result |
|---|---:|
| Total Test Queries | 13 |
| Completed Queries | 13 |
| Failed Queries | 0 |
| Classifier Accuracy | 53.85% |
| Cache Hit Rate | 23.08% |
| Average Cache Hit Latency | 0.34 ms |
| Average LLM Latency | 7599.78 ms |
| Average Overall Latency | 5846.07 ms |
| Total Cost (Our Router) | $0.000103 |
| GPT-4 Baseline Cost (Simulated) | $0.003900 |
| Estimated Cost Savings | 97.36% |

### Benchmark Observations

- All 13 benchmark queries completed successfully.
- The cache bypassed the LLM for matching queries.
- Average cache-hit latency was 0.34 ms in this benchmark run.
- LLM latency included temporary Gemini 503 UNAVAILABLE retry backoff.
- The simulated GPT-4 baseline was used for cost comparison.

**Note:** These are results from a particular benchmark run, not guaranteed production performance. GPT-4 baseline figures are illustrative estimates, not measurements from actual GPT-4 API calls.

The benchmark script also generates a Matplotlib chart showing latency, cost comparison, and cache-hit distribution.

---

## 🐳 Docker Deployment

Build the Docker image:

```powershell
docker build -t test-time-router .
```

Run the container:

```powershell
docker run --env-file .env -p 8000:8000 test-time-router
```

Access the API:

```text
http://127.0.0.1:8000
```

---

## 🧪 Running Tests

Execute the test suite using Pytest:

```powershell
pytest
```

---

## ⚠️ Known Limitations

1. **Classifier Accuracy:** The current DistilBERT classifier was fine-tuned on approximately 350 synthetic queries generated using Gemini. Its benchmark accuracy was 53.85%. A larger, human-verified dataset is needed to improve classification reliability.

2. **Cache Persistence:** The FAISS semantic index is stored in memory per process and is not persisted across server restarts.

3. **Model Routing:** All three complexity classes currently use Gemini 2.5 Flash. The previously intended Gemini 2.5 Pro endpoint was unavailable for new API users, so a distinct stronger model tier is not currently active.

4. **Authentication:** API key authentication, user-level rate limiting, and request quotas are not yet implemented. Additional protection is needed before public deployment.

5. **Cost Baseline:** GPT-4 comparison figures are illustrative estimates used for benchmarking.

---

## 🚀 Future Improvements

- Improve classifier accuracy using a larger, human-labeled query dataset.
- Implement persistent FAISS indexing to retain semantic cache entries across restarts.
- Introduce separate model tiers for different query complexity levels when suitable model endpoints are available.
- Add API key authentication and per-user rate limiting.
- Integrate Prometheus and OpenTelemetry for monitoring latency and cache performance.
- Improve caching strategies and optimize semantic similarity thresholds.
- Expand benchmarking with larger datasets and more diverse query types.

---

## 🔧 Troubleshooting

### 1. Application Control Blocks Installation

**Problem:** Windows Smart App Control blocks temporary executable files during package installation.

**Solution:** Prefer compatible pre-built wheels for packages such as NumPy, Scikit-learn, and other dependencies instead of compiling them from source.

### 2. Uvicorn Executable Blocked

**Problem:**

```text
Program 'uvicorn.exe' failed to run:
Application Control policy blocked.
```

**Solution:**

```powershell
python -m uvicorn main:app --reload
```

### 3. ModuleNotFoundError

**Problem:**

```text
ModuleNotFoundError: No module named 'app.models.schemas'
```

**Solution:**

- Verify that all required application directories contain `__init__.py`.
- Ensure `schemas.py` is located inside `app/models/`.
- Run the application from the project root directory.

### 4. Gemini 404 NOT_FOUND

**Problem:**

```text
404 NOT_FOUND: models/gemini-2.5-pro
```

**Solution:** Verify the configured Gemini model name and use an endpoint available to your API account. The current configuration uses Gemini 2.5 Flash.

### 5. Redis Connection Timeout

**Message:**

```text
Redis not available. Using in-memory fallback.
```

**Explanation:** This is expected if Redis is not running. The application can continue using its in-memory cache fallback.

---

## 📜 License

This project is licensed under the **MIT License**.

See the `LICENSE` file for more information.

---

## 👩‍💻 Author

**Vaidehi Bankar**

B.Tech Computer Science and Engineering

GitHub: [@VaidehiBankar21](https://github.com/VaidehiBankar21)

---

<p align="center">
  <b>Test-Time Router</b><br>
  Intelligent Query Classification • Cost-Aware LLM Routing • Semantic Caching
</p>
