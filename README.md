# EvalGate: an LLM evaluation harness with a CI quality gate

A small RAG (retrieval-augmented generation) API, plus the system that keeps it honest. A fixed
test set of 50 questions is scored for faithfulness, relevancy, correctness and refusal
correctness. The plan is for every pull request to run the suite and be blocked if quality
drops (Phase 3).

> **Status:** Phases 1 (RAG app) and 2 (eval harness) are done. CI, Docker/AWS and the final
> README with the before/after results table come next. See [docs/ROADMAP.md](docs/ROADMAP.md).
> No LLM results are published yet: real numbers will come from real runs, not estimates.

## Repository layout

```
.
├── app/                      # The RAG app (system under test)
│   ├── main.py               #   FastAPI: POST /upload, POST /ask, GET /health
│   ├── rag.py                #   ingest (pypdf -> splitter -> Chroma) and answer (retrieve -> gate -> LLM)
│   ├── llm.py                #   provider switch: anthropic | openai | bedrock | extractive
│   ├── prompts.py            #   system prompt and the exact refusal sentence
│   ├── embeddings.py         #   local all-MiniLM-L6-v2 (free, no key)
│   ├── config.py             #   every knob is an env var
│   └── text.py               #   tokenizing helpers shared with the scorers
├── eval/                     # The evaluation harness
│   ├── test_cases.json       #   50 cases (33 answerable, 17 should-refuse)
│   ├── documents/            #   3 fictional company PDFs + their Markdown sources
│   ├── build_documents.py    #   Markdown -> PDF
│   ├── scorers.py            #   refusal, correctness, lexical faithfulness, aggregation
│   ├── backends.py           #   RAGAS judge backend + no-key lexical fallback
│   ├── run_eval.py           #   CLI: run the suite, write a JSON report, print a summary
│   └── reports/              #   report_<timestamp>.json (baseline/ holds committed reference runs)
├── tests/                    # pytest: scorers, test-set integrity, API, report glue
├── docs/
│   ├── ROADMAP.md
│   └── DESIGN_DECISIONS.md   # why each choice was made
├── requirements.txt          # app runtime (goes in the Docker image)
├── requirements-eval.txt     # app + RAGAS + test tools
├── .env.example
└── pyproject.toml
```

## Run it locally

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-eval.txt
cp .env.example .env                                   # Windows: copy .env.example .env
```

Then:

```bash
pytest                                     # 40 tests, no API key needed
uvicorn app.main:app --port 8000           # terminal 1: start the app
python -m eval.run_eval --label my-run     # terminal 2: upload the PDFs, run 50 questions, write a report
```

With the defaults (`LLM_PROVIDER=extractive`, no `JUDGE_PROVIDER`), everything runs offline
with no key. For real numbers, set in `.env`:

```bash
LLM_PROVIDER=anthropic          # or openai / bedrock
ANTHROPIC_API_KEY=...
JUDGE_PROVIDER=anthropic        # turns on RAGAS faithfulness + answer_relevancy
```

Try the API by hand:

```bash
curl -F "file=@eval/documents/lumora_employee_handbook.pdf" localhost:8000/upload
curl -H "Content-Type: application/json" -d '{"question":"How many PTO days do employees get?"}' localhost:8000/ask
```

Interactive docs: http://localhost:8000/docs

## What a run prints

This is real output from the offline baseline (`extractive` provider, lexical judge), committed
at `eval/reports/baseline/report_extractive_lexical_smoke.json`. It shows how the harness
works; it is **not** an LLM result.

```
Metric                  Score   Scored
--------------------------------------
faithfulness            1.000       28
answer_relevancy        0.619       33
refusal_correctness     0.820       50
correctness             0.712       33
retrieval_hit           0.939       33
--------------------------------------
cases=50  errors=0  false_refusals=7  missed_refusals=2
```

The baseline copies sentences straight from the context, so it's faithful by construction, but
it refuses too often (7 false refusals) and still misses 2 refusals. That's the gap a real
LLM is supposed to close, and the harness measures it.

## Results

Pending. The before/after table (Phase 5) will be filled only from committed report files
produced by real LLM runs.
