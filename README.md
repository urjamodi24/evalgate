# EvalGate: an LLM evaluation harness with a CI quality gate

A small RAG (retrieval-augmented generation) API, plus the system that keeps it honest. A fixed
test set of 50 questions is scored for faithfulness, relevancy, correctness and refusal
correctness. Every pull request runs the suite in GitHub Actions against the real Docker image
and is blocked from merging if quality drops below the thresholds.

> **Status:** Phases 1 to 4 are done: RAG app, eval harness, CI gate, and free deployment to
> Render (only commits that pass the eval go live). The final README with the before/after
> results table comes next. See [docs/ROADMAP.md](docs/ROADMAP.md).
> No LLM results are published yet: real numbers will come from real runs, not estimates.

## Repository layout

```
.
├── app/                      # The RAG app (system under test)
│   ├── main.py               #   FastAPI: POST /upload, POST /ask, GET /health
│   ├── rag.py                #   ingest (pypdf -> splitter -> Chroma) and answer (retrieve -> gate -> LLM)
│   ├── llm.py                #   provider switch: groq | gemini | ollama | extractive (+ optional paid)
│   ├── retry.py              #   waits out free-tier rate limits (honors Retry-After), 503 when exhausted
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
│   ├── check_thresholds.py   #   CI gate: exit 1 if faithfulness < 0.85 or refusal < 0.90
│   ├── retrieval_sweep.py    #   offline: which chunk/top-k/gate settings put the answer in context
│   └── reports/              #   report_<timestamp>.json (baseline/ holds committed reference runs)
├── tests/                    # pytest: scorers, gate, test-set integrity, API, report glue
├── .github/workflows/
│   ├── eval.yml              # PR gate: pytest -> docker compose up -> eval -> thresholds
│   └── deploy.yml            # Render deploy, only for main commits that passed Eval
├── deploy/render_deploy.py   # deploy the exact evaluated commit, wait, smoke-test the live URL
├── render.yaml               # free Render web service (auto-deploy off)
├── DEPLOY.md                 # runbook + how the design maps to AWS
├── Dockerfile                # multi-stage, slim, non-root, embedding model baked in
├── docker-compose.yml        # app + Chroma volume + health check
├── docs/
│   ├── ROADMAP.md
│   ├── BUILD_STEPS.md        # every step, done and to do
│   ├── CI_SETUP.md           # GitHub secrets, variables, branch protection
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
pytest                                     # 73 tests, no API key needed
uvicorn app.main:app --port 8000           # terminal 1: start the app
python -m eval.run_eval --label my-run     # terminal 2: upload the PDFs, run 50 questions, write a report
```

With the defaults (`LLM_PROVIDER=extractive`, no `JUDGE_PROVIDER`), everything runs offline
with no key. For real numbers, still free, get a Groq key (https://console.groq.com/keys, no
credit card) and set in `.env`:

```bash
LLM_PROVIDER=groq               # or gemini (free AI Studio key) / ollama (local, no key)
GROQ_API_KEY=...
JUDGE_PROVIDER=groq             # turns on RAGAS faithfulness + answer_relevancy
```

The whole project runs at $0: free Groq tier, local embeddings, local Chroma, GitHub Actions.
Anthropic, OpenAI and Bedrock are supported too, but optional.

Or run everything the way CI does (Docker):

```bash
docker compose up -d --build --wait
python -m eval.run_eval
python -m eval.check_thresholds        # exit 1 = the PR would be blocked
docker compose down -v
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
