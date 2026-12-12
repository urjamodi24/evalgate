# Roadmap: LLM Evaluation Harness with CI/CD

The goal is one repo that shows an interviewer you can treat an LLM feature like any
other production dependency: measure it, gate releases on it, and ship it in a container.
The RAG app is deliberately small. The evaluation harness and the CI gate are the product.

Each phase ends with something that runs, and with a sentence you can say in an interview.

---

## Phase 1: The RAG app (the system under test) ✅

**Build**
- `POST /upload`: PDF in, text extracted per page, split with a recursive character
  splitter, embedded locally, stored in Chroma. Re-uploading the same file replaces it.
- `POST /ask`: retrieve top-k chunks, refuse early if nothing is relevant enough, otherwise
  call the LLM with a strict "answer only from context" prompt. Returns the answer, a
  `refused` flag, and source citations (file, page, chunk text, distance).
- `GET /health` for container health checks.
- One provider switch, `LLM_PROVIDER`. Free: `groq`, `gemini`, `ollama`, `extractive`.
  Optional paid: `anthropic`, `openai`, `bedrock`. The `extractive` provider needs no API key, so tests and local demos run end to end for free.

**Deliverables:** `app/`, `requirements.txt`, `.env.example`, API tests.

**What you can say:** "I kept the app boring on purpose: fixed-size chunking, top-k
retrieval, one prompt. Every knob (chunk size, overlap, top-k, refusal distance) is an env
var, because the point was to change one knob and let the eval tell me if it helped."

---

## Phase 2: The evaluation harness (the star) ✅

**Build**
- Three fictional company PDFs (handbook, product guide, API reference), generated from
  Markdown in the repo. Fictional on purpose: the model can't answer from memory, so a
  correct answer proves retrieval worked and a wrong one is a real hallucination.
- `eval/test_cases.json`: 50 cases, 33 answerable and 17 should-refuse (absent-but-plausible
  topics, false premises, and general-knowledge questions the docs don't cover).
- Scorers:
  - `refusal_correctness` (custom, deterministic): refused when it should, answered when it should.
  - `correctness` (custom, deterministic): key-fact recall against the expected answer.
  - `faithfulness` and `answer_relevancy` via RAGAS with an LLM judge, plus a deterministic
    lexical grounding fallback so the harness still runs with no judge key (the report says
    which method produced each number).
- `eval/run_eval.py`: loads cases, ingests the PDFs, calls `/ask`, scores, writes
  `eval/reports/report_<timestamp>.json`, prints a summary table.
- pytest suite for the scorers themselves (known-good scores high, hallucination scores
  low, correct refusal scores high, and more).

**Deliverables:** `eval/`, `tests/`, a first real report.

**What you can say:** "The eval harness has its own unit tests. If the thing that guards
production is wrong, everything downstream is wrong, so I test the judge before I trust it."

---

## Phase 3: CI/CD with GitHub Actions ✅

**Build**
- `.github/workflows/eval.yml`: on every PR to `main`, build and start the app with
  docker-compose, wait for `/health`, run the eval, read aggregate scores, and fail the job
  if `faithfulness < EVAL_MIN_FAITHFULNESS` (default 0.85) or
  `refusal_correctness < EVAL_MIN_REFUSAL` (default 0.90). Upload the report as an artifact
  and post a summary to the job page.
- `.github/workflows/deploy.yml`: runs only on push to `main`, and only if the eval run for
  that commit passed (`workflow_run` + conclusion check). Deploys that commit to Render (free).
- Branch protection on `main` requiring the eval check, so a failing eval blocks the merge.
- Runs on free resources: Groq's free tier for the app model and the judge. The key comes
  from GitHub Secrets. The gate fails closed: no key, no pass. PRs from forks
  (which get no secrets) must be re-run by a maintainer.
- A minimal Dockerfile + docker-compose land here too, because CI starts the app with them.
  Phase 4 hardens them and adds the AWS runbook.

**What you can say:** "Prompt and retrieval changes go through the same merge gate as code.
A PR that drops refusal correctness below 0.90 cannot merge, and the report artifact shows
exactly which questions regressed."

---

## Phase 4: Docker + free deployment ✅

**Build**
- Multi-stage `Dockerfile` (slim, non-root, embedding model baked in, demo PDFs seeded on
  startup because free hosts have no persistent disk, listens on `$PORT`).
- `docker-compose.yml`: app + named volume for Chroma + health check.
- **Free hosting on Render** (no credit card): `render.yaml` Blueprint with auto-deploy off.
  `deploy.yml` deploys only commits that passed the eval, pins the exact commit through
  Render's API, waits until it's live, and smoke-tests the live URL.
- `DEPLOY.md` runbook: setup, operations, rollback, security, and a section mapping the same
  design onto AWS (ECR, ECS Fargate, S3, CloudWatch, least-privilege IAM) for interviews.
  AWS isn't used because it isn't free.

**What you can say:** "Production only ever runs a commit that passed the eval. The deploy
pins the evaluated SHA, waits for the rollout, and fails the pipeline if the live service
can't answer a known question."

---

## Phase 5: README (what recruiters read)

**Build**
- One-paragraph description, Mermaid architecture diagram, tech-stack table with the
  *why* for each choice, local setup in 3 commands, AWS cost note.
- **Results table** from real eval runs: baseline config vs tuned config (for example
  chunk 500 → chunk 1000 with overlap 100, or adding the retrieval-distance refusal gate).
  Every number in that table will come from a report JSON committed to the repo. Until
  those runs happen, the table is clearly marked as pending, never invented.
- "What I learned": 3 to 5 trade-offs you actually hit.

**What you can say:** "I changed one variable at a time, and the table links to the
reports, so anyone can rerun it."

---

## What you'll need to provide, and when

| When | What | Why |
|---|---|---|
| Before real numbers (Phase 2 runs, Phase 5 table) | A **free** Groq API key (no credit card). Gemini's free key or a local Ollama model also work | The app's answers and the RAGAS judge need a real model. Everything in this project runs at $0. |
| Phase 3 | A GitHub repo (private is fine) | To run Actions and set branch protection |
| Phase 4 | A free Render account (sign in with GitHub, no card) and a Render API key | Free hosting for the live demo |
