# EvalGate: every step to build this project

✅ = done. ⬜ = to do. **(You)** = a step only you can do, because it needs your accounts or your computer.

## 0. Setup

- ⬜ **(You)** Install Python 3.11+ and Git. Docker Desktop is needed later, for Phase 3 and Phase 4.
- ✅ **(You)** Create the GitHub repo `urjamodi24/evalgate` and the `Desktop\EvalGate` folder.
- ⬜ **(You)** Clone the repo into the folder, or `git init` there and add the remote:
  `git remote add origin https://github.com/urjamodi24/evalgate.git`
- ⬜ **(You)** Get a **free** Groq API key at https://console.groq.com/keys (no credit card).
  You need it for real numbers. Everything else runs without a key.
  Alternatives, also free: a Google AI Studio key (https://aistudio.google.com/apikey), or
  Ollama (https://ollama.com) to run a model on your own computer with no key at all.

## Phase 1: RAG app ✅

1. ✅ `app/config.py`: all settings come from env vars (provider, model, chunk size, overlap, top-k, refusal distance).
2. ✅ `app/embeddings.py`: free local embeddings (all-MiniLM-L6-v2).
3. ✅ `app/llm.py`: provider switch (free: groq / gemini / ollama / extractive offline mode; optional paid: anthropic / openai / bedrock).
4. ✅ `app/prompts.py`: "answer only from context" prompt and the exact refusal sentence.
5. ✅ `app/rag.py`: PDF → pages → chunks → Chroma, and question → retrieve → distance gate → LLM → answer + citations.
6. ✅ `app/main.py`: FastAPI `POST /upload`, `POST /ask`, `GET /health`.
7. ✅ `tests/test_app.py`: upload, ask, refusal, idempotent re-upload, bad input.

## Phase 2: Eval harness ✅

8. ✅ `eval/documents/source/*.md`: 3 fictional company documents.
9. ✅ `eval/build_documents.py`: turns them into PDFs.
10. ✅ `eval/test_cases.json`: 50 cases (33 answerable, 17 should-refuse).
11. ✅ `eval/scorers.py`: refusal_correctness, correctness, lexical faithfulness, retrieval_hit, aggregation.
12. ✅ `eval/backends.py`: RAGAS faithfulness + answer_relevancy (judge LLM), with a no-key fallback.
13. ✅ `eval/run_eval.py`: runs all cases, writes `eval/reports/report_<timestamp>.json`, prints a table.
14. ✅ `tests/`: 40 pytest tests (scorers, test-set integrity, API, report).
15. ✅ Offline baseline run, committed at `eval/reports/baseline/`.

**(You) Check it on your machine:**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-eval.txt
pytest
uvicorn app.main:app --port 8000          (terminal 1)
python -m eval.run_eval --label first-run (terminal 2)
```
That runs offline with no key. For real (free) LLM numbers, put `LLM_PROVIDER=groq`,
`JUDGE_PROVIDER=groq` and your `GROQ_API_KEY` in `.env`, restart the app, and run the eval again.

## Phase 3: CI/CD ✅ (code done; GitHub settings are yours)

16. ✅ `eval/check_thresholds.py`: exits 1 if faithfulness < `EVAL_MIN_FAITHFULNESS` (0.85) or refusal_correctness < `EVAL_MIN_REFUSAL_CORRECTNESS` (0.90). Fails closed on missing metrics or request errors. 9 tests.
17. ✅ `Dockerfile` + `docker-compose.yml`: CI starts the real container image.
18. ✅ `.github/workflows/eval.yml`: on every PR to main, pytest, then docker compose up, eval, gate. Uploads the report artifact and writes a score table to the run page.
19. ✅ `.github/workflows/deploy.yml`: runs after Eval passes on a push to main and deploys exactly that commit. Off until `DEPLOY_ENABLED=true` (Phase 4).
20. ⬜ **(You)** Push the code to GitHub.
21. ⬜ **(You)** Add the free `GROQ_API_KEY` secret (see docs/CI_SETUP.md).
22. ⬜ **(You)** Open one PR so the checks appear, then add a branch rule on `main` requiring **Unit tests** and **LLM eval gate**.
23. ⬜ **(You + me)** Demo PR that deliberately breaks the refusal rule, to screenshot the blocked merge (steps in docs/CI_SETUP.md).

## Phase 4: Docker + free deployment ✅ (code done; Render account is yours)

24. ✅ `Dockerfile` (multi-stage, slim, non-root, model baked in, seeds demo PDFs, listens on `$PORT`) and `docker-compose.yml`.
25. ✅ `render.yaml`: free Render web service, auto-deploy off.
26. ✅ `deploy/render_deploy.py` + `.github/workflows/deploy.yml`: after Eval passes on main, deploy that exact commit, wait until live, smoke-test the URL. 6 tests.
27. ✅ `DEPLOY.md`: runbook, plus how the same design maps to AWS (for interviews).
28. ⬜ **(You)** Sign up at render.com with GitHub (no card). New → Blueprint → pick the repo → paste your Groq key.
29. ⬜ **(You)** Create a Render API key; add GitHub secret `RENDER_API_KEY` and variables `RENDER_SERVICE_ID`, `RENDER_SERVICE_URL`, `DEPLOY_ENABLED=true` (DEPLOY.md, step 2).
30. ⬜ **(You)** Merge a small PR and watch Eval → Deploy → "Deployed ✅".

## Phase 5: README + results ⬜

31. ⬜ **(You + me)** Run the eval with a real LLM, baseline config (for example `CHUNK_SIZE=500`, `CHUNK_OVERLAP=0`).
32. ⬜ Change one knob (for example `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=100`, or the refusal gate) and run again.
33. ⬜ Commit both reports to `eval/reports/baseline/` and fill the before/after table from them. No invented numbers.
34. ⬜ Final README: description, Mermaid diagram, stack table with the reasons, results, what I learned, cost note, 3-command setup.
35. ⬜ **(You)** Pin the repo on your GitHub profile and add one resume bullet that quotes the real numbers.
