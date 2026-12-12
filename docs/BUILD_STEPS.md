# EvalGate: every step to build this project

✅ = done. ⬜ = to do. **(You)** = a step only you can do, because it needs your accounts or your computer.

## 0. Setup

- ⬜ **(You)** Install Python 3.11+ and Git. Docker Desktop is needed later, for Phase 3 and Phase 4.
- ✅ **(You)** Create the GitHub repo `urjamodi24/evalgate` and the `Desktop\EvalGate` folder.
- ⬜ **(You)** Clone the repo into the folder, or `git init` there and add the remote:
  `git remote add origin https://github.com/urjamodi24/evalgate.git`
- ⬜ **(You)** Get one LLM API key: Anthropic (console.anthropic.com), OpenAI, or AWS Bedrock access.
  You need it for real numbers. Everything else runs without a key.

## Phase 1: RAG app ✅

1. ✅ `app/config.py`: all settings come from env vars (provider, model, chunk size, overlap, top-k, refusal distance).
2. ✅ `app/embeddings.py`: free local embeddings (all-MiniLM-L6-v2).
3. ✅ `app/llm.py`: provider switch (anthropic / openai / bedrock / extractive offline mode).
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

## Phase 3: CI/CD ⬜ (we check in before starting)

16. ⬜ `eval/check_thresholds.py`: reads the report and exits 1 if faithfulness < `EVAL_MIN_FAITHFULNESS` (0.85) or refusal_correctness < `EVAL_MIN_REFUSAL_CORRECTNESS` (0.90).
17. ⬜ `.github/workflows/eval.yml`: on every PR to main, run docker-compose up, then the eval, then the threshold check. Upload the report as an artifact and write a job summary.
18. ⬜ `.github/workflows/deploy.yml`: runs on push to main, only if eval passed.
19. ⬜ **(You)** Add repo secrets in GitHub (Settings → Secrets and variables → Actions): `ANTHROPIC_API_KEY` (or OpenAI), plus AWS ones for deploy.
20. ⬜ **(You)** Turn on branch protection for `main` and require the "eval" check, so a failing eval blocks the merge.
21. ⬜ Open a test PR that deliberately breaks something (for example removing the refusal rule from the prompt) and screenshot the blocked merge. That screenshot is good resume evidence.

## Phase 4: Docker + AWS ⬜

22. ⬜ `Dockerfile`: multi-stage, slim, non-root, embedding model baked in.
23. ⬜ `docker-compose.yml`: app + Chroma volume + health check.
24. ⬜ `DEPLOY.md`: S3, ECR, ECS Fargate task definition, CloudWatch logs, least-privilege IAM, EC2 fallback.
25. ⬜ Optional: Terraform for the core AWS resources. Nothing gets deployed.

## Phase 5: README + results ⬜

26. ⬜ **(You + me)** Run the eval with a real LLM, baseline config (for example `CHUNK_SIZE=500`, `CHUNK_OVERLAP=0`).
27. ⬜ Change one knob (for example `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=100`, or the refusal gate) and run again.
28. ⬜ Commit both reports to `eval/reports/baseline/` and fill the before/after table from them. No invented numbers.
29. ⬜ Final README: description, Mermaid diagram, stack table with the reasons, results, what I learned, cost note, 3-command setup.
30. ⬜ **(You)** Pin the repo on your GitHub profile and add one resume bullet that quotes the real numbers.
