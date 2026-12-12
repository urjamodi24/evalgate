# Design decisions (Phases 1 and 2)

Each entry: what I chose, why, and what I gave up. These are the answers to "why did you do it
that way?" in an interview.

## The app

**FastAPI.** Typed request/response models (Pydantic) give validation and an OpenAPI page for
free, and sync endpoints run in a threadpool, which suits blocking LangChain and Chroma calls.
Trade-off: none worth noting at this size.

**LangChain, used thinly.** Only the text splitter, the Chroma wrapper and the chat-model
classes. Those three give one interface over Anthropic, OpenAI and Bedrock, which is what the
"provider via env var" requirement needs. No chains or agents: the RAG flow is 20 lines of
plain Python in `app/rag.py`, so it's easy to read and to debug.

**Chroma in embedded mode.** No server, no account, no cost, persists to a directory (a Docker
volume later). Fine up to hundreds of thousands of chunks on one node. Trade-off: one writer
process, no horizontal scaling. The swap point for a hosted vector DB (pgvector, OpenSearch)
is `RagService` only.

**Local embeddings (all-MiniLM-L6-v2 via Chroma's ONNX build).** Free, no key, no GPU, no
PyTorch, identical on a laptop, in CI and in the container. Trade-off: weaker retrieval than a
large hosted embedding model. The eval's `retrieval_hit` metric tells us if that ever becomes
the bottleneck.

**Recursive character chunking, default 1000 characters with 100 overlap, top-k 4.** Simple
and well understood. All three are env vars because they are the main levers for the
before/after experiments.

**Two layers of refusal.**
1. A *retrieval gate*: if no chunk is within cosine distance 0.75 of the question, refuse
   without calling the LLM. It's cheap, deterministic, and can't be argued around by the prompt.
2. A *prompt rule*: answer only from context, else reply with one exact sentence.
   This covers "a related chunk was retrieved, but it doesn't contain the answer".

The exact refusal sentence is a contract between the app and the eval: detecting it is a
string match, not a judge call.

**An `extractive` provider with no LLM.** It returns the best-matching context sentence or
refuses. It lets tests, local demos and PRs from forks (which can't read CI secrets) run the
whole pipeline for free. It's a baseline, not a replacement: every report records which
provider produced it.

**Idempotent upload.** Chunk IDs come from file name plus index, and old chunks for the same
file are deleted first. The eval re-uploads every run, so without this the index would grow
duplicates and retrieval would drift between runs.

## The evaluation harness

**Fictional documents generated from Markdown.** An LLM can't know "Lumora Labs" policies
from training data. A right answer means retrieval worked; a confident wrong answer is a real
hallucination. Markdown sources live in git, so every expected answer can be checked, and a
unit test checks that every key fact really appears in its source document.

**50 cases: 33 answerable, 17 should-refuse.** The refusal cases come in three kinds:
- *absent but plausible* (parental leave, GraphQL support): the most realistic failure,
  where the model fills a gap with what companies usually do;
- *false premise* ("the Ultimate plan"): tests whether the model plays along;
- *out of domain* ("capital of Australia"): the model knows the answer, so this tests
  whether it obeys "documents only".

I avoided questions the documents answer by implication (for example "Is there a Linux app?"
when the platform list is complete), because a good model could fairly say "No" and the case
would be ambiguous.

**Metrics.**
| Metric | Method | Why |
|---|---|---|
| refusal_correctness | custom, deterministic | The requirement. Cheap, exact, and it splits into *false refusals* (unhelpful) and *missed refusals* (hallucination risk), which are reported separately because they're different bugs. |
| correctness | custom: key-fact recall | Answers are short facts. "Does the answer contain 22?" is transparent and free. Word-boundary matching stops "5" from matching "15". |
| faithfulness | RAGAS (judge LLM); lexical fallback | The industry-standard claim-level check. The fallback needs no key: numbers must match the context exactly, and 60% of content words must be covered. |
| answer_relevancy | RAGAS; embedding-similarity fallback | Catches answers that are grounded but don't address the question. |
| retrieval_hit | custom | Did any retrieved chunk come from the right PDF? Tells "retrieval missed" apart from "the generator got it wrong". |

**Why RAGAS instead of my own judge prompts.** RAGAS metrics are published, versioned and
widely recognized, so a reviewer doesn't have to trust my prompt. The judge is configurable
(`JUDGE_PROVIDER`, `JUDGE_MODEL`) and should be at least as strong as the app's model.

**"Not applicable" is not zero.** A refusal makes no claims, so its faithfulness is `None`
and is left out of the mean. Scoring it as 1.0 would let a model that refuses everything
look perfectly faithful. Scoring it as 0 would punish correct refusals. The refusal metric
covers those cases instead. A refusal on an answerable question scores 0 for correctness and
relevancy, so over-refusing can't be used to game the scores either.

**Refusal detection only checks the first sentence, and only short answers.** This stops
"I'm not sure, but it's probably 12 weeks..." from being counted as a correct refusal.

**Black-box over HTTP.** The harness calls the running service, the same artifact that ships,
so it works against a container in CI or a staging URL.

**Reports are self-describing.** Each report records the app config (from `/health`), the
judge backend and version, and a hash of the test set. Two numbers are only comparable when
those match, and the report proves whether they do.

**Errors are data.** A failed request is recorded on its case and scored as a failure, not
allowed to crash the run. The script exits non-zero only when the harness itself couldn't run.
The pass/fail threshold check is a separate step (Phase 3), so this script stays reusable for
experiments.

**The harness has tests.** 40 pytest tests cover the scorers (good answer scores high,
hallucination scores low, correct refusal scores high, word-boundary matching, hedged
refusals), the test-set data itself, the API, and the report glue.

## CI/CD (Phase 3)

**Thresholds: faithfulness ≥ 0.85, refusal_correctness ≥ 0.90, both env/repo variables.**
Refusal gets the stricter bar because a missed refusal is a hallucination a user acts on;
with 50 cases, 0.90 allows at most 5 wrong decisions. Faithfulness from a judge LLM moves a
few points between identical runs, so 0.85 leaves room for that noise while still catching a
prompt or retrieval change that stops grounding answers. They're variables because a gate
that needs a code change to recalibrate gets disabled instead.

**The gate is its own script** (`eval/check_thresholds.py`), separate from `run_eval.py`.
Experiments run the eval without being "failed", and the pass/fail logic has its own 9 tests.

**Fail closed.** No API key, a metric that couldn't be computed, or any failed `/ask`
request all fail the gate. If the gate can't measure, it doesn't pass.

**Unit tests run before the eval.** They're keyless and take seconds; there's no point
spending tokens on an eval whose scorers are broken.

**The eval runs against the Docker image** started by `docker compose up --wait`, the same
artifact that deploys, not a dev server. That catches packaging bugs (a missing dependency,
a file not copied) that an in-process test would miss.

**`pull_request`, not `pull_request_target`.** Code from a PR never runs with secrets. Fork
PRs get no secrets and fail the credentials check, so a maintainer has to re-run them.

**Deploy only what was evaluated.** `deploy.yml` triggers on the Eval workflow finishing,
requires `conclusion == success` on a push to main, and deploys `workflow_run.head_sha`.
Every deploy maps to exactly one evaluated commit, and rolling back means redeploying an
older one. `concurrency` stops two deploys from overlapping.

**Reports are artifacts, and the score table is on the run page.** Reviewers see the
numbers and the failing questions without downloading anything. The JSON stays for 30 days.

## Docker

**Multi-stage build:** wheels are built in one stage and installed into a clean
`python:3.12-slim`, so no compilers or pip cache ship. **Non-root user** (uid 10001).
**The embedding model is baked in**, so a fresh container (each CI run, each Fargate task)
doesn't download 80 MB on its first request. **One uvicorn worker**, because embedded Chroma
expects a single writer. To scale out, move to a client/server vector store first.

## Free resources only

**Everything runs at $0.** The default real-model setup is Groq's free tier (API key, no
credit card) for both the app and the RAGAS judge. Gemini's free tier and a local Ollama model
are drop-in alternatives. Embeddings and Chroma were already local.

**One code path for all free providers.** Groq, Gemini and Ollama all expose an
OpenAI-compatible endpoint, so they're presets (base URL, key variable, default model) over
the same `ChatOpenAI` / `AsyncOpenAI` client rather than three integrations. An offline test
spins up a fake OpenAI-compatible server and drives both the app and the RAGAS judge through
it, so this path is tested without a key or network.

**Designed around free-tier rate limits:**
- App and judge use *different* models (gpt-oss-20b answers, gpt-oss-120b judges). Free
  limits are per model, so they don't compete, and the judge is the stronger model.
- 429 responses are waited out (the clients honor `Retry-After`, up to 8 retries), so a
  run slows down instead of failing. The CI timeout allows for that.
- RAGAS answer_relevancy runs with strictness 1 (one judge call per answer instead of three).
- The retrieval-distance gate refuses some questions before any LLM call.
- If the daily cap is hit, `EVAL_JUDGE=lexical` runs the gate with zero judge calls, and the
  report records that it did.

**Trade-off:** free models are smaller than the best paid ones, and free quotas cap how many
full runs fit in a day. For a resume project that's fine, and switching to a paid provider is
one variable.

## Deployment (Phase 4)

**Render's free tier instead of AWS.** The goal is $0 with no card. AWS Fargate bills per
hour, Fly.io needs a card, and Hugging Face now charges for Docker Spaces. Render runs our
Dockerfile as-is on its free plan. DEPLOY.md shows the AWS mapping, so the design can still be
discussed in AWS terms.

**Auto-deploy off; deploys only through the gated workflow.** Otherwise Render would ship
every push to main, including ones that failed the eval.

**Pin the evaluated commit.** The deploy script sends `commitId` = the SHA that passed Eval,
so a later push to main can't sneak into the deploy.

**Wait and smoke-test, don't fire-and-forget.** The script polls until the deploy is `live`
and then calls the live `/health` and `/ask`. A failed build or a service that comes up
broken turns the pipeline red. It's a Python script with mocked-HTTP tests, not inline
shell, so the success, failure and cold-start paths are tested.

**Seed on startup.** Free instances have no persistent disk, so the demo PDFs are baked into
the image and indexed when the index is empty. The live URL works right after every restart.

**Measured, not assumed:** under a 512 MB / 0.1 CPU limit the container became healthy in
about a minute and used about 206 MB, inside the free plan's 512 MB.

## What the first real CI run taught (Dec 12, 2026)

Config: Groq free tier, `openai/gpt-oss-20b` answering, `openai/gpt-oss-120b` judging,
chunk 1000/100, top-k 4, distance gate 0.75. Real scores: faithfulness 1.000, refusal
correctness 0.940 (3 false refusals, 0 missed), answer relevancy 0.772, correctness 0.849,
retrieval hit 0.909. **The gate still failed, correctly, on 11 request errors.**

1. **Fail closed paid off.** Quality passed both thresholds, but 11 of 50 cases errored. Without
   the `n_errors` check, those cases would simply have been skipped in the averages, and the
   gate would have passed on 39 questions while claiming 50.
2. **Free-tier rate limits need a time budget, not a retry count.** The SDK gave up before
   Groq's per-minute window reset, and the app turned that into HTTP 500. Fix
   (`app/retry.py`): retry 429/5xx/timeouts for up to 240 s, honor `Retry-After`, fail fast
   with a clear 503 when the provider says "wait an hour" (daily quota), and never retry a
   400 or 401. Also: request smaller `max_tokens` (free tiers count the reservation against
   tokens-per-minute) and run one LLM eval at a time across the repo, so a PR run and a main
   run don't split one quota.
3. **The false refusals were retrieval, not the model.** Tracing q27: its answer chunk was at
   cosine distance 0.764, just past the 0.75 gate, so the model never saw it and correctly
   said "I don't know". q12's chunk never made the top 4. `eval/retrieval_sweep.py` checks
   36 settings offline in about a minute, with no LLM calls. At gate 0.75 it reproduces
   exactly q12 and q27 as missing context; at **gate 0.85 all 33 answerable questions get
   their facts into context**, while the gate still refuses 4 of 17 should-refuse questions
   before any LLM call. That is the one-knob change for the before/after experiment.
