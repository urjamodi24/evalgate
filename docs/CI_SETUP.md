# CI/CD setup (Phase 3)

Two workflows:

| Workflow | Runs on | What it does |
|---|---|---|
| `.github/workflows/eval.yml` ("Eval") | every PR to `main`, every push to `main`, manual | **Unit tests** job: `pytest`. Then the **LLM eval gate** job: start the app with `docker compose`, run the 50 questions, run `eval/check_thresholds.py`, upload the report as an artifact, and post a score table on the run page. |
| `.github/workflows/deploy.yml` ("Deploy") | when "Eval" finishes on a push to `main` | Only if that Eval run passed: deploy that exact commit to Render's free tier, wait until it's live, and smoke-test the URL. It stays off until `DEPLOY_ENABLED=true` (see DEPLOY.md). |

## One-time GitHub setup (you do this in the browser)

### 1. Get a free Groq key and add it as a secret
Everything in this project runs on free resources. CI uses **Groq's free tier** by default:
it needs an API key, but no credit card.

1. Sign up at https://console.groq.com and create a key at https://console.groq.com/keys.
2. Repo → **Settings → Secrets and variables → Actions → Secrets → New repository secret**

| Name | Value |
|---|---|
| `GROQ_API_KEY` | your free Groq key |

Prefer Google? Create a free key at https://aistudio.google.com/apikey, add it as
`GEMINI_API_KEY`, and set the variable `LLM_PROVIDER=gemini` (step 2).

### 2. (Optional) Variables, to change behavior without editing code
Same page → **Variables** tab. Everything has a default; set only what you want to change.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | free: `groq`, `gemini`, `extractive` (offline baseline). Paid, optional: `anthropic`, `openai`, `bedrock` |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | model that answers questions |
| `JUDGE_PROVIDER` | same as `LLM_PROVIDER` | who runs the RAGAS judge |
| `JUDGE_MODEL` | `openai/gpt-oss-120b` on Groq | judge model: a bigger model than the app's, and a different one so they don't share a rate limit |
| `EVAL_JUDGE` | `auto` | set to `lexical` to skip the LLM judge entirely (zero judge calls, deterministic fallback metrics) |
| `RAGAS_RELEVANCY_STRICTNESS` | `1` | judge calls per answer for relevancy; 1 keeps a run inside free limits |
| `EVAL_MIN_FAITHFULNESS` | `0.85` | gate threshold |
| `EVAL_MIN_REFUSAL_CORRECTNESS` | `0.90` | gate threshold |
| `EVAL_MIN_ANSWER_RELEVANCY`, `EVAL_MIN_CORRECTNESS` | not gated | optional extra gates |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `RETRIEVAL_MAX_DISTANCE` | `1000`, `100`, `4`, `0.75` | retrieval knobs |

### 3. Block merges when the eval fails
Repo → **Settings → Branches → Add branch ruleset** (or "Add rule") for `main`:
- Require a pull request before merging
- Require status checks to pass → add **`Unit tests`** and **`LLM eval gate`**
- Require branches to be up to date before merging

The checks only appear in that list after they have run once, so open one PR first.

## Show that the gate works (good for your resume and demo)

1. Create a branch, and in `app/prompts.py` delete rule 2 (the "reply with exactly this
   sentence" refusal rule). Open a PR.
2. The model starts answering questions it should refuse, refusal_correctness drops below
   0.90, the **LLM eval gate** check goes red, and the merge button is blocked.
3. Screenshot the red check and the score table on the run's summary page.
4. Close that PR. Open one that doesn't break anything and watch it go green.

You can see the gate fail right now, with no key, by running the offline baseline locally.
It scores refusal_correctness 0.82, so the gate exits 1:

```
docker compose up -d --build --wait
python -m eval.run_eval --label offline
python -m eval.check_thresholds        # prints the table, exits 1
docker compose down -v
```

## Cost per PR: $0

| Resource | Free? |
|---|---|
| GitHub Actions | Free for public repos; private repos get a monthly allowance of free minutes |
| Groq API | Free tier, no credit card |
| Embeddings | Local model in the container, no API |
| Chroma | Local, inside the container |

**Free-tier limits and how this repo stays inside them.** Groq limits each model separately
(requests and tokens per minute and per day; the current numbers are on
https://console.groq.com/settings/limits for your account). One eval run makes about:
- **~45 answer calls** on the app model (some questions are refused by the retrieval gate
  before any LLM call),
- **~100 judge calls** on the judge model: 2 per answered question for faithfulness, plus 1 for
  relevancy (`RAGAS_RELEVANCY_STRICTNESS=1`).

App and judge use different models, so they draw on separate quotas. When the per-minute
token budget runs out, Groq answers 429 with a `Retry-After` header and the clients wait and
retry, so a run **gets slower (about 15 to 25 minutes) instead of failing**. The daily
request cap is what limits you: you can do a handful of full runs per day. If you hit it:
- set `JUDGE_PROVIDER=gemini` (plus a free `GEMINI_API_KEY`) to move the judge to a
  second free provider, or
- set `EVAL_JUDGE=lexical` for that run (no judge calls at all; the report says so).

Free-tier terms change. Check Groq's and Google's pages before relying on exact numbers.
The `concurrency` setting cancels outdated runs when you push again to the same PR, and
only one LLM eval runs at a time across the repo (others wait), so a PR run and a `main` run
never split the same free quota.

**Privacy note:** free tiers may use your prompts to improve the provider's products.
Everything sent here is the fictional Lumora documents, so that's fine for this project.

## Security decisions

- **`pull_request`, never `pull_request_target`.** PR code never runs with access to secrets.
  PRs from forks get no secrets, so the credentials check fails closed and a maintainer has
  to re-run it from a branch in the repo.
- **Fail closed everywhere.** A missing key, a missing metric or any failed request fails
  the gate. A gate that passes when it can't measure would be worse than no gate.
- **Deploy credentials are scoped:** only the deploy job sees `RENDER_API_KEY`, and only after
  the eval passed on `main`. (If you ever use the optional Bedrock provider, AWS access goes
  through OIDC, `id-token: write` + `role-to-assume`, not stored access keys.)
- **Least privilege:** workflow-level `permissions: contents: read`. Only the jobs that need
  AWS get `id-token: write`.
