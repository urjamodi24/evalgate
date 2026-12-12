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
