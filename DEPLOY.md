# Deploying EvalGate (free)

The live demo runs on **Render's free web service**: no credit card, deployed only after the
eval gate passes. Everything in this runbook costs $0.

```
PR ──► Eval workflow (pytest → docker compose → 50-question eval → threshold gate)
          │ merge blocked if the gate fails
          ▼
push to main ──► Eval workflow again on the merged commit
          │ only if it passed
          ▼
Deploy workflow ──► Render API: deploy *that exact commit* ──► wait until live ──► smoke test /health + /ask
```

## Why Render

I compared the free, no-card options in December 2026:

| Host | Runs our Docker image? | Free terms | Verdict |
|---|---|---|---|
| **Render** (free web service) | Yes | 512 MB RAM, 0.1 CPU, sleeps after 15 min idle (about 1 min to wake), 750 instance-hours a month, no card | **Chosen.** Our container uses about 280 MB, measured. |
| Hugging Face Spaces | Docker Spaces now prompt for PRO or billing on new free accounts (reported since July 2026) | free CPU is 2 vCPU / 16 GB, but Docker isn't free anymore | Not free for Docker |
| Fly.io | Yes | no free tier for new users, card required | Not free |
| AWS ECS Fargate | Yes | pay per vCPU-hour and GB-hour; the AWS free tier needs a card | Not free (see the AWS section below) |

**Free-tier trade-offs, and how the app handles them:**
- **No persistent disk.** Every restart or spin-down starts with an empty Chroma index. The
  image contains the three demo PDFs and indexes them on startup (`SEED_DOCS_DIR`), so the
  live URL answers questions right away. Files uploaded by visitors disappear on restart,
  which is fine for a demo.
- **Sleeps after 15 minutes.** The first request after idle waits about a minute. The deploy
  smoke test waits through that.
- **0.1 CPU.** Embedding a question takes longer than on a laptop. Fine for a demo, not for load.
- **512 MB RAM.** Measured: about 280 MB after indexing all three PDFs and answering 20 questions.

## One-time setup (about 10 minutes, all free)

### 1. Create the Render service from the Blueprint
1. Sign up at https://render.com with your GitHub account. No card is needed.
2. **New → Blueprint →** pick `urjamodi24/evalgate`. Render reads `render.yaml`.
3. When it asks for `GROQ_API_KEY`, paste your free Groq key.
4. Click **Apply**. The first build takes a few minutes. Your URL looks like
   `https://evalgate-xxxx.onrender.com`.
5. Open `https://<your-url>/docs` and try `POST /ask` with
   "How many days of paid time off do full-time employees get per year?"

`render.yaml` sets `autoDeploy: false`, so Render won't deploy on every push. Deploys come
from GitHub Actions only, after the eval passes.

### 2. Give GitHub Actions permission to deploy
1. In Render: **Account settings → API Keys → Create API key**. Copy it.
2. Find your service ID: open the service in Render; the URL contains `srv-...`.
3. In GitHub, `urjamodi24/evalgate` → **Settings → Secrets and variables → Actions**:

| Type | Name | Value |
|---|---|---|
| Secret | `RENDER_API_KEY` | the Render API key |
| Variable | `RENDER_SERVICE_ID` | `srv-...` |
| Variable | `RENDER_SERVICE_URL` | `https://evalgate-xxxx.onrender.com` |
| Variable | `DEPLOY_ENABLED` | `true` |

4. (Optional) **Settings → Environments → production → Required reviewers** if you want to
   click "approve" before each deploy.

### 3. Test the whole pipeline
Merge any small PR into `main`. You should see:
1. **Eval** runs on the merge commit and passes.
2. **Deploy** starts automatically, prints `build_in_progress → update_in_progress → live`,
   then the smoke-test answer, and writes "Deployed ✅" to the run summary.

If Eval fails on `main`, Deploy is skipped. That's the gate doing its job.

## Operating it

| Task | How |
|---|---|
| Logs | Render dashboard → service → **Logs**. Lines are `key=value` (for example `ask provider=groq ... refused=False latency_ms=812`), easy to search. |
| Health | `GET /health` returns the chunk count and the config in use. Render checks it too (`healthCheckPath`). |
| Roll back | Render dashboard → **Deploys** → pick an older deploy → **Rollback**. Each deploy is one evaluated commit. |
| Change model or knobs | Edit the env var in Render (or `render.yaml` and re-sync the Blueprint). Run the eval with the same values first. |
| Rotate the Groq key | Create a new key, update it in Render and in GitHub secrets, delete the old one. |
| Free hours | 750 a month per workspace. A sleeping service uses none. |

## Security notes
- **Secrets live in two places only:** GitHub Actions secrets and Render environment
  variables. Never in the repo. `.env` is git-ignored.
- **Render API key:** treat it like a password; it can manage the whole Render account.
  Scope it to a deploy-only key where Render allows it.
- **Container runs as a non-root user** (uid 10001); uploads are capped (`MAX_UPLOAD_MB=5`) and
  must be real PDFs.
- **The demo URL is public.** Anyone can call `/ask`, which spends your free Groq quota. For a
  real product you'd add an API key check or rate limiting in front. For a portfolio demo,
  the free quota simply runs out for the day.

## How this would look on AWS (not used, reference for interviews)

The original plan was AWS. It isn't free (Fargate bills per vCPU-hour and GB-hour), so it's
not deployed, but the design maps one to one, and this is what to say if an interviewer asks:

| Concern | Render (what runs) | AWS equivalent |
|---|---|---|
| Image registry | Render builds from the repo | **ECR**, image tagged with the commit SHA |
| Run the container | Render free web service | **ECS Fargate** service, 0.5 vCPU / 1 GB task, behind an **ALB** |
| Secrets | Render env vars | **Secrets Manager** referenced in the task definition |
| Documents | baked into the image | **S3** bucket; the task role gets `s3:GetObject` on that bucket only |
| Logs | Render logs | **CloudWatch Logs** via the `awslogs` driver, 14-day retention |
| Deploy credentials | Render API key | **GitHub OIDC** → IAM role allowed to push to one ECR repo and update one ECS service |
| Persistence | none (re-seed on start) | **EFS** volume for Chroma, or a managed vector store |

Least privilege on AWS means two roles: the **execution role** (pull from ECR, write
CloudWatch logs, read the one secret) and the **task role** (read the one S3 bucket, call
Bedrock if used). Neither gets `*` permissions.

**Why Fargate over EC2 there:** no servers to patch, and you pay per task, not per instance.
EC2 only wins at steady high utilization, or when you need GPUs or host-level control.

Rough cost if you did it: around $35 a month for one always-on 0.5 vCPU / 1 GB Fargate task
plus an ALB at us-east-1 list prices (check the AWS pricing pages; they change),
which is why this project uses Render's free tier instead.
