# Render and Vercel Deployment Guide

> **NON-PRODUCTION PORTFOLIO DEMO**
>
> This guide describes the hosted configuration checked into `render.yaml`, the
> Vercel frontend setup, and the externally managed database. It makes no
> uptime, latency, availability, cost, or SLA commitment.
>
> **The hosted configuration has not been evaluated.** It differs from the
> configuration measured in the
> [November 2026 P0 evaluation](evaluation-p0-report.md) (see
> [Hosted runtime versus the evaluated benchmark](#hosted-runtime-versus-the-evaluated-benchmark)).
> No benchmark number in this repository, in the README, or in the homepage
> Evaluation Proof section is a measurement of the hosted deployment.

## Hosted topology

```text
Browser
  -> Vercel Next.js (product UI)
  -> Render FastAPI public contract (civiclens-api)
  -> CivicLens orchestration (direct mode)
  -> approved analytics or hybrid RAG
  -> externally managed Neon PostgreSQL + pgvector database
```

| Component | Host | Plan | Deploy trigger | Defined in |
|---|---|---|---|---|
| Next.js product UI | Vercel | Not recorded in the repository | Vercel Git integration (see [Vercel frontend](#vercel-frontend)) | Vercel project settings; no `vercel.json` |
| `civiclens-api` (FastAPI) | Render, Oregon, Docker | Paid `0.5c-512mb` | `autoDeployTrigger: "checksPass"` | `render.yaml` |
| `civiclens-ui` (Streamlit) | Render, Oregon, Docker | Free | `autoDeployTrigger: "off"` | `render.yaml` |
| PostgreSQL + pgvector | Neon, externally managed | Not managed by the Blueprint | Not applicable | `DATABASE_URL` in the Render Dashboard |

Streamlit remains the separate engineering and debugging UI. Next.js contains
no API proxy, provider client, database client, retrieval logic, or citation
reconstruction.

## Render Blueprint

`render.yaml` defines exactly two top-level Docker web services and no
`databases` block. Neither service sets a `branch`; Render uses the branch
linked to each service. The services were originally created from the
`issue-15-cloud-deployment` Blueprint branch and are now aligned with `main`.
The services do not take ownership of the manually created Render Project or
its `Demo` environment; they can be moved into it manually.

### `civiclens-api`

| Setting | Value |
|---|---|
| `plan` | `0.5c-512mb` (paid). Changed from `free` on 2026-11-13 in commit `e46496a` (#58). |
| `region` | `oregon` |
| `dockerfilePath` / `dockerContext` | `./Dockerfile.api` / `.` |
| `healthCheckPath` | `/health` |
| `autoDeployTrigger` | `"checksPass"`. Changed from `"off"` on 2026-11-13 in commit `e8333d3` (#57). Render deploys new commits on the linked branch after their GitHub checks pass. |
| `dockerCommand` | `/bin/sh scripts/render_start.sh` |

The paid instance type is not a Render Free instance, so it is not subject to
Free-tier idle spin-down. That is not an availability or response-time
guarantee.

API environment variables declared in the Blueprint:

| Variable | Blueprint value |
|---|---|
| `DATABASE_URL` | `sync: false` (Dashboard-managed secret) |
| `VECTOR_STORE_PROVIDER` | `pgvector` |
| `EMBEDDING_PROVIDER` | `deterministic` |
| `EMBEDDING_MODEL` | `local-deterministic-1536` |
| `EMBEDDING_DIMENSION` | `1536` |
| `RETRIEVAL_MODE` | `hybrid` |
| `RERANKING_ENABLED` | `false` |
| `ANSWER_PROVIDER` | `openai` |
| `OPENAI_API_KEY` | `sync: false` (Dashboard-managed secret) |
| `USE_OPENAI_EMBEDDINGS` | `false` |
| `OBSERVABILITY_ENABLED` | `false` |
| `CIVICLENS_CORS_ALLOWED_ORIGINS` | `sync: false` (Dashboard-managed) |
| `PORT` | `8000` |

`sync: false` values are entered in the Render Dashboard and preserved by
Blueprint syncs. Never copy the database URL, API key, or their credentials
into Git, documentation, screenshots, or logs.

### `civiclens-ui`

| Setting | Value |
|---|---|
| `plan` | `free` |
| `region` | `oregon` |
| `dockerfilePath` / `dockerContext` | `./Dockerfile.ui` / `.` |
| `healthCheckPath` | `/_stcore/health` |
| `autoDeployTrigger` | `"off"` |
| `CIVICLENS_API_BASE_URL` | `fromService` `civiclens-api` `RENDER_EXTERNAL_URL` |
| `CIVICLENS_API_TIMEOUT_SECONDS` | `60` |
| `PORT` | `8501` |

The UI receives the API's generated HTTPS URL through `RENDER_EXTERNAL_URL`;
no `onrender.com` hostname is hardcoded. Because the Streamlit service remains
on the Free plan, it can spin down when idle, and its first request after idle
can take longer than later requests.

## Hosted runtime profile

The Blueprint values above produce this hosted runtime:

- **Embeddings:** the deterministic provider
  (`src/embeddings/providers/deterministic.py`) with model
  `local-deterministic-1536` and 1536 dimensions. It hashes tokens into a fixed
  vector in-process; it is not a learned semantic embedding model, needs no
  model download, and makes no embedding API calls. `USE_OPENAI_EMBEDDINGS` is
  `false`.
- **Dense store:** pgvector in the Neon PostgreSQL database.
- **Retrieval:** hybrid retrieval (pgvector dense candidates plus PostgreSQL
  full-text candidates fused with Reciprocal Rank Fusion). Reranking is
  disabled.
- **Answer generation:** `ANSWER_PROVIDER=openai`. The Blueprint does not set
  `ANSWER_MODEL`, so the application default `gpt-4o-mini`
  (`src/common/config.py`) applies unless an operator sets `ANSWER_MODEL` in
  the Render Dashboard. Generation receives only retrieved evidence, and
  CivicLens validates citations before returning the public response.
  `ANSWER_PROVIDER` is the single source of truth; the removed
  `USE_OPENAI_ANSWERS` flag is not a runtime input.
- **Orchestration:** the Blueprint does not set `ORCHESTRATION_MODE`, so the
  default `direct` mode applies.
- **Observability:** disabled.
- **CORS:** `CIVICLENS_CORS_ALLOWED_ORIGINS` holds the exact Vercel production
  origin server-side. If it were unset, the application would allow only
  `http://localhost:3000`.

### Hosted runtime versus the evaluated benchmark

| Setting | November 2026 benchmark (Hybrid + OpenAI) | Hosted demo |
|---|---|---|
| Embeddings | Sentence Transformers `all-MiniLM-L6-v2`, 384 dimensions | Deterministic `local-deterministic-1536`, 1536 dimensions |
| Database | Local Docker Compose PostgreSQL + pgvector | Neon PostgreSQL + pgvector |
| Retrieval | Hybrid, `k=5`, no reranking | Hybrid, no reranking, `top_k` per request |
| Answer provider | OpenAI `gpt-4o-mini`, structured answers | OpenAI, default model `gpt-4o-mini` |
| Evaluated | Yes: 24-question curated local fixture | **No** |

The hosted configuration has not been evaluated. Because its embeddings
differ from the benchmark's, hosted retrieval rankings and answers can differ
from benchmark results. The P0 report's offline deterministic regression also
used deterministic embeddings, but with in-memory cosine retrieval and
deterministic answers, so it is not a hosted measurement either. Treat every
published metric as local benchmark evidence only, not as hosted retrieval
quality, answer quality, latency, or reliability.

## Database

The hosted database is an externally managed Neon PostgreSQL instance with
pgvector enabled. At the Neon cutover (commit `2ac0a02`, "infra: align Render
blueprint with Neon database") it was recorded as a Neon Free instance in AWS
US West 2 (Oregon); the Neon plan and region are not stored in this
repository.

- The Blueprint contains no `databases` block and does not create, replace,
  resize, or otherwise manage the database.
- `civiclens-api` declares `DATABASE_URL` with `sync: false`; the Neon Direct
  connection string is managed only in the Render Dashboard. Blueprint updates
  preserve the existing value.
- The previous Render PostgreSQL database remains outside the Blueprint as a
  rollback target. Do not delete it during the rollback retention period.
- Schema changes come from the ordered migrations in `sql/migrations/`:
  `0001_issues_8_9_baseline.sql`, `0002_observability_and_feedback.sql`, and
  `0003_bounded_orchestration_metadata.sql`.

## Bootstrap and startup

The API service uses one initialization mechanism and gates startup on its
success:

```text
dockerCommand: /bin/sh scripts/render_start.sh
```

`scripts/render_start.sh` runs `python -m scripts.bootstrap` and only then
replaces itself with Uvicorn on `${PORT:-8000}`. Keeping the sequencing in a
checked-in script avoids command-quoting ambiguity in Render's Docker command
override. A bootstrap failure keeps the API from claiming liveness or
readiness. No `preDeployCommand` or `initialDeployHook` is configured; the
first live Blueprint deploy did not run an `initialDeployHook`, which is why
bootstrap moved into the start command.

Bootstrap runs:

```text
ordered migrations -> manifest ingestion -> section-aware chunking
                   -> PostgreSQL metadata + dense-vector synchronization
```

It uses stable IDs and upserts, does not reset the database, and never performs
an automatic destructive reindex. An incompatible stored embedding profile
fails clearly and requires explicit operator review.

Bootstrap runs again on every API deploy and restart. Because the API deploys
automatically after checks pass, every qualifying commit to the linked branch
re-runs bootstrap. Files listed in `docs/knowledge/source-manifest.json`
(including `README.md`) are part of the RAG corpus, so changes to them are
re-ingested into the hosted database on the next API deploy.

## Health and readiness

- During bootstrap, the FastAPI process is not yet available. After bootstrap
  succeeds, `scripts/render_start.sh` starts Uvicorn.
- `GET /health` checks only that the FastAPI process is alive. It is the Render
  health check.
- `GET /ready` checks the PostgreSQL schema, current manifest documents and
  chunks, embedding profile, and vector availability.

`/ready` must return `200` before a deployment is accepted as working.

## Vercel frontend

The Next.js app in `frontend/` is deployed through Vercel's Git integration.
The repository has no `vercel.json`; build, root-directory, and ignored-build
settings live in the Vercel project. GitHub deployment records show Vercel
Production deployments for `main` commits, including commits that do not touch
`frontend/` (for example `e46496a`, which changed only `render.yaml` and a
test), and Preview deployments for pull-request branches.

Configuration (see [frontend/README.md](../frontend/README.md)):

1. Set `NEXT_PUBLIC_CIVICLENS_API_BASE_URL` to the Render FastAPI origin.
2. Set `NEXT_PUBLIC_CIVICLENS_SITE_URL` to the exact stable Vercel production
   HTTPS origin.
3. Add that exact origin to the Render API's `CIVICLENS_CORS_ALLOWED_ORIGINS`.
   No wildcard origin is used.
4. Redeploy or restart FastAPI, then verify CORS preflight, RAG, analytics, and
   safe abstention from the hosted browser.

Both `NEXT_PUBLIC_*` values are public configuration, not credentials. The
browser calls the FastAPI answer contract directly; do not add a Vercel route
handler, Server Action, or server-side proxy for the answer path.

The homepage Evaluation Proof section renders the version-controlled
`frontend/data/eval-summary.json` snapshot at build/render time. Those values
are local benchmark results, not hosted measurements.

## Dated deployment evidence (historical)

The checks below were recorded in August 2026, when both Render services ran
on the Free plan and the API's automatic deploys were off. This repository
records no separate hosted smoke test after the 2026-11-13 plan and
deploy-trigger changes.

### 2026-08-23 UTC Render smoke test

Completed against the `civiclens-rag-demo` Blueprint on 2026-08-23 UTC
(2026-08-22 EDT):

- Validated application commit: `5596d90b68428b7a55133036830786c98b7be614`.
- API: <https://civiclens-api-o8ap.onrender.com>.
- Streamlit: <https://civiclens-ui.onrender.com>.
- API `GET /health`: HTTP `200`, `{"status":"ok"}`.
- API `GET /ready`: HTTP `200`, status `ready`.
- Bootstrap: migrations `0001` and `0002` tracked as already applied; 7
  documents, 87 current chunks, and 87 compatible deterministic embeddings were
  stored in the PostgreSQL database in use at that time.
- Cited-answer smoke: `What does complaint_type mean?` returned `route=rag`,
  `status=answered`, and two validated sources with stable chunk IDs and source
  paths.
- Safe-no-answer smoke: `Explain the orbital pineapple parking treaty.`
  returned `route=rag`, `status=abstained`, the normal safe answer text, and
  zero sources.
- Browser-driven Streamlit smoke: the hosted UI submitted the supported
  question through FastAPI and rendered the answered route/status plus the
  validated source metadata.

Public responses were limited to the provider-neutral answer contract. No
retrieved chunk text, provider diagnostics, database URL, credentials, or raw
provider payload appeared. OpenAI was disabled for this smoke test.

### 2026-08-26 UTC Issue 19 browser-to-backend proof

- Frontend: <https://civiclens-rag-nyc311.vercel.app>
- API: <https://civiclens-api-o8ap.onrender.com>
- API `GET /health`: HTTP `200`, status `ok`.
- API `GET /ready`: HTTP `200`, status `ready`.
- Database: externally managed Neon PostgreSQL + pgvector with 7 documents,
  77 chunks, and 77 deterministic 1536-dimensional embeddings.
- CORS: the explicit Render allowlist granted the stable Vercel origin
  `https://civiclens-rag-nyc311.vercel.app`; no wildcard origin was used.
- Grounded RAG: a supported documentation question reached the configured
  OpenAI answer provider through hybrid retrieval and rendered the grounded
  answer with CivicLens-validated citations and provenance.
- Approved analytics: the hosted browser rendered an answered analytics result
  from the deterministic allowlisted tools over checked-in sample CSV outputs.
  No internal tool rows or unrestricted SQL interface were exposed.
- Safe abstention: an unsupported question returned the abstained status, safe
  answer text, and zero sources rather than a system error or fabricated
  citation.

Secret-free screenshots are in `docs/screenshots/`. These are functional smoke
checks, not evaluation results.

## Manual Blueprint deployment

1. Review the current `render.yaml` on `main` before syncing the Blueprint.
2. In the Render Dashboard, open **Blueprints** and choose **New Blueprint
   Instance** (or sync the existing Blueprint).
3. Select the `civiclens-rag-nyc311` repository and the branch containing the
   reviewed `render.yaml`.
4. Confirm Render detects the root `render.yaml`.
5. Confirm the plan contains exactly two web services: `civiclens-api` on the
   paid `0.5c-512mb` instance type and `civiclens-ui` on the Free plan.
6. Confirm `DATABASE_URL`, `OPENAI_API_KEY`, and
   `CIVICLENS_CORS_ALLOWED_ORIGINS` are `sync: false`, existing Dashboard values
   are preserved, and no database resource appears in the plan.
7. Confirm both services are in Oregon, `civiclens-api` uses
   `autoDeployTrigger: "checksPass"`, and `civiclens-ui` has automatic deploys
   off.
8. Sync/deploy the Blueprint and inspect build, bootstrap, and runtime logs.
9. Wait for `python -m scripts.bootstrap` to report successful migrations,
   ingestion, chunking, and embedding storage.
10. Verify the API's `/health`, then `/ready`.
11. Open the Streamlit URL and verify that it can call the API.
12. After readiness succeeds, run one cited-answer test and one safe no-answer
    test and verify returned provenance.
13. Save dated, secret-free screenshots or logs if the demo will remain
    available.

## Reproduction validation checklist

A hosted smoke check requires all of the following:

- API `/health` returns `200`.
- API `/ready` returns `200` after bootstrap.
- The Vercel origin receives approved CORS access from Render FastAPI.
- The Vercel frontend calls the public FastAPI answer contract directly.
- Streamlit can submit a question through the generated API HTTPS URL.
- A documentation question returns a grounded answer with validated source
  identifiers and provenance.
- An approved analytics question returns through its deterministic allowlisted
  tool path.
- An unsupported question returns the safe no-answer behavior.
- No raw database URL, password, provider payload, or stack trace appears in
  public responses or captured evidence.

Passing this checklist shows the deployment works end to end. It does not
evaluate hosted retrieval or answer quality.

## Plan and cost assumptions

- `civiclens-api` uses a paid Render instance type and is billed under the
  Render workspace's plan. Check current Render pricing in the Dashboard; this
  repository records no cost figures.
- With `autoDeployTrigger: "checksPass"`, each commit to the linked branch that
  passes checks builds and deploys the API, including documentation-only
  commits, unless build filters are configured in the Render Dashboard.
- `civiclens-ui` uses the Free plan and is subject to Free-tier idle spin-down
  and workspace allowances.
- OpenAI answer generation uses the Dashboard-managed `OPENAI_API_KEY` and is
  billed to that OpenAI account.
- The Neon database is subject to its own plan limits and retention policy;
  verify current Neon policy before relying on it.
- The design has no high availability, autoscaling, disaster recovery,
  production secrets manager, authentication, rate limiting, or SLA.

## Shutdown and teardown

Suspend or delete `civiclens-ui` and `civiclens-api` in Render when the demo is
no longer needed, and review workspace usage and billing in the Dashboard.
Setting the API's automatic deploys to off stops merges from triggering new
deploys. The Vercel project can be paused or removed separately.

The Neon database is externally managed. Do not delete it as part of
web-service teardown unless the owner separately decides its data is no longer
needed. Keep `DATABASE_URL` operator-managed and secret. Retain the previous
Render PostgreSQL database until its rollback role is no longer required.

## Limitations

- The hosted configuration has not been evaluated and differs from the
  benchmark configuration; no published metric describes hosted behavior.
- The Free Streamlit service can spin down when idle and cannot receive
  private-network traffic, so it uses the API's external HTTPS URL.
- Bootstrap runs before each API process start, so API deploys and restarts
  take longer than a plain Uvicorn start.
- The live URLs may later be suspended or removed under the teardown procedure.
- This is a curated, bounded, non-production portfolio demo, not a production
  NYC 311 service, and makes no reliability or availability claim.
