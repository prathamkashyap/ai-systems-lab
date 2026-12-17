# Deployment Guide

`ai-systems-lab` runs as a single-container FastAPI service serving both the
browser playground and the API from the same origin.

## Mock-Only Public Deployment (`render.yaml`)

`render.yaml` configures a Docker-based Render Blueprint using
`AI_SYSTEMS_LAB_MODE=public-demo`. In this mode:

- Only `MockProvider` is constructed and registered, even if external provider
  credentials are accidentally set in the environment.
- Per-process safeguards are enabled automatically:
  - Token-bucket rate limiting (`AI_SYSTEMS_LAB_RATE_BURST=60`,
    `AI_SYSTEMS_LAB_RATE_REFILL_PER_S=2`, `AI_SYSTEMS_LAB_RATE_MAX_CLIENTS=1024`)
    — see [ADR 0009](../system-design/adr/0009-public-request-rate-limits.md).
  - Bounded ASGI body bytes (`AI_SYSTEMS_LAB_MAX_BODY_BYTES=262144`) and
    same-origin CORS — see
    [ADR 0008](../system-design/adr/0008-public-http-ingress.md).
  - Concurrent upload-reader cap (`AI_SYSTEMS_LAB_MAX_BODY_READERS=8`) and
    monotonic upload timeout (`AI_SYSTEMS_LAB_BODY_TIMEOUT_S=5`) — see
    [ADR 0010](../system-design/adr/0010-public-upload-bounds.md).
  - Inference admission budgets (`MAX_ACTIVE=4`, `MAX_PENDING=16`,
    `MAX_REQUESTS=64`) and monotonic deadlines (`WORK_TIMEOUT_S=10`,
    `STREAM_TIMEOUT_S=15`) — see
    [ADR 0006](../system-design/adr/0006-public-demo-admission.md) and
    [ADR 0007](../system-design/adr/0007-public-demo-deadlines.md).
- `UVICORN_PROXY_HEADERS=false` prevents trusting spoofable forwarding headers
  for client rate-limit buckets.
- `UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN=6` pairs with `SHUTDOWN_GRACE_S=5` and
  `CANCEL_GRACE_S=1` under a 15-second supervisor `SIGKILL` budget.

### Steps

1. Merge the reviewed branch into `main` and confirm CI is green.
2. In Render, create a **Blueprint** from this repository and inspect the
   environment variables in `render.yaml`.
3. Keep `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `OPENAI_BASE_URL` empty.
4. After deployment reports healthy, verify `/`, `/health` (should show only
   `mock: true`), `/docs`, `/v1/rag/search?query=cache&mode=hybrid`, `/metrics`,
   and `/metrics/prometheus`.

### Operational Limits

- All caches, rate-limit buckets, retrieval indexes, and metrics are in-memory
  per process and reset on restart.
- Behind a shared reverse proxy or NAT, users may share a single connection-peer
  rate-limit bucket when `UVICORN_PROXY_HEADERS=false`.
- Running the Live Stress Bench sends 50 HTTP requests (50 of the default 60
  burst tokens); triggering it twice back-to-back will return HTTP `429`.

## Local Docker Compose Verification

```bash
AI_SYSTEMS_LAB_MODE=public-demo \
  UVICORN_PROXY_HEADERS=false \
  UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN=6 \
  docker compose -f infrastructure/docker-compose.yml up --build
```

## Opt-In Local Model Backend (Developer Mode)

To test real inference locally without paid API keys, run Ollama or vLLM and
point `OPENAI_BASE_URL` at its OpenAI-compatible endpoint in `developer` mode:

```bash
export AI_SYSTEMS_LAB_MODE=developer
export OPENAI_BASE_URL=http://localhost:11434/v1
uvicorn backend.main:app --reload
```

Never expose `developer` mode or real provider keys on an unauthenticated
public URL.

## Release Acceptance Checklist

- [ ] `ruff check .` and `pytest -v` pass on the target branch.
- [ ] `python -m examples.quickstart`, `python -m ai.eval`, and
      `python -m benchmarks.fault_bench` pass cleanly.
- [ ] Docker image builds and `/health` returns `{"providers":{"mock":true}}`
      under `AI_SYSTEMS_LAB_MODE=public-demo`.
- [ ] Playground UI shows the `Mock-Only Mode` badge and zero `/favicon.ico` 404s.
- [ ] Cross-origin preflight requests receive no `Access-Control-Allow-Origin` header.
- [ ] Oversized bodies (`>256 KiB`) return HTTP `413` before JSON parsing.
- [ ] No real API keys or secrets are stored in the repository or hosting env.
