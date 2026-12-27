# Routage

<!-- product-intro-video -->
<a href="https://github.com/awdemos/Routage/releases/download/intro-video/awdemos-Routage-intro.mp4?v=3"><img src="https://github.com/awdemos/Routage/releases/download/intro-video/awdemos-Routage-preview.gif?v=3" alt="Routage intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/Routage/releases/download/intro-video/awdemos-Routage-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/Routage/releases/download/intro-video/awdemos-Routage-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


Routage is a small async Rust web service that takes a prompt plus a list of candidate models, picks one of them, forwards the inference through a TensorZero gateway, and records the outcome so later choices adapt. It ships with a Docker Compose setup, a SQLite or Postgres store, Prometheus metrics, and a TypeScript plugin for OpenCode.

## What it does

- Accepts a request with a `tenant_id`, a `prompt`, and a `candidate_models` list, then selects one model from that list.
- Forwards the actual inference call to a TensorZero gateway.
- Stores requests and feedback, and uses a contextual multi-armed bandit to adjust which model it picks over time. A bandit here just means "pick a model per request, then update that choice from the feedback you get back". The implementation uses UCB (upper confidence bound) and epsilon-greedy selection.
- Exposes per-model performance stats and Prometheus metrics.

## Stack

- **Rust**: `axum` + `tokio` + `tower-http`
- **Persistence**: `sqlx` with SQLite, migratable to Postgres
- **Learning**: in-memory contextual multi-armed bandit (UCB + epsilon-greedy)
- **Observability**: `tracing`, Prometheus metrics
- **Plugin**: TypeScript OpenCode plugin in `opencode-plugin/`

## Prerequisites

- Rust with edition 2021 support (see `Cargo.toml`) for running the service directly
- Docker with the Compose plugin for the containerized setup
- `jq` for the `curl` examples below
- Node.js and npm if you want to build the OpenCode plugin

## Quick start

### Local (Rust required)

From the repository root:

```bash
cargo run
```

The service listens on port 8080.

### Docker + TensorZero

The Docker Compose setup in `docker-compose.yml` starts Routage together with the [TensorZero](https://www.tensorzero.com/) gateway used for model inference. `config/tensorzero.toml` holds the TensorZero gateway configuration used by that setup.

```bash
# 1. Copy the example environment file and add your OpenAI API key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...

# 2. Build and start everything
docker compose up --build
```

Services:

- **TensorZero Gateway**: `http://localhost:3000`
- **Routage**: `http://localhost:8080`

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness |
| GET | `/metrics` | Prometheus metrics |
| GET | `/performance` | Per-model aggregated stats |
| POST | `/route` | Rank models and select one |
| POST | `/infer` | Run inference through TensorZero |
| POST | `/feedback` | Send outcome feedback for a session to update the bandit |
| GET | `/explain/:session_id` | Explain a past routing decision |

## Example

Route a request:

```bash
curl -s http://localhost:8080/route \
  -H 'content-type: application/json' \
  -d '{
    "tenant_id": "default",
    "prompt": "Explain quantum computing in one sentence.",
    "candidate_models": ["gpt-4o", "gpt-4o-mini"]
  }' | jq .
```

After a session has run, POST the outcome to `/feedback` so the bandit can update, and read `/explain/:session_id` to see why a given session was routed the way it was.

## OpenCode plugin

See `opencode-plugin/`. Build with `npm run build` (requires `@opencode-ai/plugin` stub or real package).

```ts
import ModelRouterPlugin from "@model-router/opencode-plugin";
```

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `sqlite:routage.db` | SQLite database path |
| `RUST_LOG` | `routage=debug` | Tracing filter |
| `TENSORZERO_URL` | `http://localhost:3000/openai/v1` | TensorZero gateway endpoint |
| `OPENAI_API_KEY` | *(required)* | OpenAI API key for TensorZero |

## License

See `LICENSE` in the repository root.
