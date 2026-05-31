# Dockerization Guide for `fully_custom_pipeline`

> **Document status:** `future guide`
> **State:** forward-looking Docker guidance for this project
> **Use this for:** planning containerization work
> **Do not use this as:** proof that the repo is already fully dockerized end to end

This guide is intentionally split into 2 parts:

- Part 1: Docker fundamentals you need for this project
- Part 2: Applying those fundamentals to this specific pipeline

This is written for a beginner path, but the examples are production-oriented.

---

## Part 1: General Docker Knowledge (Focused for MLOps)

### 1. Core concepts in plain language

- **Image**: a read-only template (your app + dependencies + startup command).
- **Container**: a running instance of an image.
- **Dockerfile**: recipe to build an image.
- **Registry**: where images live (`Docker Hub`, `GHCR`, private registry).
- **Volume**: persistent storage managed by Docker (survives container restart).
- **Bind mount**: map a host folder into a container (`./output:/app/output`).
- **Network**: virtual network where containers talk by service name.
- **Port mapping**: expose a container port on host (`8000:8000`).
- **Compose**: multi-container orchestration (one YAML for app + dependencies).

### 2. Build vs Run

- `docker build`:
  - Executes Dockerfile
  - Produces an image
- `docker run`:
  - Starts a container from an image
  - Adds runtime config (env vars, ports, mounts)

In Compose, this becomes:

- `docker compose build` for image build
- `docker compose up` for running containers

### 3. Dockerfile mental model

You usually want:

1. Base image (`python:3.11-slim`)
2. System dependencies (`apt-get install ...`)
3. Python dependencies (`pip install -r requirements.txt`)
4. App code copy (`COPY . .`)
5. Default command (`CMD [...]`)

Important order for speed:

- Copy `requirements.txt` first, install deps, then copy app code.
- This keeps dependency layer cached.

### 4. `.dockerignore` matters a lot

Without `.dockerignore`, Docker sends your full repo as build context.

For ML projects that is expensive because of:

- local venv
- outputs
- checkpoints/models not needed in image
- git history

Typical `.dockerignore`:

```gitignore
.git
myvenv
__pycache__
.pytest_cache
output
input/uploads
*.log
```

You can keep model folders out of image and mount them at runtime if they are large/changing.

### 5. Container networking explained (`localhost` confusion solved)

This is the #1 source of confusion.

#### Rule A

- `localhost` inside a container points to **that same container**, not your host machine.

#### Rule B

- Containers in the same Compose project can reach each other by **service name**.
- Example: `http://llama-cpp:8080` from `pipeline-api` container.

#### Rule C

- Host can reach container only through published ports.
- Example: `ports: ["8000:8000"]` means host hits `http://localhost:8000`.

#### Rule D

- Another machine can reach your container through VM IP + published port.
- Example from your laptop to VM: `http://<vm-ip>:8000`
- Requires firewall/security-group to allow that port.

### 6. Networking scenarios you will actually use

#### Scenario 1: API + llama.cpp both in Compose

- `pipeline-api` calls `llama-cpp` using `http://llama-cpp:8080/...`
- Never use `localhost` for this internal call.

#### Scenario 2: API in container, llama.cpp on VM host

- Container cannot use `localhost:8080` (that points to itself).
- Use host alias:
  - `host.docker.internal` (works on Docker Desktop)
  - On Linux engine, you may need:
    - `extra_hosts: ["host.docker.internal:host-gateway"]`

#### Scenario 3: API on VM, CLI/TUI on your laptop

- Set:
  - `PIPELINE_API_URL=http://<vm-ip>:8000`
- Then run local TUI/CLI on laptop.

### 7. Compose fundamentals

Compose is declarative. You define:

- services
- networks
- volumes
- env vars
- health checks
- startup dependencies

Then:

- `docker compose up -d` starts all
- `docker compose logs -f` streams logs
- `docker compose down` stops/removes containers

### 8. Environment variables (`.env`) in Compose

Two different concepts:

1. **Compose variable substitution**
   - In YAML: `${API_PORT}`
   - Value loaded from `.env` in project root (or shell env)

2. **Container runtime env**
   - Under `environment:`
   - These are injected inside container process.

Example:

```yaml
services:
  api:
    environment:
      PIPELINE_PRESET: ${PIPELINE_PRESET}
```

And `.env`:

```env
PIPELINE_PRESET=vehicle_document
```

### 9. Health checks and startup order

`depends_on` does not guarantee dependency is ready, only started.

Use health checks to make startup more reliable:

- healthcheck for llama.cpp service
- API waits (or retries) if llama isn’t ready

### 10. Interactive terminals (TUI/CLI) with Docker

For terminal apps, use:

- `stdin_open: true`
- `tty: true`

And run with:

- `docker compose run --rm <service> ...`

`run` is preferred for one-off interactive commands.

### 11. Persistent data strategy

For this project you should persist:

- `output/` (jobs, db, artifacts)
- `input/` (if using server-side path mode)
- model directories if not baked into image

Use bind mounts while developing:

- easy inspection from host
- easy backup

### 12. CPU vs GPU notes

Start with CPU-first Dockerization.

Then add GPU:

- NVIDIA Container Toolkit on host
- GPU-enabled image/runtime settings
- service-level `gpus: all` (or equivalent)

Do not optimize GPU setup before basic container flow is stable.

---

## Part 2: Applying Docker to This Project

This section uses your current project behavior:

- API entrypoint: `run_api.py` or `uvicorn pipeline.api.main:app`
- CLI entrypoint: `python -m pipeline.cli_client`
- TUI entrypoint: `python -m pipeline.tui`
- API env vars:
  - `PIPELINE_PRESET`
  - `PIPELINE_NUM_WORKERS`
  - `PIPELINE_DB_PATH`
  - `PIPELINE_QUEUE_MAXSIZE`
- Client env var:
  - `PIPELINE_API_URL`
- KIE default llama.cpp URL in config defaults to `http://localhost:8080/v1/chat/completions`

### 1. Architecture choices for this project

Recommended target architecture:

1. `pipeline-api` container (FastAPI + worker processes)
2. `llama-cpp` container (OpenAI-compatible endpoint)
3. optional one-off `pipeline-cli` container
4. optional one-off `pipeline-tui` container

And one shared Docker network between `pipeline-api` and `llama-cpp`.

### 2. Important project-specific caveat (llama URL)

Because `localhost` inside `pipeline-api` is not the llama container:

- You must configure KIE to call `http://llama-cpp:8080/v1/chat/completions`
- Not `http://localhost:8080/...`

Your current code gets LLM settings from global preset `key_info` config; template overrides do not include `llm_base_url`. So containerized deployment needs an explicit config strategy for that URL.

### 3. Suggested file set to add (later)

When you implement this, you will likely add:

- `Dockerfile`
- `.dockerignore`
- `docker-compose.yml`
- `.env.example`
- maybe `docker-compose.override.yml` for local-only overrides

### 4. Example Dockerfile (API image)

Use this as a starting draft:

```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# System deps required by this project (pdf2image/poppler + OpenCV runtime libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python", "run_api.py", "--host", "0.0.0.0", "--port", "8000", "--preset", "vehicle_document", "--num-workers", "1"]
```

### 5. Example `docker-compose.yml` (API + llama + optional cli/tui)

```yaml
services:
  pipeline-api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: pipeline-api
    ports:
      - "${API_PORT:-8000}:8000"
    environment:
      PIPELINE_PRESET: ${PIPELINE_PRESET:-vehicle_document}
      PIPELINE_NUM_WORKERS: ${PIPELINE_NUM_WORKERS:-1}
      PIPELINE_DB_PATH: ${PIPELINE_DB_PATH:-output/pipeline_jobs.db}
      PIPELINE_QUEUE_MAXSIZE: ${PIPELINE_QUEUE_MAXSIZE:-100}
    volumes:
      - ./input:/app/input
      - ./output:/app/output
      - ./models:/app/models
      - ./confidence_threshold.toml:/app/confidence_threshold.toml:ro
    depends_on:
      - llama-cpp
    networks:
      - pipeline-net
    command: >
      python run_api.py
      --host 0.0.0.0
      --port 8000
      --preset ${PIPELINE_PRESET:-vehicle_document}
      --num-workers ${PIPELINE_NUM_WORKERS:-1}
      --db-path ${PIPELINE_DB_PATH:-output/pipeline_jobs.db}
      --queue-maxsize ${PIPELINE_QUEUE_MAXSIZE:-100}

  llama-cpp:
    image: ${LLAMA_CPP_IMAGE:-ghcr.io/ggml-org/llama.cpp:server}
    container_name: llama-cpp
    ports:
      - "${LLAMA_PORT:-8080}:8080"
    volumes:
      - ${LLAMA_MODEL_DIR:-./llms}:/models
    command: >
      -m /models/${LLAMA_MODEL_FILE}
      -c ${LLAMA_CTX:-16384}
      -np ${LLAMA_PARALLEL:-4}
      -cb
      -t ${LLAMA_THREADS:-8}
      -ngl ${LLAMA_NGL:-0}
      --host 0.0.0.0
      --port 8080
    networks:
      - pipeline-net

  pipeline-cli:
    build:
      context: .
      dockerfile: Dockerfile
    profiles: ["tools"]
    environment:
      PIPELINE_API_URL: http://pipeline-api:8000
    volumes:
      - ./input:/app/input
      - ./output:/app/output
    networks:
      - pipeline-net
    entrypoint: ["python", "-m", "pipeline.cli_client"]

  pipeline-tui:
    build:
      context: .
      dockerfile: Dockerfile
    profiles: ["tools"]
    environment:
      PIPELINE_API_URL: http://pipeline-api:8000
    volumes:
      - ./input:/app/input
      - ./output:/app/output
    networks:
      - pipeline-net
    stdin_open: true
    tty: true
    entrypoint: ["python", "-m", "pipeline.tui"]

networks:
  pipeline-net:
    driver: bridge
```

### 6. Example `.env.example`

```env
# API
API_PORT=8000
PIPELINE_PRESET=vehicle_document
PIPELINE_NUM_WORKERS=1
PIPELINE_DB_PATH=output/pipeline_jobs.db
PIPELINE_QUEUE_MAXSIZE=100

# llama.cpp
LLAMA_PORT=8080
LLAMA_CPP_IMAGE=ghcr.io/ggml-org/llama.cpp:server
LLAMA_MODEL_DIR=./llms
LLAMA_MODEL_FILE=V1.1/ft_Qwen2.5-0.5B-Instruct.Q4_K_M.gguf
LLAMA_CTX=16384
LLAMA_PARALLEL=4
LLAMA_THREADS=8
LLAMA_NGL=0
```

### 7. How to run (when you implement)

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f pipeline-api
```

Health checks:

- API: `http://localhost:8000/health`
- llama.cpp: `http://localhost:8080` (or its health endpoint if exposed by selected image)

### 8. How to access CLI and TUI

#### A) Best developer UX: run CLI/TUI on your own computer, API on VM/container

On your local machine:

```bash
set PIPELINE_API_URL=http://<vm-ip>:8000
python -m pipeline.cli_client interactive
python -m pipeline.tui
```

Pros:

- native terminal UX
- easiest keyboard interaction

#### B) Run CLI from container as one-off tool

```bash
docker compose run --rm --profile tools pipeline-cli jobs --limit 20
docker compose run --rm --profile tools pipeline-cli interactive
```

#### C) Run TUI inside container on VM terminal/SSH session

From VM terminal:

```bash
docker compose run --rm --profile tools pipeline-tui
```

From SSH:

- Use interactive SSH (`ssh -t`) so TTY is allocated.
- TUI is text-based, so this works over SSH, but latency impacts responsiveness.

### 9. Localhost vs VM access cheat sheet

- Inside `pipeline-api` container:
  - `http://localhost:8000` = API itself
  - `http://llama-cpp:8080` = llama service
- On VM host:
  - `http://localhost:8000` = mapped API port on VM
- On your laptop:
  - `http://<vm-ip>:8000` = same API from outside VM

### 10. Data paths in your project under Docker

Persist these with bind mounts:

- `./output:/app/output`
  - contains `pipeline_jobs.db`, job artifacts, results
- `./input:/app/input`
  - input files for `--use-input-path` mode
- `./models:/app/models`
  - model files referenced by configs
- `./llms:/models` (for llama container)

### 11. First execution checklist for your project

1. Build image and start services.
2. Confirm API health endpoint.
3. Confirm llama container is reachable from API network.
4. Run template migration once:
   - `docker compose exec pipeline-api python -m scripts.migrate_kie_templates`
5. Submit one sample file via CLI.
6. Validate outputs under `output/jobs/...`.

### 12. Common failure modes and fixes

- **KIE fails with connection error to llama**:
  - API likely still using `localhost:8080` internally.
  - Configure URL to `llama-cpp:8080` in the API runtime config path.

- **Works on VM but not from laptop**:
  - Port not published, or firewall closed.
  - Verify VM listens on `0.0.0.0` and security rules allow `8000`.

- **TUI fails in container**:
  - missing `tty`/`stdin_open`
  - non-interactive SSH session

- **Large/slow builds**:
  - missing `.dockerignore`
  - too many large artifacts in build context

- **Output/db disappears after restart**:
  - forgot volume mount for `output/`

### 13. Suggested rollout strategy (low risk)

1. Dockerize only `pipeline-api` first (no llama container yet).
2. Then add `llama-cpp` service and internal network call.
3. Then add optional `pipeline-cli`/`pipeline-tui` tool services.
4. After stable CPU path, evaluate GPU path.

### 14. What to decide before implementation

1. Will llama.cpp run in Docker or directly on VM host?
2. Do you want TUI mainly local (recommended) or SSH-in-VM usage?
3. Will models be baked into image or mounted from host?
4. CPU-only first, or immediate GPU setup?

---

If you want, the next step can be a concrete implementation plan that creates:

1. `Dockerfile`
2. `.dockerignore`
3. `docker-compose.yml`
4. `.env.example`
5. a short `make`/PowerShell command set for daily use

without changing the core pipeline code initially.
