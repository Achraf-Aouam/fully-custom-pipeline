# Docker & MLOps Guide for the MD-KIE Pipeline

> **Document status:** `future guide`
> **State:** forward-looking Docker/MLOps guidance and education material
> **Use this for:** future operational design and onboarding
> **Do not use this as:** proof that the full MLOps stack in this guide is already implemented

> **Who this is for**: You are new to Docker and MLOps. Part 1 builds genuine mental models.
> Part 2 applies every concept directly to _this_ project as a hands-on exercise.
> **Nothing in this document modifies any code** — it is purely educational + a planning reference.

---

# Part 1 — Docker Fundamentals

## 1.1 What Is Docker? (The Core Mental Model)

Forget "containers are like VMs". Here is a better mental model:

> A **Docker image** is a frozen snapshot of a Linux filesystem, plus a default command to run.
> A **Docker container** is a _running process_ that uses its own copy of that filesystem (isolated from the host).

The host OS kernel is shared. Nothing else is. Containers are isolated via Linux namespaces (they see their own filesystem, network interfaces, process tree) and controlled via cgroups (CPU/memory limits).

```
Your Windows machine (or VM)
  └── WSL2 / Linux kernel (Docker uses this on Windows)
        ├── Container A  → has its own /usr, /home, /app, own network
        ├── Container B  → has its own /usr, /home, /app, own network
        └── Container C  → ...
```

**Image vs Container**: The same image can spawn 10 containers. An image is read-only; each container adds a thin writable layer on top.

---

## 1.2 The Dockerfile — Building an Image

A `Dockerfile` is a script of instructions that Docker executes _in sequence_ to build an image.
Every instruction creates a new **layer**. Layers are cached — if a line and everything above it didn't change, Docker reuses the cache. **This is why order matters**.

### Anatomy of a Dockerfile

```dockerfile
# 1. Base image — you always start FROM something
FROM python:3.11-slim

# 2. Metadata (optional but good practice)
LABEL maintainer="you@example.com"

# 3. Environment variables baked into the image
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 4. System-level packages (apt, apk, etc.)
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*   # always clean apt cache in the same layer!

# 5. Set a working directory inside the container
WORKDIR /app

# 6. Copy dependency file FIRST (cache trick — see below)
COPY requirements.txt .

# 7. Install Python deps
RUN pip install --no-cache-dir -r requirements.txt

# 8. Copy the rest of the source code
COPY . .

# 9. Expose a port (documentation only — doesn't actually open anything)
EXPOSE 8000

# 10. The command to run when the container starts
CMD ["python", "run_api.py", "--host", "0.0.0.0", "--port", "8000"]
```

### The Layer Cache Trick (Critical for Build Speed)

```
COPY requirements.txt .       ← Layer N  (rarely changes)
RUN pip install ...           ← Layer N+1 (expensive, reused if requirements.txt unchanged)
COPY . .                      ← Layer N+2 (changes frequently — only this layer rebuilds)
```

If you did `COPY . .` first, every single source code edit would invalidate the pip install layer and force a full reinstall. **Always copy dependency files before source code.**

### Key Dockerfile Instructions Reference

| Instruction  | What it does                                                                 |
| ------------ | ---------------------------------------------------------------------------- |
| `FROM`       | Sets base image                                                              |
| `RUN`        | Executes a shell command during **build**                                    |
| `COPY`       | Copies files from host into image                                            |
| `ADD`        | Like COPY but also unpacks tarballs (avoid unless needed)                    |
| `ENV`        | Sets environment variables inside the image                                  |
| `ARG`        | Build-time variable (not available at runtime)                               |
| `WORKDIR`    | Sets the current directory for subsequent instructions                       |
| `EXPOSE`     | Documents which port the app uses (informational only)                       |
| `ENTRYPOINT` | The fixed executable to run                                                  |
| `CMD`        | Default arguments for ENTRYPOINT (or the full command if no ENTRYPOINT)      |
| `VOLUME`     | Declares a mount point (informational, but also creates an anonymous volume) |
| `USER`       | Switch to a non-root user (security best practice)                           |

### ENTRYPOINT vs CMD

```dockerfile
# Pattern 1: CMD only — full command, can be fully overridden at runtime
CMD ["python", "run_api.py"]

# Pattern 2: ENTRYPOINT + CMD — fixed executable, overridable args
ENTRYPOINT ["python", "run_api.py"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
# docker run myimage --port 9000  → runs: python run_api.py --port 9000
```

---

## 1.3 The .dockerignore File

Like `.gitignore` but for Docker's build context. Everything in the build context is sent to the Docker daemon before building starts. Ignoring large directories massively speeds up `docker build`.

```
# .dockerignore
__pycache__/
*.pyc
*.pyo
myvenv/
.venv/
.git/
.pytest_cache/
output/
*.log
*.db
models/           # large model weights — load at runtime, don't bake in
```

> **Rule of thumb**: if it's in `.gitignore`, it probably belongs in `.dockerignore` too, plus add your venv and model weight directories.

---

## 1.4 Building and Running Images

```bash
# Build: tag the image as "my-pipeline:latest"
docker build -t my-pipeline:latest .

# Build with a custom Dockerfile location
docker build -f docker/Dockerfile.api -t my-pipeline:api .

# Run a container (foreground, ctrl+c to stop)
docker run my-pipeline:latest

# Run in background (detached)
docker run -d my-pipeline:latest

# Run with a name (easier to reference later)
docker run -d --name pipeline-api my-pipeline:latest

# Pass environment variables at runtime
docker run -d -e PIPELINE_PRESET=high_quality my-pipeline:latest

# Map a host port to a container port: -p HOST_PORT:CONTAINER_PORT
docker run -d -p 8000:8000 my-pipeline:latest

# Mount a host directory as a volume: -v HOST_PATH:CONTAINER_PATH
docker run -d -v /host/output:/app/output my-pipeline:latest

# Interactive shell inside a running container
docker exec -it pipeline-api bash

# View logs
docker logs -f pipeline-api

# Stop / remove a container
docker stop pipeline-api
docker rm pipeline-api

# List images / containers
docker images
docker ps       # running containers
docker ps -a    # all containers (including stopped)
```

---

## 1.5 Docker Networking — The Most Important Section

This is the concept most beginners get wrong. Understanding it removes an entire class of bugs.

### The Fundamental Rule

> **`localhost` inside a container refers to THAT container, not your machine.**

When your pipeline app runs inside a container and tries to connect to `http://localhost:11434` (Ollama/llama.cpp), it is looking for port 11434 _inside its own container_. It won't find anything there unless Ollama is also in the same container.

### Network Drivers

Docker has several network modes:

| Mode               | What it does                                                                                                                                                                       |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bridge` (default) | Each container gets its own virtual network interface. Containers on the same bridge can reach each other by container name (if using Docker Compose)                              |
| `host`             | Container shares the _host's_ network stack. `localhost` inside = `localhost` on the host. Fastest, but no isolation. Linux only (not available on Docker Desktop for Windows/Mac) |
| `none`             | No networking at all                                                                                                                                                               |
| custom bridge      | User-defined bridge networks — this is what Docker Compose creates                                                                                                                 |

### How Containers Find Each Other (Docker Compose + Custom Bridge)

When you define services in `docker-compose.yml`, Docker Compose automatically creates a **custom bridge network** and registers each service name as a **DNS hostname** on that network.

```yaml
services:
  api: # ← hostname "api" is registered on the internal network
    ...
  llama: # ← hostname "llama" is registered on the internal network
    ...
```

Inside the `api` container: `http://llama:8080` works. `http://localhost:8080` does NOT reach llama.

### Localhost Scenarios — Summary Table

| Who is connecting         | To what                                | Correct address                                                               |
| ------------------------- | -------------------------------------- | ----------------------------------------------------------------------------- |
| Your browser (on your PC) | API container, port 8000 published     | `http://localhost:8000`                                                       |
| Your browser (on your PC) | VM running Docker, port 8000 published | `http://<VM_IP>:8000`                                                         |
| `api` container           | `llama` container (Compose network)    | `http://llama:8080`                                                           |
| `api` container           | Something on the host machine          | `http://host.docker.internal:PORT` (Windows/Mac) or `172.17.0.1:PORT` (Linux) |
| SSH into VM, run curl     | API container, port 8000 published     | `http://localhost:8000` (from VM's perspective)                               |

### Port Publishing: `-p` vs. `expose:`

```yaml
# docker-compose.yml
services:
  api:
    expose:
      - "8000" # Only visible to OTHER containers on the same Docker network.
        # NOT accessible from your host machine.
    ports:
      - "8000:8000" # HOST_PORT:CONTAINER_PORT — accessible from outside Docker.
```

**Use `expose:` for inter-container communication only.**
**Use `ports:` when you need to reach the service from your browser or another machine.**

### Accessing from Outside a VM

If Docker runs on a remote VM (cloud VM, lab server, etc.):

1. The VM must have port 8000 open in its **firewall/security group**
2. The container must have published the port with `ports: - "8000:8000"`
3. You access it at `http://<VM_PUBLIC_IP>:8000`

The API is then reachable from anywhere on the internet (if the firewall allows it). For production, put a reverse proxy (nginx) in front.

---

## 1.6 Docker Compose — Orchestrating Multiple Containers

`docker-compose.yml` defines the full system: all services, their images, how they connect, what volumes they share, what environment variables they receive.

### Structure of a docker-compose.yml

```yaml
version: "3.9" # compose file format version

services: # the containers to run
  service-name:
    image: some-docker-image:tag # use a pre-built image
    # OR
    build:
      context: . # build from a local Dockerfile
      dockerfile: docker/Dockerfile.api

    container_name: my-container # optional — fixed name

    ports:
      - "HOST:CONTAINER" # publish to host

    expose:
      - "8000" # only for inter-container use

    environment: # inline env vars
      - MY_VAR=some_value
      - ANOTHER_VAR=${HOST_ENV_VAR} # inherit from host's env

    env_file: # load from a .env file
      - .env

    volumes:
      - ./host/path:/container/path # bind mount (syncs host dir)
      - named-volume:/container/path # managed Docker volume

    depends_on:
      - other-service # wait for other-service to START (not be healthy)

    healthcheck: # probe to determine if service is ready
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      timeout: 5s
      retries: 3

    restart: unless-stopped # auto-restart policy

    networks:
      - my-network # assign to a custom network

volumes: # declare named volumes
  named-volume:

networks: # declare custom networks
  my-network:
```

### Common Docker Compose Commands

```bash
# Start all services (foreground)
docker compose up

# Start in background (detached)
docker compose up -d

# Start only specific services
docker compose up -d api

# Force rebuild images before starting
docker compose up -d --build

# Stop all services (containers kept, can be restarted)
docker compose stop

# Stop AND remove containers (volumes retained)
docker compose down

# Stop AND remove containers + volumes
docker compose down -v

# View logs of all services (follow)
docker compose logs -f

# View logs of one service
docker compose logs -f api

# Open a shell in a running service
docker compose exec api bash

# Run a one-off command in a new container (doesn't start the service)
docker compose run --rm api python -c "import pipeline; print('ok')"

# Show running services
docker compose ps
```

---

## 1.7 Environment Variables and .env Files

### The Three Ways to Inject Config

**1. Baked into the image (Dockerfile `ENV`):**

```dockerfile
ENV PIPELINE_PRESET=high_quality
```

Least flexible — you'd need to rebuild the image to change it. Avoid for anything that changes between environments.

**2. docker-compose.yml `environment:` block:**

```yaml
environment:
  - PIPELINE_PRESET=high_quality
  - PIPELINE_NUM_WORKERS=2
```

Good for non-secret config. Visible in the compose file — fine for team repos.

**3. .env file + `env_file:` directive:**

```yaml
env_file:
  - .env
```

Loaded from a `.env` file that you DO NOT commit to git:

```bash
# .env (add to .gitignore!)
PIPELINE_PRESET=high_quality
PIPELINE_NUM_WORKERS=4
LLAMACPP_API_KEY=super_secret
```

### Variable Substitution in docker-compose.yml

```yaml
services:
  api:
    image: my-pipeline:${APP_VERSION:-latest} # uses $APP_VERSION or "latest"
    environment:
      - WORKERS=${WORKERS:-1} # default fallback with :-
```

Docker Compose automatically reads a `.env` file in the same directory for substitutions in the compose file itself.

### The Secrets Hierarchy (Best Practice)

```
Most flexible / secure
  ↑  Docker secrets (Swarm/Kubernetes) — production
  |  .env file + env_file directive — staging
  |  environment: block in compose — dev
  ↓  ENV in Dockerfile — build defaults only
Least flexible
```

---

## 1.8 Volumes and Data Persistence

By default, when a container is removed, all data written inside it is lost. Volumes solve this.

### Bind Mounts vs Named Volumes

**Bind Mount** — a direct link to a host path:

```yaml
volumes:
  - ./output:/app/output # host path : container path
```

- Pro: Easy to access files from host, great for development
- Con: Tied to a specific host path, less portable

**Named Volume** — Docker manages the storage location:

```yaml
volumes:
  - pipeline-db:/app/output

volumes:
  pipeline-db:               # declared at top level
```

- Pro: Portable, Docker manages lifecycle, survives container recreation
- Con: Harder to inspect from host (though `docker volume inspect` helps)

**For this project**: Use bind mounts for `output/`, `input/`, `configs/`, and `models/` during development (you want to see and edit these files from your IDE). Use named volumes for the SQLite database file in production.

---

## 1.9 Multi-Stage Builds (Advanced but Useful)

For the pipeline, the image would be huge (PyTorch, PaddleOCR, etc.). Multi-stage builds let you separate build-time dependencies from runtime dependencies.

```dockerfile
# Stage 1: build
FROM python:3.11 as builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

# Stage 2: runtime (smaller base)
FROM python:3.11-slim as runtime
COPY --from=builder /install /usr/local
WORKDIR /app
COPY . .
CMD ["python", "run_api.py"]
```

The final image only contains what's in the `runtime` stage.

---

## 1.10 Accessing a TUI in Docker — The Core Challenge

A TUI (Text User Interface, like your Textual app) needs a real terminal — specifically, it needs `stdin` to be a TTY (a pseudo-terminal). Docker supports this.

### Option A: Run TUI Interactively in the Container (SSH Scenario)

If you SSH into the VM and want to use the TUI directly:

```bash
# SSH into VM first, then:
docker exec -it <container_name> python -m pipeline.tui
# OR if the container is the pipeline image:
docker run -it --rm \
  --network pipeline_default \
  -e PIPELINE_API_URL=http://api:8000 \
  my-pipeline:latest python -m pipeline.tui
```

`-it` = `-i` (keep stdin open) + `-t` (allocate a pseudo-TTY). Without both flags, the TUI won't render properly.

### Option B: `textual-serve` — Access TUI in Your Browser from Anywhere

`textual-serve` is already in your `requirements.txt`! It wraps a Textual app and serves it over HTTP, so you can access the TUI from a browser on your local PC even if the pipeline runs on a remote VM.

```bash
# Inside the container (or on the server):
textual serve "python -m pipeline.tui" --host 0.0.0.0 --port 8001

# Then on your local PC, browser → http://<VM_IP>:8001
```

This is the "right" answer for remote TUI access.

### Option C: Run TUI Locally, Point at Remote API

Since the TUI only communicates with the API over HTTP/WebSocket, you can run the TUI on your local Windows machine and point it at the remote API:

```bash
# On your local machine (with the project installed)
PIPELINE_API_URL=http://<VM_IP>:8000 python -m pipeline.tui
```

This is often the most pleasant developer experience when you SSH is available.

### Summary: TUI Access Matrix

| Where pipeline runs | Where you are                     | Best approach                                                   |
| ------------------- | --------------------------------- | --------------------------------------------------------------- |
| Local Docker        | Local machine                     | `docker exec -it <c> python -m pipeline.tui` or run TUI locally |
| Remote VM Docker    | Remote VM (SSH)                   | `docker exec -it <c> python -m pipeline.tui`                    |
| Remote VM Docker    | Your local PC                     | `textual-serve` in container → browser on PC                    |
| Remote VM Docker    | Your local PC (project installed) | `PIPELINE_API_URL=http://<VM>:8000 python -m pipeline.tui`      |

---

## 1.11 GPU Access in Docker

For PyTorch (CUDA) and PaddleOCR, you need the `--gpus` flag:

```bash
# Give container access to all GPUs
docker run --gpus all my-pipeline:latest

# Give access to a specific GPU
docker run --gpus '"device=0"' my-pipeline:latest
```

In docker-compose.yml:

```yaml
services:
  api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Requirements:

- NVIDIA Container Toolkit must be installed on the host: `nvidia-container-toolkit`
- The Docker base image must include the right CUDA version (e.g., `nvidia/cuda:12.6.x-runtime-ubuntu22.04`)

---

# Part 2 — Applying Docker to the MD-KIE Pipeline

Now let's apply everything from Part 1 directly to this project.

## 2.1 Project Architecture Overview

The pipeline has these components that need to run:

```
┌────────────────────────────────────────────────────────┐
│                   Docker Compose Stack                 │
│                                                        │
│  ┌─────────────────────┐   ┌──────────────────────┐   │
│  │   pipeline-api      │──▶│   llama-cpp          │   │
│  │  (FastAPI + workers)│   │  (LLM inference)     │   │
│  │  Port: 8000         │   │  Port: 8080          │   │
│  └─────────────────────┘   └──────────────────────┘   │
│           │                                            │
│  ┌────────▼────────────┐                               │
│  │   Shared Volumes    │                               │
│  │  - input/           │                               │
│  │  - output/          │                               │
│  │  - models/          │                               │
│  │  - configs/         │                               │
│  └─────────────────────┘                               │
└────────────────────────────────────────────────────────┘

  ┌─────────────────────┐
  │   pipeline-tui      │  ← NOT in Compose (runs separately,
  │  (Textual TUI)      │    on host or via textual-serve)
  │  Connects via HTTP  │
  └─────────────────────┘
```

Key observations from the code:

- `run_api.py` starts uvicorn on `0.0.0.0:8000` — already set up for containerization
- `cli_client.py` uses `PIPELINE_API_URL` env var with default `http://localhost:8000`
- `tui/app.py` uses `PIPELINE_API_URL` env var with default `http://localhost:8000`
- The API binds to `0.0.0.0` — it will accept connections from any network interface

---

## 2.2 The Planned Dockerfile (pipeline API)

We will need a GPU-capable base image because of PyTorch (CUDA 12.6 based on `requirements.txt`).

```dockerfile
# docker/Dockerfile.api
FROM nvidia/cuda:12.6.1-runtime-ubuntu22.04

# Avoid interactive apt prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-pip \
    python3.11-venv \
    poppler-utils \        # for pdf2image
    libgomp1 \             # for LightGBM / XGBoost
    libgl1-mesa-glx \      # for OpenCV
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Make python3.11 the default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

WORKDIR /app

# Install Python dependencies FIRST (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install the project itself (makes 'pipeline' CLI available)
COPY pyproject.toml .
COPY pipeline/ ./pipeline/

RUN pip install --no-cache-dir -e .

# Copy remaining config and scripts
COPY configs/ ./configs/
COPY confidence_threshold.toml .
COPY run_api.py .

# Runtime config (can be overridden by env vars or docker-compose)
ENV PIPELINE_PRESET=high_quality
ENV PIPELINE_NUM_WORKERS=1
ENV PIPELINE_DB_PATH=output/pipeline_jobs.db
ENV PIPELINE_QUEUE_MAXSIZE=100

EXPOSE 8000

# Use the run_api.py entrypoint — it reads from env vars we set above
CMD ["python", "run_api.py", "--host", "0.0.0.0", "--port", "8000"]
```

**What we DON'T copy into the image:**

- `models/` — gigabytes of weights, mount as a volume
- `input/` — user data, mount as a volume
- `output/` — runtime data (DB, results), mount as a volume
- `myvenv/` — we install fresh with pip inside the container
- `experiments/` — development artifacts

---

## 2.3 The .dockerignore

```
# .dockerignore
__pycache__/
*.pyc
*.pyo
*.pyd
.git/
.gitignore
.pytest_cache/
.vscode/
myvenv/
.venv/
venv/

# Large runtime directories — mounted as volumes
models/
input/
output/
experiments/

# Not needed in image
*.md
plans/
docs/
tests/
scripts/
temp.md
```

---

## 2.4 The docker-compose.yml

```yaml
version: "3.9"

services:
  # ──────────────────────────────────────────────
  # 1. LLaMA.cpp server (LLM inference backend)
  # ──────────────────────────────────────────────
  llama:
    image: ghcr.io/ggerganov/llama.cpp:server-cuda # official llama.cpp Docker image
    container_name: pipeline-llama
    restart: unless-stopped

    volumes:
      - ./models:/models:ro # mount local models/ dir read-only inside container

    # The llama.cpp server command — adjust model path as needed
    command: >
      --model /models/your-model.gguf
      --host 0.0.0.0
      --port 8080
      --n-gpu-layers 35

    expose:
      - "8080" # Only the pipeline-api needs to reach this — no host exposure needed

    # Optional: publish to host for debugging
    # ports:
    #   - "8080:8080"

    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 15s
      timeout: 10s
      retries: 5
      start_period: 60s # Give the model time to load

    networks:
      - pipeline-net

  # ──────────────────────────────────────────────
  # 2. Pipeline API + Workers
  # ──────────────────────────────────────────────
  api:
    build:
      context: .
      dockerfile: docker/Dockerfile.api
    container_name: pipeline-api
    restart: unless-stopped

    env_file:
      - .env # loads PIPELINE_PRESET, WORKERS, etc.

    environment:
      # Override the default localhost URL.
      # "llama" resolves to the llama container on the Docker network.
      - LLAMACPP_BASE_URL=http://llama:8080

    volumes:
      - ./input:/app/input # drop files here to process
      - ./output:/app/output # results + SQLite DB persist here
      - ./models:/app/models:ro # OCR/layout models (read-only)
      - ./configs:/app/configs # KIE templates, pipeline configs

    ports:
      - "${API_PORT:-8000}:8000" # Expose to host (and thus to browser / remote machines)

    depends_on:
      llama:
        condition: service_healthy # Wait for llama to be responding

    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

    networks:
      - pipeline-net

  # ──────────────────────────────────────────────
  # 3. TUI served in browser (optional service)
  # ──────────────────────────────────────────────
  tui-serve:
    build:
      context: .
      dockerfile: docker/Dockerfile.api # same image, different command
    container_name: pipeline-tui
    restart: unless-stopped

    environment:
      - PIPELINE_API_URL=http://api:8000 # TUI talks to api container, NOT localhost

    command: >
      textual serve "python -m pipeline.tui"
      --host 0.0.0.0
      --port 8001

    ports:
      - "8001:8001" # Access TUI via browser at http://<host>:8001

    depends_on:
      - api

    networks:
      - pipeline-net

networks:
  pipeline-net:
    driver: bridge
```

---

## 2.5 The .env File

Create this at the project root. **Add it to `.gitignore`** — it should never be committed.

```bash
# .env — not committed to git
# ─── Pipeline API config ───────────────────────────────────────────
PIPELINE_PRESET=high_quality
PIPELINE_NUM_WORKERS=2
PIPELINE_QUEUE_MAXSIZE=100
PIPELINE_DB_PATH=output/pipeline_jobs.db

# ─── Port published on the host ────────────────────────────────────
API_PORT=8000

# ─── Model config (used by llama.cpp service) ──────────────────────
LLAMA_MODEL_PATH=/models/your-model.gguf
LLAMA_GPU_LAYERS=35

# ─── (Optional) API security in production ─────────────────────────
# PIPELINE_API_KEY=changeme
```

Provide a committed `.env.example` with placeholder values for teammates:

```bash
# .env.example — safe to commit
PIPELINE_PRESET=high_quality
PIPELINE_NUM_WORKERS=1
API_PORT=8000
LLAMA_MODEL_PATH=/models/YOUR_MODEL_HERE.gguf
LLAMA_GPU_LAYERS=35
```

---

## 2.6 How the CLI Talks to the API in Docker

The `pipeline` CLI (`cli_client.py`) uses `PIPELINE_API_URL` to find the server. Here's how to use it in each scenario:

### Scenario A: Running CLI on the Same VM That Runs Docker

The API port is published to the host (`ports: - "8000:8000"`), so from the VM:

```bash
# Default works because API port is published to localhost on VM
pipeline jobs

# Or explicitly
pipeline --api-url http://localhost:8000 jobs
```

### Scenario B: Running CLI Inside the Docker Network

If you want to run the CLI as a Docker one-off command on the compose network:

```bash
docker compose run --rm \
  -e PIPELINE_API_URL=http://api:8000 \
  api pipeline jobs
```

### Scenario C: Running CLI on Your Local Windows Machine

The CLI is just a Python script — install the project on Windows and point at the VM:

```powershell
# In your Windows Python env, with project installed:
$env:PIPELINE_API_URL = "http://<VM_IP>:8000"
pipeline jobs
pipeline submit my_document.pdf
```

---

## 2.7 Accessing the TUI — All Scenarios

### If You SSH Into the VM

```bash
# Method 1: Attach to the running API container directly
docker exec -it pipeline-api python -m pipeline.tui

# Method 2: Spin up a standalone TUI container on the compose network
docker compose run --rm \
  -e PIPELINE_API_URL=http://api:8000 \
  --name tui-session \
  api python -m pipeline.tui
```

Both require `-it` allocation (SSH sessions are TTYs by default ✓).

### If You Are on Your Local Windows Machine

**Option 1 — textual-serve (browser-based):**

```bash
# Start the tui-serve service if not already running
docker compose up -d tui-serve
# Then open your browser → http://<VM_IP>:8001
```

**Option 2 — Run TUI locally (best DX):**

```powershell
# On your Windows machine, with project installed locally:
$env:PIPELINE_API_URL = "http://<VM_IP>:8000"
python -m pipeline.tui
```

The TUI renders in your local Windows terminal (Windows Terminal / VS Code terminal). All API calls go over HTTP to the remote VM. WebSocket updates also work. This is the smoothest experience.

**Option 3 — SSH with port forwarding + local TUI:**

```bash
# Create an SSH tunnel: local port 8000 → VM port 8000
ssh -L 8000:localhost:8000 user@<VM_IP>
# Then locally (in another terminal):
python -m pipeline.tui  # DEFAULT_API_URL=http://localhost:8000 works!
```

---

## 2.8 Volume Strategy for This Project

| Directory    | Volume Type                              | Rationale                                             |
| ------------ | ---------------------------------------- | ----------------------------------------------------- |
| `input/`     | Bind mount `./input:/app/input`          | You drop documents here from your machine             |
| `output/`    | Bind mount `./output:/app/output`        | SQLite DB + extracted results — you need to read them |
| `models/`    | Bind mount `./models:/app/models:ro`     | Large files — never bake into image                   |
| `configs/`   | Bind mount `./configs:/app/configs`      | KIE templates — you edit these frequently             |
| `llm models` | Bind mount `./models:/models:ro` (llama) | Same models dir, separate mount in llama container    |

The `output/pipeline_jobs.db` SQLite file lives in the `output/` bind mount, so it persists across container restarts and you can inspect it with any SQLite tool from your host.

---

## 2.9 Build Strategy for the Large Dependencies

The pipeline `requirements.txt` has ~220 packages including PyTorch (CUDA), PaddleOCR, OpenVINO, etc. The first build will take a very long time (possibly 20-40 minutes). After that, the pip install layer is cached and only rebuilds if `requirements.txt` changes.

**Tip**: Use a pre-built base image that already has PyTorch installed (e.g., `pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime`) and only install the project-specific packages on top:

```dockerfile
# Faster iteration: start FROM a PyTorch image
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

WORKDIR /app
COPY requirements-project-only.txt .   # a slimmed requirements without torch/torchvision
RUN pip install --no-cache-dir -r requirements-project-only.txt
...
```

This reduces the number of packages pip has to download and resolve from ~220 to a much smaller set.

---

## 2.10 Workflow: Day-to-Day Docker Commands

Once the compose file exists, your typical workflow:

```bash
# First time ever (or after requirements change):
docker compose build --no-cache

# Normal start (builds only if image doesn't exist):
docker compose up -d

# Check everything is healthy:
docker compose ps
docker compose logs -f api

# Submit a document:
pipeline submit input/my_doc.pdf

# Open the TUI (SSH'd into VM):
docker exec -it pipeline-api python -m pipeline.tui

# Change a config and restart only the API:
docker compose restart api

# Full teardown (keeps volumes/data):
docker compose down

# Full teardown including removing volumes (DELETES DATABASE):
docker compose down -v
```

---

## 2.11 What We Are NOT Doing (Yet) and Why

| Feature             | Why skipped for now                                                           |
| ------------------- | ----------------------------------------------------------------------------- |
| Kubernetes          | Overkill for a single-machine pipeline; add when you need horizontal scaling  |
| Docker Swarm        | Same — single node is fine                                                    |
| Image registry      | Only needed when deploying to multiple machines                               |
| Nginx reverse proxy | Add when you need HTTPS / multiple services behind one domain                 |
| Docker secrets      | `.env` file is fine for a private server; secrets for multi-tenant production |
| Health-check on API | Should be added — the `/health` endpoint already exists                       |

---

## 2.12 Next Steps (When You're Ready to Implement)

1. Create `docker/Dockerfile.api` following Section 2.2
2. Create `.dockerignore` following Section 2.3
3. Create `docker-compose.yml` following Section 2.4
4. Create `.env` from `.env.example`
5. `docker compose build` — fix any build errors
6. `docker compose up -d llama` — start llama, confirm it loads the model
7. `docker compose up -d api` — start API, `docker compose logs -f api`
8. `curl http://localhost:8000/health` from the VM — confirm API is up
9. `pipeline jobs` — confirm CLI can reach the API
10. Test TUI via one of the access methods in Section 2.7

---

_Guide written 2026-03-03. Architecture based on the project as it exists at that date._
