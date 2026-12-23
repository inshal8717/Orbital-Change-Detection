# FastAPI service plan

Branch to create: `fastapi-service`, from `foundation-encoder` (the default branch). Written 2026-12-23.
Status: Steps 0 to 4 built and verified on the `fastapi-service` branch (not yet committed). Step 5 (deploy) is the user's.

This file is the working plan for a Claude Code session that has no memory of the conversation that produced it. Read it
fully before touching code. Tick boxes as work proceeds. Do not widen scope.

## 0. Working rules

- Never commit to the default branch. Work on `fastapi-service` and open a PR into `foundation-encoder`. Commit and push
  only when the user asks.
- Before every commit: `ruff check .`, `mypy`, `python -m pytest -q --cov=sat_change`, `python -m sat_change tables --check`.
- **No new model logic.** The service only calls `sat_change.detect` and `sat_change.models.checkpoint`. If something
  needs fixing in scoring, fix it there, so the dashboard and the API stay identical.
- Keep it small. One module, a handful of short functions, no database, no queue, no background jobs, no auth framework.
  If a function needs more than about 25 lines or a nested branch, split or simplify it.
- Steps marked **[USER]** need the user's own accounts. Prepare everything, then stop and say what they must do.

## 1. Goal

Put the trained change head behind a small HTTP service so that something other than the Streamlit dashboard can use it
(a script, a notebook, a separate web page), and so it can be deployed as a plain container. It must run on an ordinary
machine: CPU only, about 4 GB of memory, one request at a time. It is a portfolio project, so a public deployment
must be protected from misuse (section 3, D10 and D12).

Non-goals: accuracy changes, GPU serving, batch jobs, authentication systems, user accounts, storing uploads or results,
a new frontend, serving the old self-supervised checkpoints.

## 2. What it costs to run (measured)

Measured on this workspace: 2 CPU cores, 7 GB RAM, the released head, random 13-band input. Time includes both dates.
The first call also includes loading the model (about 0.5 GB resident before any scene is scored).

| Scene | Mode | Time | Peak memory |
| --- | --- | ---: | ---: |
| 512 x 512 (0.26 Mpx) | whole scene | 1.9 s | 0.8 GB |
| 1024 x 1024 (1 Mpx) | whole scene | 4.3 s | 1.8 GB |
| 1408 x 1408 (2 Mpx) | whole scene | 8.8 s | 2.9 GB |
| 2048 x 2048 (4 Mpx) | tiled, 512 px tiles | 22.4 s | 1.75 GB |

Whole-scene memory grows with the number of pixels, so the pixel limit is what decides which machines can run it. The
OSCD scenes range from 0.09 to 1.26 Mpx, with a median of 0.34 Mpx. Tiled scoring (used above 2 Mpx by `detect`) keeps memory flat but is not the way
the head was fitted, so it is a fallback, not the default.

## 3. Decisions

| # | Decision | Why |
| --- | --- | --- |
| D1 | One module, `src/sat_change/api.py`, in the interface layer next to `dashboard.py` and `detect.py` | It is a thin layer over `detect.py`. `tests/test_layout.py` lists interface modules, so add `api` there |
| D2 | Pixel limit, default 2 000 000 (`SAT_MAX_PIXELS`) | Decided with the user: target hosts with more memory. About 2.9 GB peak, so plan for a 4 GB host. Every OSCD scene fits. A smaller host can lower the limit (1 000 000 needs about 1.8 GB) |
| D3 | One scoring at a time. A second request while one runs gets HTTP 503 "busy" | Bounds memory to one scene and needs only a non-blocking lock. No queue |
| D4 | The model loads once at startup from `SAT_CHECKPOINT` | Per-request loading would add seconds and memory. Startup fails fast with a clear message if the file is missing |
| D5 | Uploads go to a temporary file, are scored by `detect.run_detection`, and are deleted | Reuses the code path and the file readers the dashboard uses (`.npy` and GeoTIFF). Nothing is kept |
| D6 | Output is selected by `?output=summary` (default, JSON), `?output=mask` (PNG, 0 or 255) or `?output=score` (the raw change-probability map as a float32 `.npy`) | Decided with the user. Each output is one short branch on the same result |
| D7 | Settings come from environment variables read once into one small dataclass | Same image runs anywhere. No config files |
| D8 | CPU-only PyTorch, and a separate small `Dockerfile.api` without Streamlit and Plotly | Keeps the image as small as the dependencies allow. Record the built size in this file |
| D9 | Encoder weights are baked into the image at build time (fetched and hash-checked once) | Startup needs no network, and the pinned SHA-256 is verified at build |
| D10 | API key in the `X-API-Key` header, from `SAT_API_KEYS` (one or more keys, comma separated). If the variable is unset the service runs open, for local use. `/detect` and `/model` need a key when it is set, `/health` stays open. Keys are compared with `hmac.compare_digest` | Decided with the user: the deployed service must not be open to the public. Several keys let the user give a reviewer their own key and revoke it later. Never log a key |
| D12 | A small in-memory rate limit per key (default 20 requests a minute, `SAT_RATE_PER_MINUTE`), HTTP 429 beyond it | Stops a leaked key from being hammered. One dictionary of recent timestamps, no external store. It resets on restart, which is acceptable for a single process |
| D11 | CORS closed by default. `SAT_CORS_ORIGINS` (comma separated) opens it | Only needed if a browser frontend such as one hosted on Vercel calls the API |

## 4. Interface

| Method and path | What it does | Errors |
| --- | --- | --- |
| `GET /health` | `{"status": "ok"}` once the model is loaded | none |
| `GET /model` | Checkpoint SHA-256, default threshold, band order, pixel limit, encoder weights licence and credit, release metadata | none |
| `POST /detect` | Multipart fields `before` and `after` (files), optional form field `threshold` (0 to 1) and query `output`. Returns the summary (`threshold`, `changed_fraction`, `height`, `width`), the mask PNG or the score `.npy` | 401 missing or wrong key, 413 file or scene too large, 422 invalid input (wrong band count, shape mismatch, unreadable file, bad threshold), 429 rate limit, 503 busy |

Errors are JSON `{"detail": "<plain sentence>"}`. `ValueError` raised by `detect` maps to 422 with its message. Anything
else is logged and returned as a generic 500, with no stack trace in the response. FastAPI's `/docs` page documents the rest
for free.

## 5. Code shape

```text
src/sat_change/api.py        the app, about 120 lines
tests/test_api.py            TestClient tests, random-weight head, no downloads
Dockerfile.api               CPU-only service image
```

Sketch of the functions, each short and single-purpose:

- `Settings` (frozen dataclass) and `load_settings()`: checkpoint path, pixel limit, max upload bytes, keys, rate limit,
  CORS origins, thread count.
- `lifespan(app)`: load the model with `load_detector`, hash the checkpoint file, read its release metadata, store them
  on `app.state`.
- `save_upload(upload, limit)`: stream an upload to a temporary file in chunks and stop at the byte limit (413). Used as a
  context manager, as `uploaded_as_file` is in the dashboard.
- `check_size(detection_inputs)`: reject scenes above the pixel limit before scoring (413).
- `detect_endpoint(...)`: take the lock without waiting, save both files, call `run_detection`, build the response.
- `require_key(request)`: a FastAPI dependency that checks `X-API-Key` and applies the rate limit. Used by `/detect` and `/model`.
- `health`, `model_info`: a few lines each.

No class hierarchy, no dependency-injection framework beyond FastAPI's own, no global mutable state outside
`app.state`. Everything that is not HTTP lives in `detect.py` already.

## 6. Dependencies

Add one extra to `pyproject.toml`:

```toml
api = ["fastapi>=0.110", "uvicorn>=0.29", "python-multipart>=0.0.9", "pillow>=10"]
```

`httpx` is needed by FastAPI's `TestClient`, so add it to the `test` extra. Pillow writes the mask PNG. The service image
installs `.[geo,api]` (rasterio for GeoTIFF input). Run `uvicorn` with one worker: more workers would each load the model.

Keep the import `fastapi` out of every other module, so the CLI, dashboard and tests that do not need it do not require it.
The API tests must skip cleanly with `pytest.importorskip("fastapi")` if it is not installed.

## 7. Steps

### Step 0: branch and baseline
- [x] Create `fastapi-service` from `foundation-encoder`. Run the gate (ruff, mypy, pytest, tables check) and record the
      test count and coverage before changing anything.
- [x] Add the `api` extra and `httpx` to the `test` extra. Install into a fresh virtual environment.

### Step 1: the module
- [x] Write `api.py` as in section 5. Add `"api"` to the interface set in `tests/test_layout.py`.
- [x] Run it by hand against `outputs/release/head_ssl4eo_seed44.pt` (local, untracked) with a pair of OSCD scenes:
      `SAT_CHECKPOINT=... python -m uvicorn --factory sat_change.api:create_app`, then `curl` all three endpoints. Check the summary against
      `python -m sat_change dashboard` on the same pair: the threshold and changed fraction must match.

### Step 2: tests
Use the same random-weight head checkpoint the tests in `tests/test_detect.py` build, so nothing is downloaded.
- [x] `/health` and `/model` return the expected fields and the checkpoint hash.
- [x] `/detect` happy path, both outputs. The PNG decodes to the scene's shape, with only values 0 and 255.
- [x] A custom `threshold` changes the mask. A threshold outside 0 to 1 gives 422.
- [x] Wrong band count, mismatched shapes and a garbage file give 422 with a readable message.
- [x] A scene above the pixel limit gives 413. An upload above the byte limit gives 413 and leaves no temporary file.
- [x] While one scoring runs, a second request gets 503 (hold the lock in the test; do not rely on timing).
- [x] With `SAT_API_KEYS` set: no key or a wrong key gets 401 on `/detect` and `/model`, a listed key works, `/health` stays
      open, and with two keys each works. Without the variable the service is open.
- [x] The rate limit returns 429 after the configured number of requests, and a different key has its own count.
- [x] `?output=score` returns a float32 array of the scene's shape with values between 0 and 1.
- [x] A missing checkpoint makes startup fail with a clear message.

### Step 3: container
- [x] `Dockerfile.api`: CPU-only torch, `pip install -e ".[geo,api]"`, fetch and hash-check the encoder weights at build
      (`sat_change.models.pretrained.fetch_weights`), copy no checkpoint into the image (it is mounted or downloaded
      from the Release), run `uvicorn` with one worker, healthcheck on `/health`.
- [x] Add a build step for it to the existing `docker` job in `.github/workflows/ci.yml`. The Docker daemon is not
      available in some sessions, so CI is the first check. Record the image size here when it is known.
- [x] Document the `docker run` line (mount the checkpoint, set `SAT_CHECKPOINT`, publish port 8000).

### Step 4: docs
- [x] README: a short "API" section with the three endpoints, the environment variables, the pixel limit and a `curl`
      example. Link this plan. Update the project layout and the test count.
- [x] Keep `FOUNDATION_PLAN.md` as it is. Add a one-line pointer from it to this file only if the user asks.

### Step 5: **[USER]** deploy (later, separate decision)
- [ ] The user picks the host (Cloud Run, Fly.io or a Hugging Face Space). Prepare the exact commands, the memory and CPU
      settings (at least 2 GB for the default limit) and a note that scale-to-zero means a cold start of several seconds.
      Do not deploy without the user.
- [ ] Set `SAT_API_KEYS` as a secret on the host, never in the repository or the image. If a browser frontend will call
      it, set `SAT_CORS_ORIGINS`. A key placed in frontend code is visible to every visitor, so a public frontend needs a
      server-side proxy or a demo key with a low rate limit. Decide this with the user.
- [ ] Unpublish the old GitHub Pages site (the user's step, noted in the earlier session).

## 8. Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `SAT_CHECKPOINT` | none (required) | Path to a head `.pt` file written by `export-head` |
| `SAT_MAX_PIXELS` | 2000000 | Largest scene in pixels. About 2.9 GB peak memory at the default, 1.8 GB at 1 000 000 |
| `SAT_MAX_UPLOAD_MB` | 150 | Largest single upload |
| `SAT_THREADS` | torch default | Passed to `torch.set_num_threads`, to leave cores free on a shared machine |
| `SAT_API_KEYS` | unset | Comma-separated keys. If set, `/detect` and `/model` need one in `X-API-Key` |
| `SAT_RATE_PER_MINUTE` | 20 | Requests a minute allowed per key |
| `SAT_CORS_ORIGINS` | unset | Comma-separated allowed origins |

## 9. Risks and open points

- **Memory on small hosts.** The default limit assumes a host with about 4 GB. A free tier with 512 MB cannot run the
  model at all (the loaded model alone is about 0.5 GB). Say so in the README rather than hiding it.
- **Model load time.** Startup takes a few seconds, so the health check must allow for it.
- **Tiled scoring differs from how the head was fitted.** The default limit keeps typical scenes on the whole-scene path.
  Raising `SAT_MAX_PIXELS` above 2 000 000 moves scenes onto the tiled path; document that in the README.
- **Input data type.** The head expects Sentinel-2 L1C digital numbers over 13 bands. The service cannot tell L2A from L1C,
  so the README must say which it expects. `fetch-sentinel2` output (4 L2A bands) is not usable.
- **Released weights.** The service needs the head file from the GitHub Release (a **[USER]** step still open from the
  foundation plan). Until then it only runs against a locally produced checkpoint.
- **Abuse of a public endpoint.** The keys, rate limit, single lock and size limits reduce it. A leaked key still lets
  someone use the CPU up to the limit, so keys must be revocable (change the secret and restart) and the host should have
  a spending cap or a free tier that cannot bill.
- **Cold starts on scale-to-zero hosts.** The first request after idle time pays the model-load time.

## 10. Phase 2 (optional): a database

Not part of Steps 0 to 5. Do it only after the service above works, on its own branch and PR, and only if the user
confirms the scope. The reason to add it is that it makes the service *stateful* in useful ways, not that a backend
should have one.

**What it would give:**

- **A run history.** Each request is recorded: id, time, key label (never the key), scene size, threshold, changed
  fraction, model SHA-256, duration, status. `GET /runs` and `GET /runs/{id}` then make results traceable to the exact
  weights that produced them.
- **Usage limits that survive restarts,** replacing the in-memory rate limit with per-key counts.
- **Asynchronous jobs.** `POST /jobs` returns an id at once and the work runs in the background, with
  `GET /jobs/{id}` to poll. This is the one change that makes a database necessary rather than decorative, and it matters
  for scenes that take 10 seconds or more.
- **Optionally** the mask and score files, on disk, referenced from the table, with a retention limit.

**What it would cost:**

- More code to maintain: tables, migrations, session handling, and tests for each.
- State: the service is no longer a pure function of its inputs. Hosts with an ephemeral disk (Cloud Run, Hugging Face
  Spaces on the free tier) lose a SQLite file on restart unless a volume is attached. A hosted Postgres (a free tier from
  Neon or Supabase) fixes that but adds an account and a network dependency.
- Privacy and abuse surface: never store the uploaded images, cap the number of rows and the stored bytes, and delete
  old rows.

**Suggested design if confirmed:** SQLAlchemy 2 with SQLite for local use and the same models on Postgres for a deployment
(one `DATABASE_URL` variable), one table to start (`runs`), plain SQL migrations kept in the repository, a repository
module `src/sat_change/store.py` so `api.py` does not talk SQL directly, and the layout test updated for it. Background work
by FastAPI's own `BackgroundTasks` with a single worker, not a queue or Celery. Keep the one-scoring-at-a-time lock.

**Open questions for the user** (answer before starting Phase 2):

1. Should results be kept at all, or only metadata about runs?
2. Is async jobs wanted, or is history alone enough?
3. SQLite with a mounted volume, or a hosted Postgres?

## 11. Decision log

- 2026-12-23 (build): deviations from the sketch above, each for a reason found while building.
  - Run with `python -m uvicorn --factory sat_change.api:create_app`, not `sat_change.api:app`: a module-level app would
    need the checkpoint at import time and would make every import of the module (tests, tools) fail without one.
  - Key check, rate limit and body-size check are one middleware (`guard`), not a dependency. FastAPI reads a request's
    body before it resolves dependencies, so a dependency would let a stranger upload 150 MB before getting a 401. A
    `APIKeyHeader` dependency is kept only so `/docs` shows a key box. `/health`, `/docs` and `/openapi.json` stay open.
  - Added `data.io.image_shape(path)`, which reads an image's size from its header, so the pixel limit is checked
    before the scene is loaded. It is tested in `tests/test_io.py`.
  - Release credits are returned from the checkpoint's own `release` entry, so `/model` needs no extra constants.
- 2026-12-23 (verified): the service run on the released head against a development scene (beihai, 0.7 Mpx) returned the
  same threshold, changed fraction, mask and score (maximum difference 0.0) as calling `run_detection` directly. A request
  without a key got 401. The server's memory was about 0.7 GB after three scenes. 21 new tests, 141 in total, 67% coverage.
- 2026-12-23 (open): the Docker image size is not recorded because no Docker daemon was available in this session. CI builds
  both images, and the size should be copied here from the first CI log or a local build.
- 2026-12-23: the user chose to add the raw score output (D6), require API keys for a public deployment (D10, D12) and to
  target hosts with more memory (D2). A database is proposed as Phase 2 and is not yet confirmed.
