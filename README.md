# SUPIR Docker

Docker build for [SUPIR](https://github.com/Fanghua-Yu/SUPIR) (Scaling Up to
Excellence: Practicing Model Scaling for Photo-Realistic Image Restoration
In the Wild), based on Matt's fork of the original project. See
`UPSTREAM_NOTES.md` for how this fork differs from upstream.

This repo is the single source of truth for building and running SUPIR as a
container. It supersedes the old `supir-docker-build` and
`supir-docker-runpod` repos.

**Public source repository** · Container build · [CI workflow](.github/workflows/build-push-ghcr.yml) · [Licence](LICENSE)

## About this project

I maintain this container integration primarily for my own use, with substantial help from AI on the packaging and maintenance. The original SUPIR research and implementation are the work of the authors credited below. Feedback is welcome.

## Contents

- [About this project](#about-this-project)
- [What's in here](#whats-in-here)
- [Credits and licence](#credits-and-licence)
- [Running under WSL 2](#running-under-wsl-2)
- [Pulling the built image](#pulling-the-built-image)
- [Updating dependencies](#updating-dependencies)
- [Runtime options](#runtime-options)
- [Web UI notes](#web-ui-notes)

## What's in here

- `/` (root) — the vendored SUPIR application source
- `Dockerfile` — builds an image with the app and Python dependencies only
- `docker/entrypoint.sh` — downloads model weights into a mounted volume at
  container start, then launches the Gradio webui
- `docker-compose.yml` — local run configuration
- `.github/workflows/build-push-ghcr.yml` — CI: builds, scans with Trivy,
  and pushes the image to GHCR on every merge to `main`

## Credits and licence

The original [SUPIR project](https://github.com/Fanghua-Yu/SUPIR) and [research paper](https://arxiv.org/abs/2401.13627) are by Fanghua Yu, Jinjin Gu, Zheyuan Li, Jinfan Hu, Xiangtao Kong, Xintao Wang, Jingwen He, Yu Qiao and Chao Dong. Copyright and licence rights are held by SupPixel Pty Ltd as stated in the original [SUPIR Software License Agreement](LICENSE). This repository adds container packaging and deployment changes; see [upstream notes](UPSTREAM_NOTES.md).


SUPIR's licence permits non-commercial use only, and treats the model
weights as the licensor's proprietary property. This repo does **not** bake
model weights into the built image: they're downloaded at container start
into a volume mount instead. The built image does not include model weights. Source availability does
not establish access rights to the GHCR package or the proprietary model
components. Verify package access and comply with the upstream licence.

## Running under WSL 2

This image requires an NVIDIA GPU and a current Windows NVIDIA driver with
WSL CUDA support. Docker Desktop must have **Use the WSL 2 based engine** and
integration for your distribution enabled. Before downloading any models,
verify GPU passthrough from a WSL terminal:

```bash
docker run --rm --gpus all nvidia/cuda:13.0.2-base-ubuntu24.04 nvidia-smi
```

Clone the repository into the Linux filesystem (for example `~/src`), not
under `/mnt/c`; model metadata and container bind mounts are substantially
slower on Windows-mounted filesystems.

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/DoubtfulTurnip/supir-docker.git
cd supir-docker
docker compose up -d
```

The web UI will be available at <http://localhost:3001> once model downloads
finish (watch `docker compose logs -f supir`). It is bound to localhost by
default. Models land in `./models`, which is git-ignored and persists across
container recreation. Downloads are restricted to required files, pinned to
reviewed revisions, resumable, and only marked complete after validation.

For slow links, tune `HF_HUB_DOWNLOAD_TIMEOUT` and `HF_MAX_WORKERS` in a local
`.env` file. A Hugging Face token can be supplied as `HF_TOKEN`; never commit
that file. To use pre-populated models, set `SUPIR_SKIP_MODEL_DOWNLOAD=1`;
startup still validates every required file. See `.env.example` for the full
list of supported variables and their defaults.

If you keep a long-lived local checkout, `git pull` before reporting an env
var as "not working" — `docker-compose.yml` occasionally gains new variables
(most recently `HF_TOKEN`), and an older local copy will silently ignore
anything set in `.env` that it doesn't declare.

Allow substantial free space for the image and model volume. Do not remove
`./models` when recreating the container unless you intend to download the
weights again.

## Pulling the built image

```bash
docker pull ghcr.io/doubtfulturnip/supir-docker:latest
```

If the GHCR package requires authentication, use an authorised token with `read:packages`
access, since the image is private.

## Updating dependencies

Renovate is configured for pip, GitHub Actions, and the base Docker image
(weekly). Review and merge its PRs; the GHCR build runs automatically on
merge to `main`.


## Runtime options

Set these in `.env` (see `.env.example`):

| Variable | Default | Effect |
|---|---|---|
| `SUPIR_ATTENTION` | `xformers` | `sdpa` uses PyTorch built-in attention and does not need xformers. Outputs should match closely but have not been compared on every GPU. |
| `SUPIR_CACHE_CKPT` | `0` | `1` keeps both SUPIR checkpoints in host RAM after first load. `0` loads a checkpoint only when selected, which saves several GB of RAM. |
| `SUPIR_LLAVA_UNLOAD` | `0` | `1` frees LLaVA from VRAM after each caption and reloads it on the next one. Helps on smaller GPUs but makes captioning slower. |
| `SUPIR_QUEUE_MAX` | `8` | Maximum queued requests. Jobs run one at a time. |
| `SUPIR_MAX_MEGAPIXELS` | `0` | Rejects a job with a clear message if its output would exceed this size. `0` means no limit. |
| `SUPIR_HISTORY_MAX` | `200` | Saved results kept in `./history`; oldest are deleted first. `0` keeps everything. |
| `SUPIR_SIMPLE_MAX_SIDE` | `4096` | In the Simple tab, enlargement is reduced automatically so the longest side stays under this many pixels. |
| `SUPIR_AUTH` | empty | `user:password` enables a login on the web UI. Recommended if you expose the port beyond localhost. |

## Web UI notes

The app opens on a **Simple** tab: add a photo, choose how it should look and how big it should be, then press **Enhance my photo**. Everything else lives in the **Advanced** tab.

- **Run all steps** does Stage 1, then LLaVA captioning (skipped if you already typed a prompt), then Stage 2.
- Choosing **Quality** or **Fidelity** in Param Setting applies that preset and selects the matching model (v0-Q or v0-F). This overwrites the prompt and slider fields, as Reset Param does.
- The **Last run** box shows time, output size, the seed actually used and the model. Set the Seed slider to that value to repeat a result; negative values pick a random seed.
- If the GPU runs out of memory you get a message with suggestions instead of a stack trace.
