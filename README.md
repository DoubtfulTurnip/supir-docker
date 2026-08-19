# supir-docker

Docker build for [SUPIR](https://github.com/Fanghua-Yu/SUPIR) (Scaling Up to
Excellence: Practicing Model Scaling for Photo-Realistic Image Restoration
In the Wild), based on Matt's fork of the original project. See
`UPSTREAM_NOTES.md` for how this fork differs from upstream.

This repo is the single source of truth for building and running SUPIR as a
container. It supersedes the old `supir-docker-build` and
`supir-docker-runpod` repos.

## What's in here

- `/` (root) — the vendored SUPIR application source
- `Dockerfile` — builds an image with the app and Python dependencies only
- `docker/entrypoint.sh` — downloads model weights into a mounted volume at
  container start, then launches the Gradio webui
- `docker-compose.yml` — local run configuration
- `.github/workflows/build-push-ghcr.yml` — CI: builds, scans with Trivy,
  and pushes the image to GHCR on every merge to `main`

## Licence note

SUPIR's licence permits non-commercial use only, and treats the model
weights as the licensor's proprietary property. This repo does **not** bake
model weights into the built image: they're downloaded at container start
into a volume mount instead. The image published to
`ghcr.io/doubtfulturnip/supir-docker` is kept **private** for the same
reason. Keep it that way unless the licence terms change.

## Running locally

```bash
git clone https://github.com/DoubtfulTurnip/supir-docker.git
cd supir-docker
docker compose up -d
```

The webui will be available on port 3001 once model downloads finish (watch
`docker compose logs -f supir`). Models land in `./models`, which is
git-ignored and persists across container restarts.

## Pulling the built image

```bash
docker pull ghcr.io/doubtfulturnip/supir-docker:latest
```

Requires authenticating to GHCR with a token that has `read:packages`
access, since the image is private.

## Updating dependencies

Dependabot is configured for pip, GitHub Actions, and the base Docker image
(weekly). Review and merge its PRs; the GHCR build runs automatically on
merge to `main`.
