# vllm-2080ti-definitive

A standalone container image for the **vLLM 2080 Ti Definitive Edition** (SM75)
runtime on dual RTX 2080 Ti 22 GB. One container, one job: it contains only the
inference runtime and serves vLLM's OpenAI-compatible API directly on a fixed
port. No model-swapping proxy and no llama.cpp are bundled.

## Security boundary

This public repository and its GHCR image contain only generic code and
placeholders. Do not commit real hostnames, IP addresses, domains, production
stack files, credentials, `.env` files, topology documents, or model weights.
Model weights and runtime caches are mounted at run time.

## How the image is built

Since upstream v0.3.x the SM75 runtime is built inside a container: the
upstream release ships `docker/sm75/Dockerfile` and `build.sh`, which apply the
SM75 patches and compile the runtime on top of the official vLLM image. This
repository does not compile anything itself. The GitHub Actions workflow
(`.github/workflows/image.yml`) checks out the latest stable release of
[weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive),
runs its `build.sh` on a GitHub-hosted runner, and pushes the result to GHCR.
No build happens on a homelab host.

## What is in the image

Upstream's own image for the tag: the patched vLLM runtime (vLLM 0.34.0, CUDA
13.0 on the v0.3.7 line), including the Muse-Glimmer SM75 kernels. The image
entrypoint is upstream's `vllm serve`. The host-side launcher (`launcher.sh`,
`profiles/`, `tools/`) is **not** in the image; check out the same tag on the
host and run `./launcher.sh` with `VLLM_DOCKER_IMAGE` pointing at this image.

## When the image is rebuilt

| Trigger | Effect |
|---|---|
| Daily schedule (`23 0 * * *`) | Resolves the latest stable upstream release; builds only if it differs from `.github/vllm-ref` |
| Push to `main` touching the workflow | Builds the latest stable release |
| `workflow_dispatch` | Builds, optionally with an explicit `vllm_ref` |
| Pull request | No build |

Each successful build pushes `:<upstream-tag>` and `:sha-<commit>`, then records
the tag in `.github/vllm-ref`. `:latest` is **not** moved by this workflow: it
still points at the 0.2.x image until the 0.3.x service wrapper (entrypoint,
Swarm stack, gateway) has been validated on the target hardware. The old
self-compiled Dockerfile and entrypoint remain in the repository only as the
0.2.x fallback and are not used by the workflow.

## Usage

Pull the immutable tag and point the host-side launcher at it:

```bash
image="ghcr.io/zlwu/vllm-2080ti-definitive:$(head -1 .github/vllm-ref)"
docker pull "$image"
VLLM_DOCKER_IMAGE="$image" ./launcher.sh \
  --profile 2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 --mode fast --port 8090
```

See the upstream non-interactive launch guide for all launcher options.

## Attribution and license

## Attribution and license

This image packages and redistributes the work of others:

* [vLLM](https://github.com/vllm-project/vllm) — Apache-2.0.
* [vLLM 2080 Ti Definitive Edition](https://github.com/weicj/vLLM-2080Ti-Definitive)
  by [github.com/weicj](https://github.com/weicj) — the SM75 fork, launcher,
  profiles and validation evidence this image builds.
* [FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75) — SM70/SM75
  Gated-DeltaNet prefill backend.

Everything here is licensed under Apache-2.0; see [LICENSE](LICENSE). This
repository is an independent packaging project, not affiliated with or endorsed
by the upstream authors. Route parameters, performance figures and support
statements belong to the upstream project — consult its documentation for the
authoritative list of validated profiles.
