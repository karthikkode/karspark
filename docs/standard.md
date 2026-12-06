# The standard: how anything gets onto the Spark

Nothing lands on the box except through this repo. **One user-facing service exists: karspark-core** on
`:8080`. Every model, whether text, TTS or image, is an *engine* started from a recipe, and it is reached
only through core. See [architecture.md](architecture.md) for why.

## Layout on the Spark (fixed)

```
~/
├── core/                     env (pepper + owner key, chmod 600), config/ (recipes + config, copied by deploy)
├── data/                     karspark.db, logs.db, jobs/<id>/{in,out,ckpt}, files/  (core's state; root-owned)
├── models/<kind>/<name>/     weights only. kind = llm | image | video | audio | vision
├── engines/<engine>/         engine STATE only (caches, token maps), deployed from repo engines/<engine>/spark/
├── bin/                      Spark helpers from repo spark-bin/
└── scratch/                  the ONLY place for ad-hoc work. Disposable; nothing may depend on it
```

Nothing else goes in `~`: no loose files, no `*.bak`, no clones in the home root. `spark-status` flags
anything off-standard.

The Spark user crontab runs the repo's job artifact cleanup helper hourly. The normal deploy installs
the helper and its cron entry. Use `scripts/deploy.sh --cleanup-only spark` to update them while core
runs. See [retention](logging.md#retention).

**HARD RULE: model weights live only in `~/models/<kind>/<name>/`.** Never in a Hugging Face cache, a
Docker volume, an engine cache or `~/scratch`. Downloads use `--local-dir` with no persistent Xet chunk cache
(staging is cleaned on success). Every recipe mounts its weights from `${models}` and runs with
`HF_HUB_OFFLINE=1`, so an engine can never fetch a model into a cache. `python -m karspark.config` (run by
deploy) refuses recipes that break this, and `spark-status` flags any large file outside `~/models`.

**Everything runs in Docker**: core, every engine, downloads, benchmarks. Nothing (Python, CUDA libraries,
binaries) is installed on the host, so versions can never clash. Images are built from a Dockerfile in this
repo (`scripts/build-images.sh`, tagged `karspark/...`) or pulled by pinned digest. Core starts engines as
sibling containers through the host's Docker socket, so recipe paths are host paths (`${models}`,
`${engines}`, `${data}`). Core only ever touches containers labelled `karspark.recipe=<id>`.

## Layout in this repo

```
core/                 karspark-core: the package, tests, Dockerfile, karspark-core.service
config/               modes.yaml (engines loaded together), tiers.yaml (key tiers), scheduler.yaml
recipes/<model>/      README.md (weights repo + revision, recipe table, measurements) + one <recipe>.yaml per recipe
engines/<engine>/     README.md (pinned image digest / version) + Dockerfile for any custom image
spark-bin/            tools copied to ~/bin on deploy
host/                 the only host-level files (systemd units the owner installs with sudo; host/README.md)
scripts/              deploy.sh, build-images.sh, karspark-keys, fetch-model.sh, fetch-pth.sh, convert-weights.sh, status.sh, ...
docs/registry.md      what is deployed, measured numbers, status
```

## Names

- Model folder and weights dir: `<model>` in lowercase, e.g. `qwen3.8-27b`.
- Recipe id: **`<model>:<recipe>`** (folder:file), e.g. `qwen3.8-27b:vllm`, `qwen3.8-flash:vllm-salient`.
- Public model names are the recipe's `models:` list (e.g. `qwen3.8-flash`, `flux2-dev`). `text` is reserved:
  it means Flash-Next in the text mode, with the same coding permission and grace as the explicit model.
- Containers: `ks-<model>-<recipe>`. Custom images: `karspark/<engine>[-<variant>]:<ver>`; bump `-rN` on
  any change (builds skip existing tags).

## A recipe

```yaml
kind: text | media
capabilities: [text]                 # or image, layers, video, upscale_image, upscale_video, speech, transcription,
                                     # remove_background, depth, inpaint
models: [qwen3.8-27b]                # public names it serves
served_name: qwen3.8-27b             # what the backend calls it (text)
port: 10030                          # fixed, 10001..10999, unique; bound on 127.0.0.1 only
memory_gib: 32                       # startup admission budget; counts toward the mode's 115 GiB
slots: 4                             # concurrent text requests (= --max-num-seqs); media shares one GPU reservation
load_timeout_s: 1200
run: |                               # docker run args; core adds --name ks-..., -d, --init and its label
  --gpus all ... -p 127.0.0.1:${PORT}:8000 -v ${models}/llm/qwen3.8-27b-nvfp4:/model:ro -e HF_HUB_OFFLINE=1
  <image pinned by digest, or karspark/...> <args>
```

Validation (`python -m karspark.config`, run by deploy) enforces: loopback-only port, pinned image,
`HF_HUB_OFFLINE=1`, weights from `${models}`, no literal secrets, nothing from `~/scratch`, unique ports,
and every mode under 115 GiB.

## Adding a model: checklist

For tensor-only Hugging Face speech state dicts, convert-weights.sh supports
check hf_speech: torch.load(weights_only=True), safetensors with PT metadata,
then an offline AutoModelForSpeechSeq2Seq load before removing the original.

1. **Registry row** in `docs/registry.md` with status `planned` (what, why, expected memory).
2. **Weights:** `scripts/fetch-model.sh <hf-repo> <40-char-sha> <kind>/<name>`. Always pin the revision.
   A small `.pth` that is not on Hugging Face (e.g. an ESRGAN from a GitHub release): `scripts/fetch-pth.sh
   <url> <sha256> <kind>/<name>`. It pins by sha256, stores `.safetensors`, and records the source in `SOURCES`.
   A pickle or TorchScript file on Hugging Face: fetch it with `fetch-model.sh`, then `scripts/convert-weights.sh
   <kind>/<name>/<file> <out>.safetensors <check>` turns it into `.safetensors` (no code runs), checks it loads,
   and deletes the original.
3. **Engine:** if the recipe needs an image we don't have, add `engines/<engine>/README.md` with the
   **digest**, or a Dockerfile for a custom build. Pull or build it on the Spark. Never `docker commit`.
4. **Recipe:** `recipes/<model>/<recipe>.yaml` plus the README table row. Media models also need graphs in
   `engines/comfyui/adapter/workflows.py` (checked with `scripts/validate-comfy-graphs.sh`).
5. **Mode:** add the recipe to a mode in `config/modes.yaml`. A mode's engines run together, so they must
   fit in memory together.
6. **Deploy:** `scripts/deploy.sh`. It validates, builds images, copies the config and restarts core. Running engines
   are adopted, not reloaded, unless their recipe changed (core compares a recipe hash label).
7. **Verify** through core with a key: `/v1/models`, one real request or job, then measure memory and load
   time (`/v1/status`, `engine_events`), and write them in the recipe README and registry.
8. **Commit** recipe + registry together.

## Removing a model or recipe

Delete the recipe file and its mode references, deploy, delete the weights dir on the Spark if no other
recipe uses them, and mark the registry row `removed (date, reason)`.

## Experiments

Only in `~/scratch/<date>-<topic>/`. When one works, promote it through the checklist. When it doesn't,
delete the folder. Never run anything that holds the Docker socket (core, test configs) against the box
without proving read-only first that it won't touch live engines (see lessons.md).

The Flash-Next [Hibana trial](../recipes/qwen3.8-flash/README.md) stages a baseline and one config per
trial from the repo and deploys them through `scripts/deploy.sh --config-root`. Each trial selects its
candidate in the existing `text` mode and keeps the other recipes registered so core can stop their
containers during transitions. The runner verifies and restores the baseline config and prior mode.
For an approved promotion, the runner can retain the tested release config after the validation
command succeeds, then return to the previous active mode.

## Two-mode content release

The active presets are content (Fish + ComfyUI, default) and text (Flash-Next). Inactive recipes may be
retained for history, but are not callable. Multiple media engines are allowed when routing is unambiguous
and their declared budgets fit; `pause: checkpoint|finish` describes their safe stop contract and
`family_cache: true` identifies ComfyUI's cache API. The 60/50 GiB content budgets require recorded
co-resident measurements before normal service use; passing the 115 GiB declaration check is not proof
of memory safety. Do not silently reduce budgets to pass validation. Document measured results and input
limits in registry and recipe READMEs. See modes.md and scheduler.md for admission and rollout rules.

Fresh Fish work also requires `memory_gib` of whole-box available memory after core confirms idle
ComfyUI cache eviction (up to 60 seconds). This preflight runs inside the shared media reservation,
before synthesis. A pause/cancel during preparation withdraws the run; commands racing backend
admission are delivered to the accepted run. An acknowledgement of “not running” is not stop confirmation.
Deploy runs the core tests, CPU graph/sampler checks and Fish lifecycle checks against the built image
without mounting a Docker socket or loading a GPU model. Live release evidence belongs in
[content-validation.md](content-validation.md) and its linked machine-readable record.

Gated downloads use `HF_TOKEN` from `~/core/env` (legacy token files are read only as fallback);
the downloader passes it through the process environment, never a literal argument or extra secret
file. Successful downloads record `HF_REVISION` beside their weights. The ASR image build checks that
marker before copying the pinned, inspected implementation and notices. Transcription adds an
on-demand worker to the existing content recipe, not an extra mode or public service. Its separate
`transcription_validated` gate and measured limits are documented in [transcription.md](transcription.md).
Maya 2 Native also uses an on-demand worker in that recipe. Its reference audio stays in the job
directory, and the worker exits before core publishes the terminal state. See the
[Maya recipe](../recipes/maya2-native/README.md).
