# The standard: how anything gets onto the Spark

Nothing lands on the box except through this repo. **One user-facing service exists: karspark-core** on
`:8080`. Every model, whether text, TTS or image, is an *engine* started from a recipe, and it is reached
only through core. See [architecture.md](architecture.md) for why.

## Release procedure

**The release source is published `main`. The single entry point is `scripts/deploy.sh`.**
A running candidate can match Git and pass every CPU check while still awaiting GPU measurements.
The [registry](registry.md) identifies the live candidate and the [validation report](content-validation.md)
records exactly which builds were measured.

| Need | Command from main | Effect on Spark |
|---|---|---|
| Compare now | `scripts/deploy.sh --check` | Read-only. Checks origin, live files, images, containers and the last successful verification record. Local edits are reported and excluded. |
| Test a commit against the existing service | `scripts/deploy.sh --verify` | Runs the full CPU suite and compares live with the local commit. No service changes or release record. Useful before publishing an existing build. |
| Establish a record for an already identical installation | `scripts/deploy.sh --record-current` | Repeats verification and writes only the record after a match. Cannot install code or change the memory gate. |
| Deploy a measured release | `scripts/deploy.sh --allow-restart` | Requires `content_memory_validated: true` and owner approval for a restart. |
| Install an unmeasured candidate for owner-approved validation | `scripts/deploy.sh --validate-content --allow-restart` | Requires the gate to be false. The record keeps the candidate status until measurements are committed and the approved release is deployed. |
| Change the cleanup helper or cron entry only | `scripts/deploy.sh --cleanup-only` | Requires the rest of the service to match. No restart. |

1. Check the current baseline before editing. Commit the implementation, tests, registry and applicable
   recipe and user docs together. Merge to `main`. Run `cd core && uv run --locked pytest` and
   publish with permission. The script rejects staged, unstaged and untracked changes, other branches
   and a mismatch with the actual `origin/main` tip for any installation or record update.
2. Ask before a restart, reload, mode switch or large download. Add `--allow-reload` only for an
   approved engine change. `--wait-idle` waits up to 30 minutes for idle content mode. Otherwise
   the script refuses a busy service. `--cutover` is only for the first migration from the old gateway.
3. Run the applicable command above. The default host is `spark`. Append `spark-lan` for the LAN.
   A private Git archive fixes the test, build and upload inputs to one commit. The script validates
   config, runs core tests, takes the Spark release lock and checks image identity. Core deployments
   build missing images first. CPU checks use the actual image IDs for graph and sampler validation,
   Fish, transcription, speaker similarity, studio video and the IndicF5 pilot. The IndicF5 check
   mounts its pinned base and vocoder configuration read-only for CPU tests. Test containers have no
   GPU or Docker socket. A separate image override is refused.
4. Before replacing live files the script verifies staged hashes and checks owner status for active
   jobs, queue, text streams, grace, pending switches and blocked engines. It compares the live
   recipe labels and hashes with the commit to predict adoption. Changed recipes can reload.
   After installation it checks systemd, health, engine readiness, actual image IDs, core code,
   host and mounted config, helpers and cron. **Success requires a matching live service.**
5. Run `scripts/deploy.sh --check` after deployment or any lost connection. It exits nonzero on drift
   or missing evidence. The atomic `~/core/release.json` records the full verified commit, UTC time,
   action, checks, file hashes, image IDs, build inputs and gate. A later docs-only commit may have
   identical inputs. The command prints both commits in that case. The record never contains credentials.
   `--record-current` identifies when a running service was verified, without claiming when it was built.
6. For rollback, revert the offending change on `main`, publish with permission and use the same
   procedure and approvals. On failure inspect the actual state before retrying. A failed deployment
   can leave changed files or a restarted service. The previous verification record stays in place
   until a matching installation passes its checks.

### Image identity

Bump `-rN` in the build list and service unit or recipe when build inputs change. Include dependent
images, for example both core and ComfyUI for a shared workflow change. Update
[`image_inputs.py`](../scripts/image_inputs.py) for new build contexts and inputs. The builder labels
new release images with a digest of their repo inputs. A cached tag must match. The six pre-existing
images in [legacy-images.json](../scripts/legacy-images.json) have no such label, so each is bound to
its observed Spark image ID and source digest. A missing or replaced legacy image needs a new
revision. Never edit a pin to silence a mismatch. `--force` is retired.

## Layout on the Spark (fixed)

```
~/
├── core/                     env (chmod 600), config/, release.json, deploy.lock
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

The [IndicF5 worker](../recipes/indicf5/README.md) writes locally trained safetensors only under
`~/models/audio/indicf5-adapters/<job-id>/`. Base weights stay read-only. No adapter, speaker audio or
private dataset manifest belongs in a build context or a Git commit.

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
- Recipe id: **`<model>:<recipe>`** (folder:file), e.g. `qwen3.8-27b:vllm`, `deepseek-v4.1-flash:tensorfold-mia`.
- Public model names are the recipe's `models:` list (e.g. `deepseek-v4.1-flash`, `flux2-dev`). `text` is reserved:
  it means DeepSeek V4.1 Flash in the text mode, with the same coding permission and grace as the explicit model.
- Containers: `ks-<model>-<recipe>`. Custom images: `karspark/<engine>[-<variant>]:<ver>`; bump `-rN` on
  any change. Existing release tags require a matching build fingerprint.

## A recipe

```yaml
kind: text | media
capabilities: [text]                 # or image, layers, video, upscale_image, upscale_video, speech, transcription, voice_lora,
                                     # remove_background, depth, inpaint
models: [qwen3.8-27b]                # public names it serves
served_name: qwen3.8-27b             # what the backend calls it (text)
port: 10030                          # fixed, 10001..10999, unique; bound on 127.0.0.1 only
memory_gib: 32                       # startup admission budget; counts toward the mode's 115 GiB
slots: 4                             # text requests or Fish lanes; media shares one GPU reservation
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
6. **Commit and publish** the recipe, registry, documentation, tests and build changes together.
7. **Deploy and verify** through the [release procedure](#release-procedure). Keep unmeasured content
   profiles behind the validation gate.
8. **Measure** through core with a key. Check `/v1/models`, one real job or request, memory and load
   time. Record the measured limits in the recipe README and registry. Commit verification evidence
   before promoting the candidate.

## Removing a model or recipe

Delete the recipe file and its mode references, deploy, delete the weights dir on the Spark if no other
recipe uses them, and mark the registry row `removed (date, reason)`.

## Experiments

Only in `~/scratch/<date>-<topic>/`. When one works, promote it through the checklist. When it doesn't,
delete the folder. Never run anything that holds the Docker socket (core, test configs) against the box
without proving read-only first that it won't touch live engines (see lessons.md).

The [Hibana trial](../recipes/qwen3.8-flash/README.md) can prepare local configurations for
review. Live trials follow the same published-commit procedure. The old `--config-root` option
and live bundle promotion and restoration are retired. Keep the outgoing recipe registered until
core has stopped its container. Restore a previous selection with a committed revert.

## Mode and content release rules

The configured presets are Kardata (default, Mistral 5 Nano), text (DeepSeek V4.1 Flash), and content (Fish + ComfyUI). Inactive recipes may be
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

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.
