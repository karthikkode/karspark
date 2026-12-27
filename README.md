# karspark

Defines everything that runs on our **DGX Spark** (`edgexpert-bd12`, GB10, 121 GiB unified memory).
If it isn't in this repo, it isn't supposed to be on the Spark.

## One service for every model

```
http://100.101.249.74:8080/v1     text APIs, /v1/jobs (images, speech, music, transcription, video, utilities), /v1/files
http://100.101.249.74:8080/mcp    the `karspark` MCP server (Streamable HTTP)
http://100.101.249.74:8080/ui     live dashboard: mode, engines, queue, jobs
Authorization: Bearer <project key>          (or x-api-key: <key> for Anthropic SDKs)
```

**karspark-core** owns the GPU. Projects call it as a black box: they submit work, and core decides what
is loaded, queues by priority and fair share, handles pauses and resumptions, and logs
every request. Start here: [docs/integrating.md](docs/integrating.md).

Each project gets its own key and tier (`scripts/karspark-keys create <project> <tier>`). Secrets stay
in the Spark's `~/core/env` or the calling project's secret store; never print or commit the owner's key.

The configured default is **kardata** with Mistral 5 Nano and 32 slots. **Text** loads DeepSeek V4.1 Flash,
and **content** runs Fish and ComfyUI with one shared media GPU slot. Core owns family batching and scheduling.
Authorised DeepSeek requests start a five-minute grace in content mode. After 30 idle minutes, content returns
to Kardata. An owner selects when to leave Kardata.
Atomic `POST /v1/jobs/batch`, MCP `submit_batch` and SDK `submit_batch` accept ready independent work.
See [modes](docs/modes.md) for the migration and combined-memory release gate.
English, Telugu–English and Hindi–English recorded-audio transcription uses Indic-Transcribe Core in content mode;
see [the guide](docs/transcription.md) and [sample results/limits](docs/transcription-validation.md).

The [IndicF5 pilot](recipes/indicf5/README.md) lets an owner train and compare a private rank-32 voice
adapter through content jobs. Deploy verifies the worker on CPU before a service change.

For instrumental music, use [ACE-Step](recipes/acestep-v15-xl-base/README.md) for a 10–30 second cue or
[ACE Music v1 Flash](recipes/ace-music-v1-flash/README.md) for a 10–60 second target with optional ABC notation.

Check the [current release and pending validation](docs/registry.md) with `scripts/deploy.sh --check`.
Only a clean checkout of published `main` can deploy. Follow the [release procedure](docs/standard.md#release-procedure).

## Docs

- [docs/integrating.md](docs/integrating.md): how another project uses karspark (keys, priorities, jobs, MCP)
- [docs/api.md](docs/api.md) · [docs/mcp.md](docs/mcp.md): the HTTP API and the MCP tools
- [docs/concepts.md](docs/concepts.md) · [docs/modes.md](docs/modes.md) · [docs/scheduler.md](docs/scheduler.md) · [docs/logging.md](docs/logging.md)
- [docs/architecture.md](docs/architecture.md): why karspark-core, and how it fits together
- [docs/standard.md](docs/standard.md): layout and the checklist for adding a model
- [docs/registry.md](docs/registry.md): recipes, engines and ports actually on the box
- [docs/lessons.md](docs/lessons.md): working recipes and GB10 traps

## Commands

```bash
scripts/status.sh                                         # summary (also printed on SSH login)
scripts/fetch-model.sh <hf-repo> <revision-sha> <kind>/<name>   # weights at a pinned revision
scripts/deploy.sh --check                                 # compare live, verified commit and origin/main
scripts/deploy.sh --verify                                # rerun CPU tests and audit live without installing
scripts/deploy.sh --help                                  # release actions and approval flags
scripts/karspark-keys list                                # API keys
(cd core && uv run pytest)                                # core's tests, no GPU
scripts/validate-comfy-graphs.sh                          # every ComfyUI graph through ComfyUI's validator, no GPU
```

## Access

`ssh spark` (Tailscale, works anywhere) · `ssh spark-lan` (`192.168.29.130`, at home) · `sudo` needs the password.

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.
