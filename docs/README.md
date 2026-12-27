# karspark docs

Start with the row for what you're doing.

## Using karspark (other projects, their agents)

| doc | read it when |
|---|---|
| [agents.md](agents.md) | **you are an agent calling karspark**: the rules for getting results fast, what each mode does to your request, costs, patterns, error handling, a snippet for your project's CLAUDE.md |
| [integrating.md](integrating.md) | wiring a project in: keys, tiers, priorities, text, jobs, inputs, collecting results, do/don't |
| [mcp.md](mcp.md) | connecting Claude Code or opencode to the `karspark` MCP server; every tool and resource |
| [ACE-Step XL Base](../recipes/acestep-v15-xl-base/README.md) · [ACE Music v1 Flash](../recipes/ace-music-v1-flash/README.md) | choose a music model, supply an optional ABC score for Flash and keep the WAV with its generation settings |
| [transcription.md](transcription.md) | English, Telugu and Hindi ASR, mixed speech, raw output, checkpoints and accuracy limits |
| [IndicF5 pilot](../recipes/indicf5/README.md) | owner-only rank-32 adapter training and paired auditions |
| [Studio video](../recipes/rvm-mobilenetv3/README.md) | match a recorded person to studio lighting, adjust background scale and apply a colour grade |
| [speaker-similarity.md](speaker-similarity.md) | checking voice-clone takes against a reference voice: inputs, scores, thresholds, validation |
| [api.md](api.md) · [openapi.json](openapi.json) | the exact HTTP routes, parameters, job object and status codes |
| [../clients/python/README.md](../clients/python/README.md) | the Python SDK (`karspark_client`) |
| [clients/opencode.md](clients/opencode.md) | opencode as a coding client on the text alias |

## How karspark behaves

| doc | covers |
|---|---|
| [concepts.md](concepts.md) | the vocabulary (model, recipe, engine, mode, job, tier, slot, checkpoint) and how a request flows |
| [modes.md](modes.md) | content/text, five-minute text grace, idle hold, migration and deployment gate |
| [scheduler.md](scheduler.md) | shared media dispatch, bounded family batching, safe stop contracts, queue projections and atomic admission |
| [logging.md](logging.md) | what is recorded, for how long, and who can read it |
| [architecture.md](architecture.md) | why karspark-core exists and what it guarantees |

## Changing karspark (agents working in this repo)

| doc | covers |
|---|---|
| [../CLAUDE.md](../CLAUDE.md) | the rules for this repo and the box: read it first |
| [standard.md](standard.md) | [release procedure](standard.md#release-procedure), drift check, rollback, layout, recipes and model checklist |
| [Spark host maintenance](../host/README.md) | headless boot, MSI firmware, clock limits and model disk read-ahead |
| [lessons.md](lessons.md) | working recipes, traps and incidents. Read before adding a model or touching the box |
| [content-validation.md](content-validation.md) | release evidence: measured workloads, memory/thermal incidents, text transitions and limits |
| [transcription-validation.md](transcription-validation.md) | ASR sample scores, source provenance, lifecycle/memory checks and trial limits |
| [registry.md](registry.md) | what is on the box right now: modes, recipes, weights, images, ports, measured numbers |
| [DeepSeek V4.1 Flash](../recipes/deepseek-v4.1-flash/README.md) | Mia TensorFold candidate, pinned downloads and validation |
| [Historical Flash-Next recipe](../recipes/qwen3.8-flash/README.md) | Hibana NVFP4 with abliteration, context and concurrency benchmarks, and historical loop trials |
| [Mistral 5 Nano recipe](../recipes/mistral-5-nano/README.md) | Pinned Alzeo engine, 16 research slots, and Spark validation steps |
| `recipes/<model>/README.md` | one model: weights and revision, recipes, measurements |
| [plans/](plans/) | design notes for larger changes |
| [plans/layout-to-render.md](plans/layout-to-render.md) | proposed LTX 2.5 controlled-render trial using Blender playblasts |

## Keeping these current

A change that alters behaviour updates the docs that describe it **in the same commit**:

| you changed | update |
|---|---|
| release scripts or evidence | standard.md, registry.md, README.md, AGENTS.md, CLAUDE.md and affected recipe READMEs |
| a route, parameter or response | api.md, `scripts/export-openapi.sh` (regenerates openapi.json), integrating.md if callers see it, the SDK |
| an MCP tool or its defaults | mcp.md, the `INSTRUCTIONS` string in `core/karspark/mcp_server.py`, agents.md |
| modes, tiers, scheduler config | modes.md / scheduler.md / integrating.md (tier table), agents.md (mode table) |
| a model, recipe or image | registry.md, the recipe README, the model lists in integrating.md, mcp.md and agents.md |
| a measured number (load time, tok/s, job time) | registry.md, the recipe README, the cost table in agents.md |
| something that went wrong on the box | lessons.md |
