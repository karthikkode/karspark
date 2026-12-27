# Architecture: karspark-core, one service in front of every model (adopted 2026-10-23)

Replaces the llama-swap gateway (2026-10-22). The gateway loaded whatever the latest request named. It had
no queue, no priorities, no async jobs, no per-project keys and no request log, so mixed traffic thrashed
the GPU: a coding model can occupy most of the 121 GiB. karspark is now a **black box** that
other projects call without thinking about GPUs, loading or queues.

## What core owns

Core exposes HTTP text APIs, async jobs, atomic batch submission, files, MCP, status and an authenticated
project view. Tiered keys control priority, quotas and text access. Jobs/files live in SQLite and the
shared data directory; the request log has a separate database.

```
projects / agents → core :8080 → one scheduler → engine manager → loopback engines
                      │               │
                 jobs + files    one media GPU reservation
                      │               │
                   SQLite     content: Fish + ComfyUI
                              text: DeepSeek V4.1 Flash
                              kardata (default): Mistral 5 Nano
```

Agents plan with their own model and submit ready independent work. Core routes and groups jobs across
projects, retains one large ComfyUI family, and enforces bounded family affinity. Fish remains resident;
utilities also use the shared media reservation. Priority, aging, weighted dispatch fairness and safe
preemption remain service responsibilities. Queue projections use the same policy as dispatch.

Owner-authorised text starts one five-minute content grace, then checkpointable work pauses and Fish
drains before DeepSeek V4.1 Flash loads. Text holds while busy and for 30 idle minutes, then switches to queued
media or returns to Kardata. Content returns to Kardata after 30 idle minutes. All text models require an
owner or coding-authorised key. See [modes.md](modes.md) and [scheduler.md](scheduler.md).

Engines are detached Docker containers. Core adopts matching recipe hashes and reattaches surviving
media before new dispatch; changed recipes reload. Only labelled karspark containers are managed.
A worker connection failure retains the GPU reservation until the backend is confirmed stopped.
Transactions publish every new batch job and its retry manifest together. Text streams do not survive
core restarts; durable jobs and supported checkpoints do.

ComfyUI checkpoints sampling steps/stages/chunks. Fish completes short chunks and writes durable WAVs
and results; it cannot pause mid-chunk. Text-job continuation keeps partial output without claiming an
identical regenerated token sequence. Every request, job transition, mode switch and resource sample
remains logged. ACPI thermal limits and the host clock cap remain necessary.

## Why build it rather than configure something

| option | verdict |
|---|---|
| llama-swap (what we had) | Great swap-on-request proxy, but it has no queue, priorities, jobs, per-project keys or request log. A request for another model unloads the current one mid-work. |
| LiteLLM proxy | Virtual keys, budgets, logging, but it neither loads nor swaps local models or runs media jobs, and needs Postgres. |
| Ollama / LocalAI | Their own engine builds; we'd lose the custom vLLM images our Spark recipes need. |
| Dynamo / Triton / KServe | Multi-node, Kubernetes. Far too heavy for one box. |
| ComfyUI's own queue | FIFO only, and an interrupt throws work away. We keep ComfyUI as an engine and own the queue. |

## Limits to keep in mind

- Declared mode memory must fit 115 GiB of the whole 121 GiB. Combined content limits require
  recorded real GPU validation; see content-validation.md for measured inputs, incidents and limits.
- Switching to DeepSeek V4.1 Flash and back costs minutes. Family replacement and thermal cooling add delays.
- ETA is nullable when work, loading or text/thermal delay cannot be estimated; it is not an SLA.
- Coldcall/realtime, Qwen-27B planning and native-audio audit modes are inactive. Retained recipes are not
  callable until deliberately restored through config, validation and deployment.
- A core restart interrupts synchronous streams; changed engine recipes can reload models. Deploy through
  scripts/deploy.sh and obtain approval before restart/model-load testing under AGENTS.md.
