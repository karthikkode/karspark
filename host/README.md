# host/: the only files installed on the Spark outside Docker

Agents provide the commands and the owner applies privileged host settings with sudo. Core and its engines follow the
[deployment standard](../docs/standard.md). Run the SSH commands below from the repo workstation.

| file | what | installed |
|---|---|---|
| `gb10-clock-cap.service` | `nvidia-smi -lgc 300,2200` at boot: GPU clock capped at 2200 MHz (stock 2418) | **installed** 2026-10-24 06:13 (SM clock 2190 MHz, was 2400) |
| [gb10-read-ahead](gb10-read-ahead) | Inspect the model disk or temporarily trial 8192 KiB read-ahead | On demand during a load-time comparison |

## gb10-clock-cap.service

Why: the box hard-powered-off twice in 34 hours (2026-10-23 16:05, 2026-10-24 01:49), the second time on
clip 16 of an LTX video run. It left no log: no panic, no Xid and no thermal warning. The 1 s telemetry's
last row read GPU 82 C, 70 W and 96 % util, with the hottest ACPI zone at 93 C (peak that night 97.5 C).
That matches the known GB10 failure under sustained full load. The community fix is this clock cap, which
cuts peak power and the time spent at or above 95 C. It costs about 5 % on LLM decode and 6-9 % on video.
It is a workaround: core also holds media until the box cools (`config/scheduler.yaml` `thermal`).

```bash
scp host/gb10-clock-cap.service spark:/tmp/
ssh -t spark 'sudo install -m 644 /tmp/gb10-clock-cap.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now gb10-clock-cap && rm /tmp/gb10-clock-cap.service'
ssh spark 'nvidia-smi -q -d CLOCK | grep -A2 -i "clocks event\|locked"; nvidia-smi --query-gpu=clocks.max.sm,clocks.sm --format=csv'
```

Revert: `ssh -t spark 'sudo systemctl disable --now gb10-clock-cap'` (ExecStop restores the stock clocks).
If it powers off again with the cap, step down to 2100, then 2000, and open an NVIDIA/MSI support case with
the journal of the previous boot (`journalctl -b -1`) and core's `resource_samples` from `~/data/logs.db`.

## Headless boot on edgexpert-bd12

On December 10, 2026, the owner selected headless boot. The initial audit found `graphical.target`,
a GDM greeter on the local seat, and an inactive GPU display. SSH, Tailscale, NetworkManager and Docker
were active. Core's user unit was enabled with `Linger=yes`, so it can start without a desktop login.
Set the default for the next boot with the owner's sudo password. This command leaves the current
session running.

```bash
ssh -t spark 'sudo systemctl set-default multi-user.target && systemctl get-default'
```

After the next approved restart, verify that the multi-user target and core are active and that the
core health response contains `"ok":true`. To restore
graphical login on a future boot, run `ssh -t spark 'sudo systemctl set-default graphical.target'`.

```bash
ssh spark 'systemctl is-active multi-user.target && test "$(systemctl show graphical.target -p ActiveState --value)" = inactive && systemctl --user is-active karspark-core && curl -fsS http://127.0.0.1:8080/health'
```

UEFI separately reserves display memory. After updating the MSI firmware, look under **Advanced →
Advanced Menu → Platform Configuration → Display Reserved Memory**. Record the original value and
select **Auto** for this host. With no monitor connected at boot, Auto reserves 0.5 GB. Moving from
2 GB would recover 1.5 GB. The installed firmware did not expose the display reservation status EFI
variable during the audit. Confirm the setting in UEFI and compare `grep '^MemTotal:' /proc/meminfo`
across boots (127598808 kB at audit). Restore the original value in the same menu if needed. [MSI OTA 2610 guide](https://www.msi.com/blog/msi-edgexpert-gets-nvidia-dgx-os-ota-2610-a-new-linux-kernel-smarter-memory-and-a-full-firmware-refresh)

## MSI firmware maintenance

This is an **MSI EdgeXpert MS-C931**. Its OS already reported DGX OS 7.6.0, kernel
`7.0.0-1019-nvidia` and NVIDIA driver `580.178.04`. On December 10 its cached LVFS catalog offered
three MSI updates with signed payloads, all marked high urgency and requiring AC power and a reboot.

| Component | Installed | Offered | Download |
|---|---:|---:|---:|
| Embedded controller | 10800 | 11000 | 0.52 MB |
| SoC firmware | 10900 | 11100 | 30.4 MB |
| USB-C power delivery | 522 | 525 | 1.05 MB |

Use the existing DGX Dashboard **Firmware and BSP** update workflow during an approved maintenance
window. For SSH maintenance, the following queries list the cached offers and current core workload.
Wait for running jobs, streams, queues and mode transitions to clear, then coordinate clients so new
work will wait until after the reboot.

```bash
ssh spark 'fwupdmgr get-updates --no-metadata-check --no-unreported-check'
ssh spark '"$HOME/bin/spark-status" --brief'
```

To stage the three audited versions over SSH, use these owner commands on AC power. The GUIDs select
the MSI components independently. Each command suppresses the restart prompt. If a command reports an
error or SSH drops, inspect `fwupdmgr get-history` and the device state before continuing. Reboot only
in the agreed window with someone able to reach the machine.

```bash
ssh -t spark 'sudo fwupdmgr --no-reboot-check install e6c43bc0-723f-4d54-8ba6-448a96fc27db 11000'
ssh -t spark 'sudo fwupdmgr --no-reboot-check install 632db1a2-f5c9-40ec-b700-ebcff320e2a2 11100'
ssh -t spark 'sudo fwupdmgr --no-reboot-check install fff25056-e175-45e2-bb1b-23de59689cff 525'
```

When the owner approves the restart and the box is idle, run `ssh -t spark 'sudo systemctl reboot'`.
Allow any firmware-managed restarts to finish on AC. After SSH returns, check the installed versions
with `ssh spark 'fwupdmgr get-devices && fwupdmgr get-history'`, confirm the GPU cap with
`ssh spark 'systemctl is-active gb10-clock-cap && journalctl -b -u gb10-clock-cap --no-pager'`,
and verify core health above. MSI documents thermal and fan-control updates. NVIDIA attributes a
headless low-idle fan fix to its October Founders Edition release. Keep the vents clear and retain
firmware fan control and core's thermal guard. [MSI release](https://www.msi.com/blog/msi-edgexpert-gets-nvidia-dgx-os-ota-2610-a-new-linux-kernel-smarter-memory-and-a-full-firmware-refresh) · [NVIDIA release notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html)

## CPU and storage trials

**CPU clocks.** The ten Cortex-X925 cores (5–9 and 15–19) each had a 3900 MHz policy maximum.
The other ten cores already had a 2808 MHz ceiling. For a thermal comparison on this machine,
check the starting values first. If they match the recorded baseline, run the trial, then restore
3900 MHz using the last command. Compare the same workload's wall time and hottest ACPI zone at each
setting. The throughput and temperature changes in the cheat sheet were measured elsewhere.

```bash
ssh spark 'for n in {5..9} {15..19}; do cat /sys/devices/system/cpu/cpufreq/policy$n/scaling_max_freq; done'
ssh -t spark 'sudo cpupower -c 5-9,15-19 frequency-set --max 3000MHz'
# After measuring, restore the audited baseline.
ssh -t spark 'sudo cpupower -c 5-9,15-19 frequency-set --max 3900MHz'
```

**NVMe read-ahead.** The models and root filesystem share `nvme0n1`. Its audited setting was
128 KiB. The reported mmap speedup used kernel 6.17. Measure model-ready time through core on this
kernel, using the same recipe, weights and comparable cache conditions. An engine reload or mode
switch needs the owner's approval. [Original benchmark](https://forums.developer.nvidia.com/t/very-slow-mmap-on-dgx-spark-that-affects-model-loading-questions-to-nvidia/349886/11)

```bash
# Inspect the model filesystem without installing anything.
ssh spark 'bash -s -- status "$HOME/models"' < host/gb10-read-ahead
# Stage a disposable copy for an owner-operated trial.
trial_dir=$(ssh spark 'mktemp -d "$HOME/scratch/gb10-trial.XXXXXX"')
scp host/gb10-read-ahead "spark:$trial_dir/"
ssh -t spark "sudo bash '$trial_dir/gb10-read-ahead' trial \"\$HOME/models\""
```

Leave the trial terminal open while measuring in another session. Enter or a normal disconnect restores
the previous setting. After an abrupt termination, run the status check again. If the trial still
shows 8192 KiB and the disk and baseline match this audit, restore with
`ssh -t spark 'echo 128 | sudo tee /sys/block/nvme0n1/queue/read_ahead_kb'` and verify with status.

## Timekeeping, services and memory

- **RTC and GPU clock.** `systemd-timesyncd` was synchronized. The boot journal confirmed the
  2200 MHz cap succeeded, and the GPU reported 2190 MHz. Keep the current time service. If the GPU
  stays near 611 MHz during a real workload, record clocks, utilization, power draw and cooling first.
  Owners have reported recovery after a clean shutdown and removing AC for up to five minutes.
  Chrony with `rtcsync` disabled addresses one reported trigger on a Founders Edition system.
  The author's follow-up found another trigger. [Field report and follow-up](https://forums.developer.nvidia.com/t/stuck-gpu-clock-on-gb10-500-850-mhz-traced-to-a-clock-write-in-the-ec-mailbox-workaround-and-firmware-request/391208)
- **Background services.** The audit found Bluetooth, CUPS, Snap and the DGX Dashboard active.
  Snap manages the firmware-updater app and the Dashboard provides MSI's update workflow.
  The boot-target change preserves these packages and their dependencies.
- **Memory pressure.** About 64 GiB was available with zero recent memory-pressure stall averages.
  The three OOM kills logged this boot were compiler processes in a memory-limited Docker cgroup.
  Core uses `MemAvailable` for admission and evicts idle ComfyUI weights before fresh Fish work.
  Keep those controls. The proposed earlyoom swap threshold would allow it to kill an engine even
  with free swap. Linux already reclaims clean caches and had proactive compaction enabled.
  Global cache drops and forced compaction can add I/O and latency. Reserve them for diagnosing
  an actual allocation failure in a maintenance window. [earlyoom options](https://github.com/rfjakob/earlyoom#command-line-options) · [Kernel VM controls](https://docs.kernel.org/admin-guide/sysctl/vm.html#drop-caches) · [NVIDIA UMA guidance](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html#guidance-for-reporting-memory-resources-with-unified-memory-architecture)
