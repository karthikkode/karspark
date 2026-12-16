"""Run only through deploy.sh, in its private archive of one commit."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time

import yaml

import image_inputs
from karspark import config
from karspark.engines import recipe_hash

ROOT = Path(__file__).resolve().parents[1]
UNIT = ".config/systemd/user/karspark-core.service"
CLEANUP = "bin/cleanup-job-artifacts"
CRON = '40 * * * * "$HOME/bin/cleanup-job-artifacts" --scheduled # karspark-job-cleanup'
CHECKS = ["comfy-graphs", "fish-adapter", "transcription", "speaker", "studio-video", "indicf5"]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
       "-o", "ServerAliveCountMax=2"]


def arguments(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("checkout", type=Path)
    choices = p.add_mutually_exclusive_group()
    for option in ("check", "verify", "record-current", "cleanup-only", "validate-content"):
        choices.add_argument("--" + option, action="store_true")
    for option in ("allow-restart", "allow-reload", "wait-idle", "cutover"):
        p.add_argument("--" + option, action="store_true")
    p.add_argument("host", nargs="?", default="spark")
    a = p.parse_intermixed_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", a.host):
        p.error("invalid SSH host")
    a.deploy = not (a.check or a.verify or a.record_current or a.cleanup_only)
    if not a.deploy and (a.allow_restart or a.allow_reload or a.wait_idle or a.cutover):
        p.error("restart options require a core deployment")
    return a


def release_gate(a, validated):
    if a.deploy:
        if not validated and not a.validate_content:
            sys.exit("Content memory validation pending. Normal deployment refused.")
        if validated and a.validate_content:
            sys.exit("Remove --validate-content for an approved memory profile.")
        if not a.allow_restart:
            sys.exit("Get owner approval and pass --allow-restart before deploying.")


def require_published(checkout, commit, *, allow_edits=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args], text=True).strip()

    if (git("symbolic-ref", "--short", "HEAD") != "main" or git("rev-parse", "HEAD") != commit
            or (not allow_edits and git("status", "--porcelain", "--untracked-files=all"))):
        sys.exit("Checkout changed. Start again from a clean main.")
    if git("ls-remote", "--exit-code", "origin", "refs/heads/main").split() != [commit, "refs/heads/main"]:
        sys.exit("Local main differs from origin/main. Reconcile the two before deployment.")


def remote(host, cmd, data=None):
    return subprocess.check_output([*SSH, host, cmd], input=data).decode().strip()


@contextmanager
def locked(host):
    # Closing stdin releases the remote flock, including on an SSH disconnect.
    cmd = """set -e; test "$(hostname)" = edgexpert-bd12; mkdir -p ~/core ~/scratch
exec flock -n ~/core/deploy.lock sh -c 'echo locked; cat >/dev/null'"""
    with subprocess.Popen([*SSH, host, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as lock:
        try:
            if lock.stdout.readline() != b"locked\n":
                sys.exit("Could not acquire Spark deployment lock. Check the host and concurrent releases.")
            yield lock
        finally:
            lock.stdin.close()


def release_files():
    files = {UNIT: Path("core/karspark-core.service")}
    for path in [*Path("config").rglob("*"), *Path("recipes").glob("*/*.yaml")]:
        if path.is_file():
            files[f"core/config/{path}"] = path
    for path in Path("spark-bin").iterdir():
        if path.is_file():
            files[f"bin/{path.name}"] = path
    for path in Path("engines").glob("*/spark/**/*"):
        if path.is_file():
            files[str(Path(*path.parts[:2], *path.parts[3:]))] = path
    if any(path.is_symlink() for path in files.values()):
        sys.exit("Symlinks are not release inputs")
    return files


def image_tags(cfg):
    core, = re.findall(r"^\s*(karspark/core:\S+)\s*$", Path("core/karspark-core.service").read_text(), re.M)
    tags = {"core": core}
    for rid in sorted({r for m in cfg.modes.values() for r in m.engines}):
        tags[rid], = [x for x in shlex.split(cfg.recipes[rid].run)
                      if x.startswith("karspark/") or "@sha256:" in x]
    builds = subprocess.check_output(["scripts/build-images.sh", "--list"], text=True).splitlines()
    missing = [tag for tag in tags.values() if tag.startswith("karspark/") and tag not in builds]
    if missing:
        sys.exit("Active images missing from build-images.sh: " + ", ".join(missing))
    return tags


def snapshot(host, tags, files=None):
    args = {"tags": sorted(set(tags.values())),
            "targets": {"ks-" + rid.replace(":", "-"): rid for rid in tags if rid != "core"}}
    if files is not None:
        args["paths"] = [p for p in files if p.startswith(("bin/", "engines/"))]
    return json.loads(remote(host, "python3 - " + shlex.quote(json.dumps(args)),
                             Path("scripts/spark_snapshot.py").read_bytes()))


def manifest(files, tags, images, validated):
    result = {}
    for rid, tag in tags.items():
        image_id, label = images[tag]
        digest = tag.split("@")[1] if "@sha256:" in tag else image_inputs.verify(tag, image_id, label)
        result[rid] = {"tag": tag, "id": image_id, "inputs": digest}
    core = {f"/app/{p.relative_to('core')}": hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("core/karspark").rglob("*.py")}
    core["/app/karspark/_workflows.py"] = hashlib.sha256(Path("engines/comfyui/adapter/workflows.py").read_bytes()).hexdigest()
    core["/app/requirements.txt"] = hashlib.sha256(Path("core/requirements.txt").read_bytes()).hexdigest()
    return {"content_memory_validated": validated, "images": result, "core": core,
            "files": {p: hashlib.sha256(src.read_bytes()).hexdigest() for p, src in files.items()}}


def compare(expected, actual):
    return sorted(p for p in set(expected) | set(actual) if expected.get(p) != actual.get(p))


def differences(cfg, plan, state):
    problems = compare(plan["files"], state["files"])
    problems.extend("running " + p for p in compare(plan["core"], state["core"]))
    mounted = {p: h for p, h in plan["files"].items() if p.startswith("core/config/")}
    problems.extend("mounted " + p for p in compare(mounted, state["mounted"]))
    if not state["cron_active"] or state["cron"] != [CRON]:
        problems.append("cleanup schedule")
    if state["blocked"] or state["switching"] or state["mode"] not in cfg.modes:
        problems.append("core mode or engine health")
        return problems
    engines = cfg.modes[state["mode"]].engines
    if state["ready"] != sorted(engines):
        problems.append("ready engines")
    containers = {}
    for rid in ("core", *engines):
        image = plan["images"][rid]
        identity = [image["tag"], image["id"], "true"]
        if rid == "core":
            containers["karspark-core"] = identity
        else:
            recipe = cfg.recipes[rid]
            containers[recipe.container] = identity + [rid, recipe_hash(recipe)]
    problems.extend("container " + p for p in compare(containers, state["containers"]))
    return problems


def audit(cfg, plan, state, check_receipt=False):
    problems = differences(cfg, plan, state)
    if problems:
        sys.exit("Drift or unhealthy service: " + ", ".join(problems))
    receipt = state["receipt"]
    if check_receipt and (not receipt or receipt.get("manifest") != plan
                          or not receipt.get("verified_at") or not receipt.get("action")
                          or not re.fullmatch("[0-9a-f]{40}", receipt.get("verified_commit", ""))
                          or receipt.get("passed") != ["core", *CHECKS]):
        sys.exit("Missing or mismatched verification record. Run --verify and investigate before recording.")
    print(f"Live files and images match. Mode {state['mode']}, ready: {', '.join(state['ready'])}.")
    for rid, image in plan["images"].items():
        print(f"  {rid}: {image['tag']} {image['id'][:19]}")
    if check_receipt:
        print("Last verified", receipt["verified_commit"], receipt["verified_at"], receipt["action"])


def verify_images(host, tags, files, validated):
    images = snapshot(host, tags)["images"]
    plan = manifest(files, tags, images, validated)
    for name in CHECKS:
        print(f"== {name} (CPU only)")
        rid = "fish-drama-3:speech" if name == "fish-adapter" else "comfyui:comfy"
        subprocess.run([f"scripts/validate-{name}.sh", host, plan["images"][rid]["id"]], check=True)
    if snapshot(host, tags)["images"] != images:
        sys.exit("Image changed during validation")
    return plan


def record(host, commit, plan, action):
    receipt = dict(verified_commit=commit, verified_at=datetime.now(timezone.utc).isoformat(),
                   action=action, passed=["core", *CHECKS], manifest=plan)
    data = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    remote(host, """set -eu; tmp=$(mktemp ~/core/.release.XXXXXX)
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp"; mv "$tmp" ~/core/release.json""", data)
    if json.loads(remote(host, "cat ~/core/release.json")) != receipt:
        sys.exit("Could not confirm release record")
    print("Recorded", action, commit)


def stage(host, files, plan):
    # Stage privately. Do not disturb the bind mount or overwrite helpers while testing.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for dest, src in files.items():
            archive.add(src, dest, recursive=False)
    staged = remote(host, """set -eu; d=$(mktemp -d core/.stage.XXXXXXXX)
tar -xf - -C "$d"; echo "$d" """, buf.getvalue())
    if not re.fullmatch(r"core/\.stage\.[A-Za-z0-9]{8}", staged):
        sys.exit("Invalid staging directory")
    sums = "".join(f"{plan['files'][p]}  {p}\n" for p in files)
    remote(host, f"cd {staged} && sha256sum -c --quiet -", sums.encode())
    return staged


def install_helpers(host, staged, cleanup_only):
    cmd = f"""set -euo pipefail
export LC_ALL=C
systemctl is-active --quiet cron
mkdir -p ~/bin
bash -n {staged}/{CLEANUP}
chmod 755 {staged}/bin/*
mv {staged}/bin/* ~/bin/
"""
    if cleanup_only:
        cmd += 'env -i HOME="$HOME" PATH=/usr/bin:/bin "$HOME/bin/cleanup-job-artifacts" --check\n'
    else:
        cmd += f'mkdir -p ~/engines; cp -a {staged}/engines/. ~/engines/\n'
    cmd += f"""if ! current=$(crontab -l 2>&1); then
  case "$current" in "no crontab for "*) current= ;; *) exit 1 ;; esac
fi
next=$( {{ if [ -n "$current" ]; then printf '%s\\n' "$current" | sed '/ # karspark-job-cleanup$/d'; fi
  printf '%s\\n' '{CRON}'; }} )
if [ "$current" != "$next" ]; then printf '%s\\n' "$next" | crontab -; fi"""
    remote(host, cmd)


def restart(host, staged, cutover):
    cmd = "set -eu\n"
    if cutover:
        cmd += "systemctl --user disable --now karspark-gateway\n"
    cmd += f"""mkdir -p ~/models ~/data ~/.config/systemd/user
if [ ! -s ~/core/env ]; then
  umask 077
  {{
    printf 'KARSPARK_KEY_PEPPER=%s\\n' "$(head -c 48 /dev/urandom | base64 | tr -d '/+=')"
    if [ -s ~/gateway/env ]; then grep '^KARSPARK_API_KEY=' ~/gateway/env
    else printf 'KARSPARK_API_KEY=sk-ks-%s\\n' "$(head -c 36 /dev/urandom | base64 | tr -d '/+=')"; fi
  }} > ~/core/env
fi
chmod 600 ~/core/env
if [ -d core/config ]; then mv core/config {staged}/previous; fi
if ! mv {staged}/core/config core/config; then
  if [ -d {staged}/previous ]; then mv {staged}/previous core/config; fi
  exit 1
fi
mv {staged}/{UNIT} {UNIT}
systemctl --user daemon-reload
systemctl --user enable karspark-core
systemctl --user restart karspark-core
for i in $(seq 1 60); do
  if curl -fs -m2 -o /dev/null http://127.0.0.1:8080/health; then exit 0; fi
  sleep 1
done
echo 'Core health failed after restart' >&2
exit 1"""
    remote(host, cmd)


def idle(a, cfg, plan, tags, files):
    deadline = time.monotonic() + (1800 if a.wait_idle else 0)
    while True:
        state = snapshot(a.host, tags, files)
        if state["blocked"] or state["mode"] not in cfg.modes:
            sys.exit("Blocked engine, unknown mode or failed switch. Refusing to restart.")
        if not (state["busy"] or state["switching"] or (a.wait_idle and state["mode"] != "content")):
            break
        if time.monotonic() >= deadline:
            sys.exit("Core busy or switching. No restart.")
        time.sleep(5)
    if manifest(files, tags, state["images"], plan["content_memory_validated"]) != plan:
        sys.exit("Image or release inputs changed after validation")
    changes = differences(cfg, plan, state)
    if changes:
        print("Preflight differences:", ", ".join(changes))
    reloads = [x for x in changes if x.startswith("container ks-") or x == "ready engines"]
    for rid in cfg.modes[state["mode"]].engines:
        recipe = cfg.recipes[rid]
        actual = state["containers"].get(recipe.container)
        if actual and actual[3:] == [rid, recipe_hash(recipe)] and actual[1] != plan["images"][rid]["id"]:
            sys.exit(f"{rid} would adopt a stale image. Bump the recipe image revision.")
    if reloads and not a.allow_reload:
        sys.exit("Engine change. Get approval for the reload and use --allow-reload.")
    if any(name.startswith("ks-") and name not in {r.container for r in cfg.recipes.values()}
           for name in state["containers"]):
        sys.exit("Stop the retiring recipe through core before removing it.")
    return any(p not in ("cleanup schedule",) and not p.startswith(("bin/", "engines/")) for p in changes)


def main(a):
    commit = os.environ["KARSPARK_RELEASE_COMMIT"]
    if ROOT != Path.cwd() or (ROOT / ".git").exists() or not re.fullmatch("[0-9a-f]{40}", commit):
        sys.exit("Use scripts/deploy.sh")
    cfg = config.load(ROOT)
    validated = yaml.safe_load(Path("config/modes.yaml").read_text())["content_memory_validated"] is True
    print("Memory gate:", "approved" if validated else "PENDING (validation candidate)")
    release_gate(a, validated)
    files, tags = release_files(), image_tags(cfg)
    if a.check:
        require_published(a.checkout, commit, allow_edits=True)
        state = snapshot(a.host, tags, files)
        audit(cfg, manifest(files, tags, state["images"], validated), state, True)
        verified = state["receipt"]["verified_commit"]
        if verified != commit:
            subprocess.run(["git", "-C", a.checkout, "merge-base", "--is-ancestor", verified, commit], check=True)
            print("The recorded commit predates main. Deployed inputs are identical.")
        return
    if not a.verify:
        require_published(a.checkout, commit)
    print("== core tests")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd="core", check=True)
    with locked(a.host) as lock:
        def before_write():
            require_published(a.checkout, commit)
            if lock.poll() is not None:
                sys.exit("Lost Spark deployment lock")

        if a.deploy:
            before_write()
            gateway = remote(a.host, "if systemctl --user is-active --quiet karspark-gateway; then echo yes; fi")
            if bool(gateway) != a.cutover:
                sys.exit("Use --cutover only for an approved transition from a running gateway.")
            subprocess.run(["scripts/build-images.sh", a.host], check=True)
        plan = verify_images(a.host, tags, files, validated)
        action = "verified existing service"
        if a.deploy or a.cleanup_only:
            before_write()
            staged = stage(a.host, {CLEANUP: files[CLEANUP]} if a.cleanup_only else files, plan)
            try:
                if a.cleanup_only:
                    state = snapshot(a.host, tags, files)
                    drift = set(differences(cfg, plan, state)) - {CLEANUP, "cleanup schedule"}
                    if drift:
                        sys.exit("Other release drift. Cleanup unchanged: " + ", ".join(sorted(drift)))
                    action = "cleanup only"
                    install_helpers(a.host, staged, True)
                else:
                    # A missing unit alone must never let a running service skip the idle check.
                    first = remote(a.host, """set -e
if test ! -e ~/.config/systemd/user/karspark-core.service && test ! -e ~/core/release.json; then
  core=$(docker ps -aq --filter name=^/karspark-core$)
  engines=$(docker ps -q --filter label=karspark.recipe)
  test -z "$core$engines" && echo yes || echo no
else echo no; fi""") == "yes"
                    if a.cutover and not first:
                        sys.exit("Gateway cutover only applies to a fresh installation.")
                    needs_restart = first or idle(a, cfg, plan, tags, files)
                    before_write()
                    install_helpers(a.host, staged, False)
                    if needs_restart:
                        if not first:
                            idle(a, cfg, plan, tags, files)
                        before_write()
                        restart(a.host, staged, a.cutover)
                        action = "deployed" if validated else "deployed for validation"
            finally:
                remote(a.host, f"rm -r -- {staged}")
        deadline = time.monotonic() + 2100
        while True:
            state = snapshot(a.host, tags, files)
            if (not action.startswith("deployed") or state["blocked"] or time.monotonic() > deadline
                    or (not state["switching"] and state["ready"] == sorted(cfg.modes[state["mode"]].engines))):
                break
            time.sleep(5)
        if manifest(files, tags, state["images"], validated) != plan:
            sys.exit("Release changed since tests ran")
        audit(cfg, plan, state)
        if not a.verify:
            before_write()
            record(a.host, commit, plan, action)


if __name__ == "__main__":
    try:
        main(arguments(sys.argv[1:]))
    except (config.ConfigError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Release failed: {error}")
