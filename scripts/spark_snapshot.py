"""Read-only inventory sent over SSH by deploy.sh. Only selected facts leave Spark."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, timeout=25, **kwargs).strip()


def status():
    url = 'http://127.0.0.1:8080'
    health = json.loads(run('curl', '-fsS', '-m5', url + '/health'))
    key, = [s.split('=', 1)[1] for s in Path('core/env').read_text().splitlines()
            if s.startswith('KARSPARK_API_KEY=')]
    s = json.loads(run('curl', '-fsS', '-m5', '-H', '@-', url + '/v1/status',
                       input=f'Authorization: Bearer {key}\n'))
    m = s['mode']
    queued = s['queued']['total']
    if (health['ok'] is not True or health['mode'] != m['current'] or s['you']['tier'] != 'owner'
            or not isinstance(s['running_jobs'], list) or not isinstance(s['text_streams'], list)
            or type(queued) is not int or queued < 0):
        sys.exit('Unhealthy core or invalid owner status')
    return dict(mode=m['current'], ready=sorted(e['recipe'] for e in s['engines'] if e['state'] == 'ready'),
                switching=bool(health['switching'] or m['switching']),
                blocked=bool(m['gpu_blocked_engines'] or m['switch_error']),
                busy=bool(queued or s['running_jobs'] or s['text_streams'] or m['pending'] or m['text_grace']))


def images(tags):
    fmt = '{{.Id}} {{with index .Config "Labels"}}{{with index . "karspark.inputs"}}{{.}}{{end}}{{end}}'
    rows = run('docker', 'image', 'inspect', '-f', fmt, *tags).splitlines()
    return {tag: [row.partition(' ')[0], row.partition(' ')[2]] for tag, row in zip(tags, rows, strict=True)}


def cleanup_entries():
    result = subprocess.run(['crontab', '-l'], capture_output=True, text=True, env={**os.environ, 'LC_ALL': 'C'})
    if result.returncode and not result.stderr.startswith('no crontab for '):
        sys.exit('Could not read cleanup schedule')
    return [x for x in result.stdout.splitlines() if '# karspark-job-cleanup' in x]


def inventory(paths):
    state = status()
    run('systemctl', '--user', 'is-active', '--quiet', 'karspark-core')
    unit = '.config/systemd/user/karspark-core.service'
    props = run('systemctl', '--user', 'show', 'karspark-core', '-p', 'NeedDaemonReload',
                '-p', 'DropInPaths', '-p', 'FragmentPath').splitlines()
    if set(props) != {'NeedDaemonReload=no', 'DropInPaths=', f'FragmentPath={Path.home() / unit}'}:
        sys.exit('Unexpected systemd unit, drop-in or outstanding daemon reload')
    if Path('core/env').stat().st_mode & 0o777 != 0o600:
        sys.exit('Expected mode 600 on core/env')
    root = Path('core/config')
    files = [Path(p) for p in paths] + [Path(unit)] + [p for p in root.rglob('*') if not p.is_dir()]
    if any(p.is_symlink() for p in files) or root.is_symlink():
        sys.exit('Unexpected symlink in release files')
    state['files'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    state['cron'] = cleanup_entries()
    state['cron_active'] = subprocess.call(['systemctl', 'is-active', '--quiet', 'cron']) == 0
    names = run('docker', 'ps', '--filter', 'label=karspark.recipe', '--format', '{{.Names}}').splitlines()
    fmt = ('{{.Name}} {{.Config.Image}} {{.Image}} {{.State.Running}} '
           '{{index .Config.Labels "karspark.recipe"}} {{index .Config.Labels "karspark.hash"}}')
    rows = run('docker', 'inspect', '-f', fmt, 'karspark-core', *names)
    state['containers'] = {name.lstrip('/'): values for name, *values in
                           (row.split() for row in rows.splitlines())}
    # Compare both sides of the bind mount. Replacing a directory on the host can leave
    # a running container looking at the old inode until it restarts.
    mounted = run('docker', 'exec', 'karspark-core', 'find', '/opt/karspark', '-type', 'f',
                  '-exec', 'sha256sum', '{}', '+')
    state['mounted'] = {p.replace('/opt/karspark/', 'core/config/', 1): h
                        for h, p in (line.split('  ', 1) for line in mounted.splitlines())}
    sources = run('docker', 'exec', 'karspark-core', 'find', '/app/karspark', '/app/requirements.txt',
                  '-type', 'f', '(', '-name', '*.py', '-o', '-name', 'requirements.txt', ')',
                  '-exec', 'sha256sum', '{}', '+')
    state['core'] = {p: h for h, p in (line.split('  ', 1) for line in sources.splitlines())}
    receipt = Path('core/release.json')
    state['receipt'] = json.loads(receipt.read_text()) if receipt.exists() else None
    return state


if __name__ == '__main__':
    os.chdir(Path.home())
    args = json.loads(sys.argv[1])
    if run('hostname') != 'edgexpert-bd12':
        sys.exit('Unexpected deployment host')
    # Core removes stopped names as well as running ones before starting a recipe.
    rows = run('docker', 'ps', '-a', '--format', '{{.Names}} {{.Label "karspark.recipe"}}')
    for row in rows.splitlines():
        name, _, label = row.partition(' ')
        if name in args['targets'] and label != args['targets'][name]:
            sys.exit(f'Reserved container name has the wrong owner: {name}')
    result = {'images': images(args['tags'])}
    if 'paths' in args:
        result.update(inventory(args['paths']))
    print(json.dumps(result))
