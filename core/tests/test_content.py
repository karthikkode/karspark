"""Mode scheduling and atomic submission through production interfaces with fake engines only."""
import asyncio
import json

import pytest

from test_service import env, go_text, go_content, _state, OWNER  # noqa: F401


async def fish_body(env, headers=None):
    headers = headers or env.owner
    wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\0" * 64
    r = await env.c.post('/v1/files', files={'file': ('voice.wav', wav, 'audio/wav')}, headers=headers)
    return {'type': 'speech', 'model': 'fish-drama-3', 'text': 'Hello.', 'voice_text': 'Reference.',
            'voice': r.json()['file_id']}


async def test_multi_engine_content_never_overlaps_media(env):
    env.comfy.steps = 50
    image = (await env.c.post('/v1/jobs', json={'type': 'image', 'prompt': 'long'}, headers=env.owner)).json()
    await env.until(lambda: image['id'] in env.comfy.jobs)
    fish = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    await asyncio.sleep(.03)
    assert not env.fish.runs
    await env.until(lambda: _state(env, image['id'], 'succeeded'))
    await env.until(lambda: _state(env, fish['id'], 'succeeded'))
    assert env.fish.frees == 0  # Fish has no /v1/free; it stays resident


async def test_text_countdown_uses_first_request_and_cancels_without_demand(env):
    owner = await env.k.keys.verify(OWNER)
    first = asyncio.create_task(env.k.sched.acquire_text(owner, 'deepseek-v4.1-flash', 0, 'one', True))
    await env.until(lambda: bool(env.k.sched.text_waiters))
    await env.k.sched.tick()
    started = env.k.sched.state.text_requested_at
    env.clock.advance(100)
    second = asyncio.create_task(env.k.sched.acquire_text(owner, 'deepseek-v4.1-flash', 0, 'two', True))
    await env.until(lambda: len(env.k.sched.text_waiters) == 2)
    await env.k.sched.tick()
    assert env.k.sched.state.text_requested_at == started
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    await env.k.sched.tick()
    assert env.k.sched.state.text_requested_at == started
    second.cancel()
    await asyncio.gather(second, return_exceptions=True)
    env.clock.advance(300)
    await env.k.sched.tick()
    assert env.k.sched.state.text_requested_at is None and not env.k.sched.switching
    assert env.k.sched.state.current == 'content'


async def test_durable_text_job_triggers_grace_then_returns_to_kardata(env):
    r = await env.c.post('/v1/jobs', json={'type': 'text', 'prompt': 'hello'}, headers=env.owner)
    job = r.json()
    await env.until(lambda: env.k.sched.state.text_requested_at is not None)
    env.clock.advance(300)
    await env.until(lambda: _state(env, job['id'], 'succeeded'))
    assert env.k.sched.state.current == 'text'
    env.clock.advance(1799)
    await env.k.sched.tick()
    assert env.k.sched.state.current == 'text'
    env.clock.advance(1)
    await env.k.sched.tick()
    await env.until(lambda: env.k.sched.state.current == 'kardata' and not env.k.sched.switching)


async def test_content_returns_to_kardata_only_after_idle_timeout(env):
    env.clock.advance(1799)
    await env.k.sched.tick()
    assert not env.k.sched.switching
    env.clock.advance(1)
    await env.until(lambda: env.k.sched.state.current == 'kardata' and not env.k.sched.switching)


async def test_switch_waits_for_fish_completion_without_pause_signal(env):
    env.fish.steps = 100000
    j = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    await env.until(lambda: j['id'] in env.fish.jobs)
    await env.c.post('/v1/mode', json={'mode': 'text'}, headers=env.owner)
    await env.until(lambda: env.k.sched.switching == 'text')
    assert not env.fish.jobs[j['id']]['pause']
    env.clock.advance(200)  # old 180-second mode-switch timeout must not discard this chunk
    await asyncio.sleep(.03)
    assert 'fish-drama-3:speech' in env.runner.up
    env.fish.steps = 1
    await env.until(lambda: env.k.sched.state.current == 'text' and not env.k.sched.switching)
    assert (await env.k.jobs.get(j['id']))['state'] == 'succeeded'


async def test_atomic_batch_validation_retry_identity_and_quota(env):
    std = await env.key('batch-client', 'standard')
    await go_text(env)
    headers = {**std, 'Idempotency-Key': 'whole-plan'}
    items = [{'type': 'image', 'prompt': 'cat', 'idempotency_key': 'cat'}, {'type': 'image', 'prompt': 'dog'}]
    r = await env.c.post('/v1/jobs/batch', json={'jobs': items}, headers=headers)
    assert r.status_code == 201, r.text
    ids = [x['id'] for x in r.json()['data']]
    replay = await env.c.post('/v1/jobs/batch', json={'jobs': items}, headers=headers)
    assert replay.status_code == 200 and [x['id'] for x in replay.json()['data']] == ids
    changed = await env.c.post('/v1/jobs/batch', json={'jobs': items[:1]}, headers=headers)
    assert changed.status_code == 409
    before = await env.k.db.one('SELECT COUNT(*) AS n FROM jobs')
    bad = await env.c.post('/v1/jobs/batch', json={'jobs': [items[0], {'type': 'video', 'duration': 99, 'prompt': 'x'}]}, headers=std)
    assert bad.status_code == 400 and 'jobs[1]' in bad.text
    assert await env.k.db.one('SELECT COUNT(*) AS n FROM jobs') == before
    too_many = await env.c.post('/v1/jobs/batch', json={'jobs': [{'type': 'image', 'prompt': str(i)} for i in range(49)]}, headers=std)
    assert too_many.status_code == 429
    assert await env.k.db.one('SELECT COUNT(*) AS n FROM jobs') == before
    duplicate = await env.c.post('/v1/jobs/batch', json={'jobs': [items[0], items[0]]}, headers=std)
    assert duplicate.status_code == 400


async def test_concurrent_batch_retries_publish_once(env):
    await go_text(env)
    body = {'jobs': [{'type': 'image', 'prompt': 'cat'}] * 3}
    h = {**env.owner, 'Idempotency-Key': 'concurrent'}
    responses = await asyncio.gather(*[env.c.post('/v1/jobs/batch', json=body, headers=h) for _ in range(5)])
    assert sorted(r.status_code for r in responses) == [200, 200, 200, 200, 201]
    assert len({tuple(j['id'] for j in r.json()['data']) for r in responses}) == 1
    assert (await env.k.db.one('SELECT COUNT(*) AS n FROM jobs'))['n'] == 3


async def test_batch_authorisation_rejects_every_item_before_publication(env):
    std = await env.key('media-only', 'standard')
    r = await env.c.post('/v1/jobs/batch', json={'jobs': [{'type': 'image', 'prompt': 'cat'},
                                                        {'type': 'text', 'prompt': 'forbidden'}]}, headers=std)
    assert r.status_code == 403 and 'jobs[1]' in r.text
    assert not await env.k.jobs.waiting()
    assert not env.k.sched.text_waiters


async def test_shared_queue_projection_and_engine_filter_include_other_engine_work(env):
    await go_text(env)
    fish = await fish_body(env)
    r = await env.c.post('/v1/jobs/batch', json={'jobs': [fish, {'type': 'image', 'prompt': 'cat'}]}, headers=env.owner)
    ids = [j['id'] for j in r.json()['data']]
    await go_content(env)
    env.fish.hold = True
    await env.until(lambda: ids[0] in env.fish.jobs)
    env.k.sched.durations.update({'speech:fish-drama-3': 40, 'image:flux2-dev': 20})
    env.k.sched.family_loads['flux2'] = 10
    rows = await env.k.sched.queue_view('comfyui:comfy')
    assert len(rows) == 1 and rows[0]['eta_s'] == 50
    view = (await env.c.get('/v1/jobs/' + ids[1], headers=env.owner)).json()
    assert view['eta_s'] == 50 and view['required_mode'] == 'content' and view['family'] == 'flux2'
    env.fish.hold = False


async def test_unknown_durations_and_thermal_hold_do_not_claim_zero_eta(env):
    env.temp = 85
    r = await env.c.post('/v1/jobs', json={'type': 'image', 'prompt': 'cat'}, headers=env.owner)
    await env.until(lambda: env.k.sched.thermal_hold)
    view = (await env.c.get('/v1/jobs/' + r.json()['id'], headers=env.owner)).json()
    assert view['waiting_for']['code'] == 'thermal' and view['eta_s'] is None


async def test_failed_batch_transaction_rolls_back_rows_and_manifest(env):
    import sqlite3
    await go_text(env)
    await env.k.db.run("CREATE TRIGGER failbatch BEFORE INSERT ON kv WHEN NEW.k LIKE 'batch:%' "
                       "BEGIN SELECT RAISE(ABORT, 'disk full'); END")
    owner = await env.k.keys.verify(OWNER)
    with pytest.raises(sqlite3.IntegrityError, match='disk full'):
        await env.k.svc.submit_batch(owner, [{'type': 'image', 'prompt': 'cat'}], idem_key='rollback')
    assert (await env.k.db.one('SELECT COUNT(*) AS n FROM jobs'))['n'] == 0
    assert not list((env.k.data / 'jobs').glob('*/in/*'))


async def test_failed_text_load_is_visible_and_needs_explicit_retry(env):
    text_recipe, = env.k.cfg.modes['text'].engines
    env.runner.fail.add(text_recipe)
    await env.c.post('/v1/mode', json={'mode': 'text'}, headers=env.owner)
    await env.until(lambda: env.k.sched.switch_error is not None and not env.k.sched.switching)
    assert env.k.sched.state.current == 'content'
    assert env.k.sched.mode_view()['switch_error']['mode'] == 'text'
    owner = await env.k.keys.verify(OWNER)
    with pytest.raises(Exception, match='failed to load'):
        await env.k.sched.acquire_text(owner, 'deepseek-v4.1-flash', 0, 'failed', True)
    for _ in range(4):
        await env.k.sched.tick()
    assert not env.k.sched.switching
    env.runner.fail.clear()
    await go_text(env)
    assert env.k.sched.switch_error is None


async def test_uncertain_backend_holds_global_slot_until_stop_confirmed(env, monkeypatch):
    env.comfy.steps = 100000
    image = (await env.c.post('/v1/jobs', json={'type': 'image', 'prompt': 'stuck'}, headers=env.owner)).json()
    await env.until(lambda: image['id'] in env.comfy.jobs)
    env.comfy.hold = True
    original = env.runner.stop
    async def no_stop(recipe):
        pass
    monkeypatch.setattr(env.runner, 'stop', no_stop)
    await env.c.post('/v1/jobs/' + image['id'] + '/cancel', headers=env.owner)
    fish = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    env.clock.advance(121)
    await env.until(lambda: bool(env.k.sched.blocked_engines))
    assert not env.fish.runs and image['id'] in env.k.sched.runs
    monkeypatch.setattr(env.runner, 'stop', original)
    await env.until(lambda: _state(env, image['id'], 'cancelled'))
    await env.until(lambda: _state(env, fish['id'], 'succeeded'))


async def test_cancel_during_batch_commit_keeps_published_inputs(env, monkeypatch):
    await go_text(env)
    owner = await env.k.keys.verify(OWNER)
    publishing, finish = asyncio.Event(), asyncio.Event()
    original = env.k.db.publish_jobs
    async def delayed(rows, manifest=None):
        publishing.set()
        await finish.wait()
        await original(rows, manifest)
    monkeypatch.setattr(env.k.db, 'publish_jobs', delayed)
    task = asyncio.create_task(env.k.svc.submit_batch(owner, [{'type': 'image', 'prompt': 'cat'}], idem_key='drop'))
    await publishing.wait()
    task.cancel()
    finish.set()
    views, _ = await task
    assert len(views) == 1 and (env.k.jobs.dir(views[0]['id']) / 'in').is_dir()
    replay, created = await env.k.svc.submit_batch(owner, [{'type': 'image', 'prompt': 'cat'}], idem_key='drop')
    assert not created and replay[0]['id'] == views[0]['id']


async def test_startup_migrates_retired_jobs_and_preserves_disabled_legacy_key(env, tmp_path):
    import httpx
    import sqlite3
    from karspark.app import Karspark
    await go_text(env)
    owner = await env.k.keys.verify(OWNER)
    old = await env.k.jobs.create(owner, 'text', 'gemma4-12b-listener', {'prompt': 'legacy'}, 2)
    await env.k.jobs.set(old['id'], 'paused', paused_by='user')
    kid, secret = await env.k.keys.create('retired-caller', 'standard', secret='ks-retired-example')
    await env.k.db.update('keys', 'key_id', kid, {'tier': 'coldcall'})
    await env.k.stop()
    with sqlite3.connect(tmp_path / 'karspark.db') as db:
        saved = json.loads(db.execute("SELECT v FROM kv WHERE k='mode'").fetchone()[0])
        saved['current'] = 'coding'
        saved.pop('text_requested_at', None)
        db.execute("UPDATE kv SET v=? WHERE k='mode'", (json.dumps(saved),))
    k2 = Karspark(env.k.root, tmp_path, 'x' * 40, runner=env.runner,
                  http=httpx.AsyncClient(transport=env.k.http._transport), clock=env.clock, background=False,
                  tick_s=.01, mem_free=lambda: 1000, poll_s=.01)
    await k2.start()
    try:
        assert k2.sched.state.current == 'text'
        job = await k2.jobs.get(old['id'])
        assert job['state'] == 'failed' and 'no longer active' in job['error']['message']
        assert await k2.db.one('SELECT 1 AS x FROM keys WHERE key_id=?', (kid,))
        assert await k2.keys.verify(secret) is None
    finally:
        await k2.stop()
        env.k = k2


@pytest.mark.parametrize('flavor, expected', [('openai', b': keepalive'), ('anthropic', b'event: ping')])
async def test_text_wait_stream_keepalive_and_disconnect_cleanup(env, flavor, expected):
    from dataclasses import replace
    from karspark.api_text import _stream
    env.k.cfg.sched = replace(env.k.cfg.sched, keepalive_s=.01)
    owner = await env.k.keys.verify(OWNER)
    stream = _stream(None, env.k, owner, '/v1/chat/completions', flavor, {'stream': True},
                     'deepseek-v4.1-flash', 0, True, 'waiting-stream', {}, 0)
    assert (await anext(stream)).startswith(expected)
    await stream.aclose()
    await env.k.sched.tick()
    assert not env.k.sched.text_waiters and not env.k.sched.streams
    assert not any(env.k.sched.text_active.values())
    assert env.k.sched.state.text_requested_at is None


@pytest.mark.parametrize("during_send", [False, True])
async def test_http_disconnect_releases_acquired_text_slot(env, monkeypatch, during_send):
    from contextlib import asynccontextmanager
    from dataclasses import replace
    from karspark.api_text import TextStreamingResponse, _stream

    await go_text(env)
    env.k.cfg.sched = replace(env.k.cfg.sched, keepalive_s=.01 if during_send else 60)
    owner = await env.k.keys.verify(OWNER)
    started = asyncio.Event()
    closed = asyncio.Event()
    sending_body = asyncio.Event()

    class SilentEngine:
        status_code = 200

        async def aiter_lines(self):
            started.set()
            await asyncio.Future()
            yield ""

    @asynccontextmanager
    async def upstream(*args, **kwargs):
        try:
            yield SilentEngine()
        finally:
            await asyncio.sleep(0)
            closed.set()

    monkeypatch.setattr(env.k.http, "stream", upstream)
    stream = _stream(None, env.k, owner, "/v1/chat/completions", "openai", {"stream": True},
                     "deepseek-v4.1-flash", 0, True, "disconnected-stream", {}, 0)
    response = TextStreamingResponse(stream)

    async def receive():
        await started.wait()
        if during_send:
            await sending_body.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            sending_body.set()
            await asyncio.Future()

    await asyncio.wait_for(response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send), 2)
    assert closed.is_set()
    assert not env.k.sched.streams
    assert not any(env.k.sched.text_active.values())


@pytest.mark.parametrize("queued", [False, True])
async def test_text_stream_expires_without_progress(env, monkeypatch, queued):
    from contextlib import asynccontextmanager
    from karspark import api_text

    if not queued:
        await go_text(env)
    monkeypatch.setattr(api_text, "TEXT_TIMEOUT_S", .05)

    class HeartbeatEngine:
        status_code = 200

        async def aiter_lines(self):
            while True:
                yield ": backend keepalive"
                await asyncio.sleep(.005)

    @asynccontextmanager
    async def upstream(*args, **kwargs):
        yield HeartbeatEngine()

    monkeypatch.setattr(env.k.http, "stream", upstream)
    response = await asyncio.wait_for(env.c.post(
        "/v1/chat/completions", json={"model": "text", "stream": True, "messages": []}, headers=env.owner,
    ), 2)
    assert ("text queue wait exceeded" if queued else "text engine produced no output") in response.text
    assert not env.k.sched.text_waiters and not env.k.sched.streams
    assert not any(env.k.sched.text_active.values())


async def test_invalid_fish_sampling_rejects_atomic_batch_before_publication(env):
    fish = await fish_body(env)
    fish['top_p'] = 0.01
    r = await env.c.post('/v1/jobs/batch', json={'jobs': [{'type': 'image', 'prompt': 'cat'}, fish]}, headers=env.owner)
    assert r.status_code == 400 and 'jobs[1]' in r.text and 'top_p' in r.text
    assert not await env.k.jobs.waiting()
    assert not list((env.k.data / 'jobs').iterdir())


async def test_pausing_or_cancelling_text_waiting_for_slot_withdraws_lease(env):
    await go_text(env)
    owner = await env.k.keys.verify(OWNER)
    text_recipe, = env.k.cfg.modes['text'].engines
    slots = env.k.cfg.recipes[text_recipe].slots
    leases = [await env.k.sched.acquire_text(owner, 'deepseek-v4.1-flash', 0, f'hold-{n}', True) for n in range(slots)]
    job = (await env.c.post('/v1/jobs', json={'type': 'text', 'prompt': 'must wait'}, headers=env.owner)).json()
    await env.until(lambda: any(w.item.id == job['id'] for w in env.k.sched.text_waiters))
    env.clock.advance(3601)
    await env.k.sched.tick()
    assert (await env.k.jobs.get(job['id']))['state'] == 'queued'  # queue time is not running time
    paused = await env.c.post('/v1/jobs/' + job['id'] + '/pause', headers=env.owner)
    assert paused.json()['state'] == 'paused'
    assert not any(w.item.id == job['id'] for w in env.k.sched.text_waiters)
    await env.c.post('/v1/jobs/' + job['id'] + '/resume', headers=env.owner)
    await env.until(lambda: any(w.item.id == job['id'] for w in env.k.sched.text_waiters))
    cancelled = await env.c.post('/v1/jobs/' + job['id'] + '/cancel', headers=env.owner)
    assert cancelled.json()['state'] == 'cancelled'
    for _, stream in leases:
        env.k.sched.release_text(stream)
    await env.k.sched.tick()
    assert not env.flash.requests
    assert not env.k.sched.text_waiters and job['id'] not in env.k.sched.runs


async def test_fish_evicts_cached_comfy_before_allocation(env, monkeypatch):
    cached = env.k.engines.engines['comfyui:comfy']
    cached.loaded_model = 'ltx'
    original = env.fish.handle
    def checked(req):
        if req.url.path == '/v1/run':
            assert env.comfy.frees == 1
            assert cached.loaded_model == ''
        return original(req)
    monkeypatch.setattr(env.fish, 'handle', checked)
    for _ in range(2):
        job = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
        await env.until(lambda: _state(env, job['id'], 'succeeded'))
    assert env.comfy.frees == 1  # no repeated eviction between consecutive Fish jobs
    assert env.fish.frees == 0


async def test_reattached_fish_does_not_evict_sibling(env):
    from karspark.scheduler import Run
    owner = await env.k.keys.verify(OWNER)
    await env.k.sched.stop()
    job = await env.k.jobs.create(owner, 'speech', 'fish-drama-3', {'text': 'adopted'}, 0)
    env.fish.jobs[job['id']] = {'state': 'running', 'step': 0, 'pause': False, 'cancel': False, 'body': {}}
    env.k.engines.engines['comfyui:comfy'].loaded_model = None
    eng = env.k.cfg.recipes['fish-drama-3:speech']
    result = await env.k.workers.run(job, eng, Run(job=job, engine=eng.id, started=env.clock()))
    assert result['state'] == 'succeeded'
    assert env.comfy.frees == 0 and not env.fish.runs


@pytest.mark.parametrize('failure', ['http', 'unacknowledged'])
async def test_failed_sibling_eviction_never_starts_fish_and_blocks_uncertain_backend(env, monkeypatch, failure):
    import httpx
    original = env.comfy.handle
    def reject(req):
        if req.url.path == '/v1/free':
            return httpx.Response(503 if failure == 'http' else 200, json={'ok': False})
        return original(req)
    monkeypatch.setattr(env.comfy, 'handle', reject)
    original_stop = env.runner.stop
    async def stuck(recipe):
        if recipe.id != 'comfyui:comfy':
            await original_stop(recipe)
    monkeypatch.setattr(env.runner, 'stop', stuck)
    job = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    await env.until(lambda: bool(env.k.sched.blocked_engines))
    await env.until(lambda: job['id'] not in env.k.sched.runs)
    assert 'comfyui:comfy' in env.k.sched.blocked_engines
    assert not env.fish.runs


async def test_fish_waits_for_whole_box_headroom_after_async_eviction(env, monkeypatch):
    checks = []
    def available():
        checks.append(1)
        return 10 if len(checks) < 4 else 1000
    monkeypatch.setattr(env.k.engines, 'mem_free', available)
    original = env.fish.handle
    def checked(req):
        if req.url.path == '/v1/run':
            assert len(checks) >= 4
        return original(req)
    monkeypatch.setattr(env.fish, 'handle', checked)
    job = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    await env.until(lambda: _state(env, job['id'], 'succeeded'))
    assert env.comfy.frees == 1


async def test_fish_refuses_to_allocate_when_eviction_does_not_restore_headroom(env, monkeypatch):
    from karspark import workers
    monkeypatch.setattr(workers, 'MEMORY_WAIT_S', 0)
    monkeypatch.setattr(env.k.engines, 'mem_free', lambda: 10)
    job = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    await env.until(lambda: _state(env, job['id'], 'failed'))
    assert not env.fish.runs
    row = await env.k.jobs.get(job['id'])
    assert 'insufficient memory' in row['error']['message']


@pytest.mark.parametrize('command, state', [('pause', 'paused'), ('cancel', 'cancelled')])
async def test_fish_stop_during_memory_preparation_never_starts_inference(env, monkeypatch, command, state):
    monkeypatch.setattr(env.k.engines, 'mem_free', lambda: 10)
    original = env.fish.handle
    def unknown_is_conflict(req):
        if req.url.path.endswith(('/pause', '/cancel')):
            import httpx
            return httpx.Response(409, json={'error': {'message': 'job is not running'}})
        return original(req)
    monkeypatch.setattr(env.fish, 'handle', unknown_is_conflict)
    job = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    await env.until(lambda: env.comfy.frees == 1)
    await env.c.post('/v1/jobs/' + job['id'] + '/' + command, headers=env.owner)
    await env.until(lambda: _state(env, job['id'], state))
    assert not env.fish.runs
    assert not env.k.sched.blocked_engines


async def test_cancel_supersedes_acknowledged_pause(env):
    env.comfy.hold = True
    job = (await env.c.post('/v1/jobs', json={'type': 'image', 'prompt': 'hold'}, headers=env.owner)).json()
    await env.until(lambda: job['id'] in env.comfy.jobs)
    await env.c.post('/v1/jobs/' + job['id'] + '/pause', headers=env.owner)
    await env.c.post('/v1/jobs/' + job['id'] + '/cancel', headers=env.owner)
    assert env.comfy.jobs[job['id']]['cancel'] is True
    env.comfy.hold = False
    await env.until(lambda: _state(env, job['id'], 'cancelled'))


async def test_pause_racing_run_admission_is_delivered_to_new_run(env, monkeypatch):
    import httpx
    entering, release = asyncio.Event(), asyncio.Event()
    original_post = env.k.workers.http.post
    async def delayed_post(url, **kwargs):
        if url == env.k.cfg.recipes['fish-drama-3:speech'].base_url + '/v1/run':
            entering.set()
            await release.wait()
        if url.endswith('/pause') and not env.fish.runs:
            return httpx.Response(409, json={'error': {'message': 'job is not running'}})
        return await original_post(url, **kwargs)
    monkeypatch.setattr(env.k.workers.http, 'post', delayed_post)
    job = (await env.c.post('/v1/jobs', json=await fish_body(env), headers=env.owner)).json()
    await entering.wait()
    await env.c.post('/v1/jobs/' + job['id'] + '/pause', headers=env.owner)
    release.set()
    await env.until(lambda: _state(env, job['id'], 'paused'))
    assert len(env.fish.runs) == 1


async def test_fish_without_reference_designs_voice_from_description(env):
    body = {'type': 'speech', 'model': 'fish-drama-3', 'text': 'Hi there.',
            'voice_description': 'young American woman, mid-20s, warm, playful'}
    job = (await env.c.post('/v1/jobs', json=body, headers=env.owner)).json()
    await env.until(lambda: _state(env, job['id'], 'succeeded'))
    sent = env.fish.jobs[job['id']]['body']
    assert sent['inputs'] == {} and sent['params']['voice_description'] == body['voice_description']
    assert 'voice' not in sent['params'] and 'voice_text' not in sent['params']
    bare = {'type': 'speech', 'model': 'fish-drama-3', 'text': 'No description either.'}
    job = (await env.c.post('/v1/jobs', json=bare, headers=env.owner)).json()
    await env.until(lambda: _state(env, job['id'], 'succeeded'))


@pytest.mark.parametrize('change, message', [
    ({'voice_text': 'Reference.'}, 'voice_text requires a reference voice'),
    ({'voice': 'narrator-male'}, 'no built-in voices'),
    ({'voice_description': ''}, 'voice_description must be'),
    ({'voice_description': 'x' * 501}, 'voice_description must be'),
    ({'voice_description': 'calm <|speaker:1|>'}, 'voice_description must be'),
    ({'voice_description': ['young woman']}, 'voice_description must be'),
])
async def test_fish_without_reference_rejects_bad_fields(env, change, message):
    body = {'type': 'speech', 'model': 'fish-drama-3', 'text': 'Hello.', **change}
    r = await env.c.post('/v1/jobs', json=body, headers=env.owner)
    assert r.status_code == 400 and message in r.text
    assert not await env.k.jobs.waiting()


async def test_fish_reference_rejects_description_and_missing_transcript(env):
    body = {**await fish_body(env), 'voice_description': 'deep voice'}
    r = await env.c.post('/v1/jobs', json=body, headers=env.owner)
    assert r.status_code == 400 and 'only without a reference voice' in r.text
    body = await fish_body(env)
    del body['voice_text']
    r = await env.c.post('/v1/jobs', json=body, headers=env.owner)
    assert r.status_code == 400 and 'exact transcript in voice_text' in r.text


async def talk_files(env):
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\0" * 64
    mp4 = b"\0\0\0\x18ftypmp42" + b"\0" * 64
    ids = {}
    for name, data, ctype in (("key.png", png, "image/png"), ("line.wav", wav, "audio/wav"),
                              ("clip.mp4", mp4, "video/mp4")):
        r = await env.c.post('/v1/files', files={'file': (name, data, ctype)}, headers=env.owner)
        ids[name] = r.json()['file_id']
    return ids


async def test_talking_video_sends_keyframe_and_audio_to_comfy(env):
    f = await talk_files(env)
    body = {'type': 'talking_video', 'prompt': 'Ethan says it was raining', 'image': f['key.png'],
            'audio': f['line.wav'], 'speaker': 'the bearded man', 'size': '576x1024'}
    job = (await env.c.post('/v1/jobs', json=body, headers=env.owner)).json()
    assert job['model'] == 'ltx-2.5' and job['kind'] == 'talking_video'
    await env.until(lambda: _state(env, job['id'], 'succeeded'))
    sent = env.comfy.jobs[job['id']]['body']
    assert sent['kind'] == 'talking_video' and set(sent['inputs']) == {'image', 'audio'}
    assert sent['params']['speaker'] == 'the bearded man' and isinstance(sent['params']['seed'], int)
    resync = {'type': 'talking_video', 'prompt': 'she talks', 'video': f['clip.mp4'], 'audio': f['line.wav']}
    job = (await env.c.post('/v1/jobs', json=resync, headers=env.owner)).json()
    await env.until(lambda: _state(env, job['id'], 'succeeded'))
    assert set(env.comfy.jobs[job['id']]['body']['inputs']) == {'video', 'audio'}
    models = (await env.c.get('/v1/models', headers=env.owner)).json()['data']
    ltx = next(m for m in models if m['id'] == 'ltx-2.5')
    assert 'talking_video' in ltx['capability'] and 'talking_video' in ltx['default_for']


@pytest.mark.parametrize('change, drop, message', [
    ({}, 'audio', 'audio is required'),
    ({}, 'image', 'image (the keyframe) or video'),
    ({'video': 'clip.mp4'}, None, 'not both'),
    ({'video': 'clip.mp4', 'strength': 0.6}, 'image', 'no mask or strength'),
    ({'video': 'clip.mp4', 'mask': 'key.png'}, 'image', 'no mask or strength'),
    ({'duration': 21}, None, 'at most 20 s'),
    ({'audio_start': -1}, None, 'audio_start must be >= 0'),
    ({'speaker': 'x' * 201}, None, 'speaker must be'),
    ({'prompt': ''}, None, 'prompt is required'),
    ({'size': '500x1000'}, None, None),     # rounded down to a multiple of 64, accepted
    ({'model': 'flux2-dev'}, None, "can't do talking_video"),
])
async def test_talking_video_validation(env, change, drop, message):
    f = await talk_files(env)
    body = {'type': 'talking_video', 'prompt': 'she laughs', 'image': f['key.png'], 'audio': f['line.wav']}
    body.update({k: f.get(v, v) for k, v in change.items()})
    body.pop(drop, None)
    r = await env.c.post('/v1/jobs', json=body, headers=env.owner)
    if message is None:
        assert r.status_code == 201
        return
    assert r.status_code == 400 and message in r.text, r.text
    assert not await env.k.jobs.waiting()


def test_talking_plan_covers_audio_and_respects_clip_length():
    from karspark.api_common import workflows
    plan = workflows().talking_plan
    p = plan({}, {"audio_s": 4.14})                       # S20's line: 99.4 frames -> 105 (8k+1)
    assert p["frames"] == 105 and p["seconds"] == 104 / 24 and p["seconds"] >= 4.14
    assert plan({"audio_start": 1.0}, {"audio_s": 2.0})["frames"] == 25
    assert plan({"duration": 2}, {"audio_s": 9.0})["frames"] == 49
    r = plan({"_resync": True}, {"audio_s": 9.0, "video_frames": 121, "video_fps": 24})
    assert r["frames"] == 121 and r["resync"]               # never past the end of the clip
    assert plan({"_resync": True}, {"audio_s": 1.0, "video_frames": 121, "video_fps": 25})["fps"] == 25
    with pytest.raises(workflows().WorkflowError):
        plan({}, {"audio_s": 20.5})
    with pytest.raises(workflows().WorkflowError):
        plan({"audio_start": 3}, {"audio_s": 3.1})


def test_talking_graph_freezes_audio_and_muxes_the_uploaded_track():
    from karspark.api_common import workflows
    ctx = {"job_dir": "/jobs/j", "run_id": "r", "out": "j/out"}
    g = workflows().build("talking_video", {"prompt": "hi", "seed": 3}, {"image": "j/in/i.png", "audio": "j/in/a.wav"}, ctx)
    by = {}
    for nid, n in g.items():
        by.setdefault(n["class_type"], []).append((nid, n["inputs"]))
    (mask_id, mask), = by["SolidMask"]
    assert mask["value"] == 0.0
    (_, noise), = by["SetLatentNoiseMask"]
    assert noise["mask"] == [mask_id, 0] and g[noise["samples"][0]]["class_type"] == "LTXVAudioVAEEncode"
    assert all(s["sampler_name"] == "euler" for _, s in by["KSamplerSelect"])
    (_, create), = by["CreateVideo"]
    assert g[create["audio"][0]]["class_type"] == "TrimAudioDuration"
    assert "LTXVEmptyLatentAudio" not in by and "LTXVAudioVAEDecode" not in by
    assert len(by["KarsparkSampler"]) == 2
    # a video re-sync: re-render between the clip's own first frame and its frame at the end of the audio
    ge = workflows().build("talking_video", {"prompt": "hi", "seed": 3}, {"video": "j/in/v.mp4", "audio": "j/in/a.wav"},
                           {**ctx, "talk": {"fps": 24.0, "frames": 105, "seconds": 104 / 24, "audio_start": 0.0}})
    picks = sorted(n["inputs"]["batch_index"] for n in ge.values() if n["class_type"] == "ImageFromBatch")
    assert picks == [0, 104] and sum(n["class_type"] == "LTXVAddGuide" for n in ge.values()) == 2
    assert "VAEEncode" not in {n["class_type"] for n in ge.values()}
    ge = workflows().build("talking_video", {"prompt": "hi", "seed": 3}, {"video": "j/in/v.mp4", "audio": "j/in/a.wav"},
                           {**ctx, "talk_size": (576, 1024)})
    assert {(n["inputs"]["width"], n["inputs"]["height"]) for n in ge.values()
            if n["class_type"] == "ImageScale"} == {(576, 1024)}


async def test_fish_batch_has_one_reservation_and_cancelled_lane_does_not_stop_peers(env):
    env.fish.hold = True
    body = await fish_body(env)
    response = await env.c.post('/v1/jobs/batch', json={
        'jobs': [{**body, 'text': f'Line {i}', 'seed': 11+i} for i in range(4)],
    }, headers=env.owner)
    assert response.status_code == 201, response.text
    ids = [job['id'] for job in response.json()['data']]
    await env.until(lambda: len(env.fish.batches) == 1)
    assert {job['job_id'] for job in env.fish.batches[0]} == set(ids)
    assert sorted(job['params']['seed'] for job in env.fish.batches[0]) == [11, 12, 13, 14]
    assert env.comfy.frees == 1
    image = (await env.c.post('/v1/jobs', json={'type': 'image', 'prompt': 'after group'}, headers=env.owner)).json()
    nstarts = len(env.runner.starts)
    r = await env.c.post(f'/v1/jobs/{ids[0]}/cancel', headers=env.owner)
    assert r.json()['state'] == 'cancelling'
    assert env.fish.jobs[ids[0]]['cancel']
    env.clock.advance(121)
    await env.k.sched.tick()
    assert not env.comfy.runs and len(env.runner.starts) == nstarts
    assert all(not env.fish.jobs[jid]['cancel'] for jid in ids[1:])
    env.fish.hold = False
    await env.until(lambda: _state(env, ids[0], 'cancelled'))
    for jid in ids[1:]:
        row = await env.until(lambda: _state(env, jid, 'succeeded'))
        assert len(row['outputs']) == 1
    await env.until(lambda: _state(env, image['id'], 'succeeded'))


async def test_fish_batch_does_not_group_incompatible_sampling_or_wait_for_more(env):
    body = await fish_body(env)
    r = await env.c.post('/v1/jobs/batch', json={
        'jobs': [{**body, 'text': f'Line {i}', 'temperature': .8 if i == 3 else .7} for i in range(4)],
    }, headers=env.owner)
    assert r.status_code == 201, r.text
    for job in r.json()['data']:
        await env.until(lambda: _state(env, job['id'], 'succeeded'))
    assert not env.fish.batches and len(env.fish.runs) == 4


async def test_all_cancelled_fish_lanes_force_stop_once(env):
    env.fish.hold = True
    body = await fish_body(env)
    response = await env.c.post('/v1/jobs/batch', json={'jobs': [body] * 4}, headers=env.owner)
    assert response.status_code == 201, response.text
    ids = [job['id'] for job in response.json()['data']]
    await env.until(lambda: len(env.fish.batches) == 1)
    nstarts = env.runner.starts.count('fish-drama-3:speech')
    for jid in ids:
        r = await env.c.post(f'/v1/jobs/{jid}/cancel', headers=env.owner)
        assert r.json()['state'] == 'cancelling'
    env.clock.advance(121)
    for jid in ids:
        await env.until(lambda: _state(env, jid, 'cancelled'))
    await env.until(lambda: env.k.engines.ready('fish-drama-3:speech'))
    assert env.runner.starts.count('fish-drama-3:speech') == nstarts + 1


async def test_fish_restart_only_follows_backend_lanes_actually_admitted(env):
    import httpx

    old = env.k.sched
    await old.stop()
    env.temp = 85  # no new work may start while we inspect adoption
    env.fish.hold = True
    body = await fish_body(env)
    response = await env.c.post('/v1/jobs/batch', json={'jobs': [body] * 4}, headers=env.owner)
    assert response.status_code == 201, response.text
    ids = [job['id'] for job in response.json()['data']]
    for jid in ids:
        job = await env.k.jobs.get(jid)
        await env.k.jobs.set(jid, "running", actor="test", attempts=1, started=env.clock())
        if jid in ids[:2]:
            env.fish.handle(httpx.Request("POST", "http://fish/v1/run", json=env.k.workers._media_body(job)))
    env.k.sched = type(old)(old.cfg, old.db, old.jobs, old.files, old.engines, old.log,
                            old.bus, old.keys, old.workers, old.clock, old.tick_s, old.thermal)
    await env.k.sched.start(adopt=True)
    assert set(env.k.sched.runs) == set(ids[:2])
    for jid in ids[2:]:
        assert await _state(env, jid, "queued")
    assert env.comfy.frees == 0
    env.fish.hold = False
    for jid in ids[:2]:
        await env.until(lambda: _state(env, jid, "succeeded"))
    assert not env.fish.batches and len(env.fish.runs) == 2
