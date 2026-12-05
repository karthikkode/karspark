import sqlite3

from karspark.db import DB, SCHEMA


async def test_artifact_expiry_migrates_existing_job_history(tmp_path):
    path = tmp_path / "karspark.db"
    old_schema = SCHEMA.replace("  artifacts_expired_at REAL,\n", "")
    with sqlite3.connect(path) as old:
        old.executescript(old_schema)
        old.execute("INSERT INTO jobs (id, key_id, project, kind, model, params, priority, state, created, enqueued, finished) "
                    "VALUES ('job_0000000000000000', 'key_x', 'owner', 'image', 'flux2-dev', '{}', 0, 'succeeded', 1, 1, 2)")
    old.close()

    db = await DB(path).open()
    try:
        row = await db.one("SELECT state, finished, artifacts_expired_at FROM jobs")
        assert row == {"state": "succeeded", "finished": 2, "artifacts_expired_at": None}
        await db.record_artifact_expiry(["job_0000000000000000"], 3)
        row = await db.one("SELECT finished, artifacts_expired_at FROM jobs")
        assert row == {"finished": 2, "artifacts_expired_at": 3}
    finally:
        await db.close()
