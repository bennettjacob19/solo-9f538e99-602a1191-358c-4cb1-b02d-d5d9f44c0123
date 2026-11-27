"""Integrity verification against publish-time byte material.

Covers the equal-length volume rewrite scenario: registered hot ranges and
trials must be checked against SHA-256 material recorded at publication,
corruption must yield a pre-body error (or an interrupted stream once body
bytes have started), intact ranges of the same body must keep working, and
legacy volumes without range digests are audited via product_sha256 and
backfilled.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from artifact_repo.serving import (
    ServeStats,
    VERIFY_BLOCK,
    iter_product_bytes,
    verify_product_range,
)
from artifact_repo.store import BodyIntegrityError, Repo
from artifact_repo.web import create_app


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class IntegrityBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repo(self.tmp.name)
        # Four equal shards; registered ranges include two disjoint ranges in
        # shard 1's single body and one cross-boundary range.
        self.parts = [bytes([65 + i]) * 4096 for i in range(4)]
        for n, p in enumerate(self.parts, 1):
            self.repo.store_shard(n, io.BytesIO(p))
        self.product = b"".join(self.parts)
        self.manifest = "\n".join(
            f"{n} {sha(p)}" for n, p in enumerate(self.parts, 1)
        )
        self.hot = "16 64 1\n2048 128 1\n4090 20 2\n"
        self.release = self.repo.publish(
            manifest_text=self.manifest,
            hot_ranges_text=self.hot,
            max_write=0,
        ).release
        self.app = create_app(self.repo)
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def body_path(self, index: int = 0) -> str:
        return self.repo.body_path_for(self.release.segments[index].body_id)

    def tamper(self, abs_offset: int, new_bytes: bytes, body_index: int = 0):
        path = self.repo.body_path_for(
            self.release.segments[body_index].body_id
        )
        with open(path, "r+b") as fh:
            fh.seek(abs_offset)
            fh.write(new_bytes)

    def strip_range_digests(self):
        conn = sqlite3.connect(self.repo.db_path)
        try:
            rows = conn.execute("SELECT id, hot_checks_json FROM releases").fetchall()
            for rid, raw in rows:
                checks = [
                    {k: v for k, v in c.items() if k != "sha256"}
                    for c in json.loads(raw)
                ]
                conn.execute(
                    "UPDATE releases SET hot_checks_json=? WHERE id=?",
                    (json.dumps(checks), rid),
                )
            conn.commit()
        finally:
            conn.close()


class PublishMaterialTests(IntegrityBase):
    def test_hot_ranges_store_publish_time_sha256(self):
        self.assertEqual(len(self.release.hot_checks), 3)
        for check in self.release.hot_checks:
            self.assertRegex(check["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            self.release.hot_checks[0]["sha256"],
            sha(self.product[16:80]),
        )
        self.assertEqual(
            self.release.hot_checks[1]["sha256"],
            sha(self.product[2048:2176]),
        )

    def test_api_state_exposes_range_digests(self):
        data = self.client.get("/api/state").get_json()
        self.assertTrue(all(c.get("sha256") for c in data["active"]["hot_checks"]))


class CorruptRangeDownloadTests(IntegrityBase):
    def test_corrupt_registered_range_returns_500_without_bad_bytes(self):
        marker = b"ZZTAMPER"
        self.tamper(20, marker)  # inside range 16+64
        resp = self.client.get(
            "/artifact/current", headers={"Range": "bytes=16-79"}
        )
        self.assertEqual(resp.status_code, 500)
        self.assertNotIn(marker, resp.data)
        self.assertEqual(resp.headers.get("X-Release-Id"), str(self.release.id))
        self.assertIn("完整性核验失败", resp.get_data(as_text=True))

    def test_intact_registered_range_same_body_still_downloads(self):
        self.tamper(20, b"ZZTAMPER")  # only inside the first range
        # Second range lives in the exact same body file but stays intact.
        resp = self.client.get(
            "/artifact/current", headers={"Range": "bytes=2048-2175"}
        )
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp.data, self.product[2048:2176])

    def test_cross_boundary_range_unaffected_by_other_corruption(self):
        self.tamper(20, b"ZZTAMPER")
        resp = self.client.get(
            "/artifact/current", headers={"Range": "bytes=4090-4109"}
        )
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp.data, self.product[4090:4110])

    def test_whole_product_verified_against_product_sha256(self):
        self.tamper(100, b"x" * 4)
        resp = self.client.get("/artifact/current")
        self.assertEqual(resp.status_code, 500)

    def test_pins_released_after_integrity_failure(self):
        self.tamper(20, b"ZZTAMPER")
        resp = self.client.get(
            "/artifact/current", headers={"Range": "bytes=16-79"}
        )
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(self._pins(), 0)

    def _pins(self):
        return self.repo.get_active_release().pinned_readers


class TrialVerdictTests(IntegrityBase):
    def test_trial_reports_failure_reason_and_actual_release(self):
        self.tamper(20, b"ZZTAMPER")
        resp = self.client.get("/verify?start=16&length=64")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_data(as_text=True)
        self.assertIn("校验未通过", body)
        self.assertIn("实际响应的发布号", body)
        self.assertIn(f'id="served-release">#{self.release.id}<', body)
        self.assertIn("原因说明", body)
        self.assertIn("SHA-256", body)
        # The old false-pass phrase must not lead to a green verdict.
        self.assertNotIn('class="msg ok" id="verdict-banner"', body)

    def test_trial_intact_range_passes_with_release_number(self):
        resp = self.client.get("/verify?start=2048&length=128")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_data(as_text=True)
        self.assertIn("校验通过", body)
        self.assertIn("收到的字节与本地成品快照一致", body)
        self.assertIn(f'id="served-release">#{self.release.id}<', body)

    def test_repeated_corrupt_trials_do_not_leak_pins(self):
        self.tamper(20, b"ZZTAMPER")
        for _ in range(3):
            resp = self.client.get("/verify?start=16&length=64")
            self.assertEqual(resp.status_code, 200)
        self.assertEqual(self.repo.get_release(self.release.id).pinned_readers, 0)


class LegacyMaterialTests(IntegrityBase):
    def test_healthy_legacy_release_is_audited_and_backfilled(self):
        self.strip_range_digests()
        legacy = self.repo.get_release(self.release.id)
        self.assertNotIn("sha256", legacy.hot_checks[0])

        resp = self.client.get(
            "/artifact/current", headers={"Range": "bytes=2048-2175"}
        )
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp.data, self.product[2048:2176])

        backfilled = self.repo.get_release(self.release.id)
        self.assertTrue(all(c.get("sha256") for c in backfilled.hot_checks))
        self.assertEqual(
            backfilled.hot_checks[1]["sha256"], sha(self.product[2048:2176])
        )

    def test_corrupt_legacy_release_explains_and_allows_new_publish(self):
        self.strip_range_digests()
        self.tamper(3000, b"\xab\xcd\xef\x00")
        with self.assertRaises(BodyIntegrityError) as ctx:
            self.repo.ensure_range_materials(self.release.id)
        self.assertIn("成品 SHA-256", str(ctx.exception))

        resp = self.client.get(
            "/artifact/current", headers={"Range": "bytes=16-79"}
        )
        self.assertEqual(resp.status_code, 500)

        trial = self.client.get("/verify?start=16&length=64")
        self.assertEqual(trial.status_code, 200)
        self.assertIn("整品核对未通过", trial.get_data(as_text=True))

        # Publishing a brand new version must keep working.
        new_payload = b"new-version-bytes" * 100
        self.repo.store_shard(1, io.BytesIO(new_payload))
        result = self.repo.publish(
            manifest_text=f"1 {sha(new_payload)}",
            hot_ranges_text="",
            max_write=0,
        )
        served = self.client.get("/artifact/current")
        self.assertEqual(served.status_code, 200)
        self.assertEqual(served.data, new_payload)
        self.assertEqual(self.repo.active_release_id(), result.release.id)

    def test_restart_sweep_backfills_healthy_legacy_volume(self):
        self.strip_range_digests()
        reopened = Repo(self.tmp.name)
        active = reopened.get_active_release()
        self.assertTrue(all(c.get("sha256") for c in active.hot_checks))


class ReadDisciplineTests(IntegrityBase):
    def test_two_passes_only_over_interval_and_one_mib_blocks(self):
        # One large registered range on a body much bigger than the range.
        big = os.urandom(3 * 1024 * 1024 + 17)
        self.repo.store_shard(1, io.BytesIO(big))
        self.repo.publish(
            manifest_text=f"1 {sha(big)}",
            hot_ranges_text="100 2097152 1",
            max_write=0,
        )
        app = create_app(self.repo)
        client = app.test_client()

        real_open = open
        state = {"bytes": 0, "opens": 0, "cur": 0, "max_cur": 0, "max_read": 0}

        class Counting:
            def __init__(self, path, *a, **k):
                self._f = real_open(path, *a, **k)
                state["opens"] += 1
                state["cur"] += 1
                state["max_cur"] = max(state["max_cur"], state["cur"])

            def read(self, n=-1):
                block = self._f.read(n)
                state["bytes"] += len(block)
                state["max_read"] = max(state["max_read"], len(block))
                return block

            def seek(self, *a):
                return self._f.seek(*a)

            def close(self):
                state["cur"] -= 1
                self._f.close()

            def __enter__(self):
                return self

            def __exit__(self, *e):
                self.close()

        def counting_open(path, *a, **k):
            return Counting(path, *a, **k)

        length = 2 * 1024 * 1024
        with mock.patch("artifact_repo.serving.open", counting_open):
            resp = client.get(
                "/artifact/current",
                headers={"Range": f"bytes=100-{100 + length - 1}"},
            )
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp.data, big[100:100 + length])
        # Exactly two interval-sized passes.
        self.assertEqual(state["bytes"], 2 * length)
        self.assertEqual(state["opens"], 2)
        self.assertLessEqual(state["max_cur"], 1)
        self.assertLessEqual(state["max_read"], VERIFY_BLOCK)
        self.assertEqual(VERIFY_BLOCK, 1024 * 1024)


class ProofGateTests(IntegrityBase):
    def test_changed_second_block_is_never_yielded(self):
        big = os.urandom(3 * 1024 * 1024 + 9)
        self.repo.store_shard(1, io.BytesIO(big))
        start, length = 0, 2 * 1024 * 1024 + 5
        release = self.repo.publish(
            manifest_text=f"1 {sha(big)}",
            hot_ranges_text=f"{start} {length} 1",
            max_write=0,
        ).release
        proof = verify_product_range(
            self.repo, release, start, length, release.hot_checks[0]["sha256"]
        )
        # Tamper inside the second 1 MiB proof block after pass one.
        target = start + 1024 * 1024 + 777
        path = self.repo.body_path_for(release.segments[0].body_id)
        with open(path, "r+b") as fh:
            fh.seek(target)
            fh.write(b"\xff")

        stats = ServeStats()
        out = bytearray()
        with self.assertRaises(BodyIntegrityError):
            for chunk in iter_product_bytes(
                self.repo,
                release,
                start,
                length,
                stats,
                block_proofs=proof.block_digests,
            ):
                out.extend(chunk)
        # Only the first verified block was released, byte-exact.
        self.assertEqual(len(out), 1024 * 1024)
        self.assertEqual(bytes(out), big[start : start + 1024 * 1024])


if __name__ == "__main__":
    unittest.main()
