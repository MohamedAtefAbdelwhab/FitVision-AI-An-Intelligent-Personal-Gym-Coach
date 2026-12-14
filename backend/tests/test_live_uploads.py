"""Security and lifecycle tests for temporary live-video uploads."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import live_uploads


class LiveUploadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.directory_patch = patch.object(live_uploads, "upload_directory", return_value=self.directory)
        self.directory_patch.start()

    def tearDown(self) -> None:
        self.directory_patch.stop()
        self.temp.cleanup()

    def create_upload(self) -> str:
        path = self.directory / f"{'a' * 32}.mp4"
        path.write_bytes(b"test video")
        return live_uploads.register_upload(path, "user-a")

    def test_claim_is_owner_bound_single_use_and_deletes_file(self) -> None:
        upload_id = self.create_upload()
        video_path = self.directory / f"{upload_id}.mp4"

        with self.assertRaisesRegex(ValueError, "another user"):
            live_uploads.claim_upload(upload_id, "user-b")
        self.assertTrue(video_path.exists())

        claim = live_uploads.claim_upload(upload_id, "user-a")
        with self.assertRaisesRegex(ValueError, "already being analyzed"):
            live_uploads.claim_upload(upload_id, "user-a")
        claim.close()
        self.assertFalse(video_path.exists())
        self.assertFalse((self.directory / f"{upload_id}.live.json").exists())

    def test_expired_upload_is_removed(self) -> None:
        upload_id = self.create_upload()
        metadata_path = self.directory / f"{upload_id}.live.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["expires_at"] = time.time() - 1
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        live_uploads.cleanup_expired_uploads()

        self.assertFalse(metadata_path.exists())
        self.assertFalse((self.directory / f"{upload_id}.mp4").exists())

    def test_invalid_upload_id_never_resolves_a_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "reference is invalid"):
            live_uploads.claim_upload("../../outside", "user-a")


if __name__ == "__main__":
    unittest.main()
