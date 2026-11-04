"""Pinned-release and cache-integrity tests with synthetic files only."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import download_models


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.name='models_onnx/test.onnx'
        self.path=self.root/self.name
        self.path.parent.mkdir(parents=True)
        self.payload=b'approved-artifact-fixture'
        self.manifest=dict(repo_id='owner/models',revision='a'*40,
            files={self.name:dict(source='hub',sha256=hashlib.sha256(self.payload).hexdigest())})
        for p in [patch.object(download_models,'BASE_DIR',self.root),
                  patch.object(download_models,'read_manifest',return_value=self.manifest)]:
            p.start();self.addCleanup(p.stop)

    def test_valid_cache_does_not_download(self):
        self.path.write_bytes(self.payload)
        with patch.object(download_models,'hf_hub_download') as download:
            download_models.download_all()
        download.assert_not_called()

    def test_corrupt_cache_fails_without_silent_overwrite(self):
        self.path.write_bytes(b'wrong-model')
        with self.assertRaisesRegex(RuntimeError,'integrity'):
            download_models.download_all()

    def test_download_uses_pinned_revision_and_checks_hash(self):
        with patch.object(download_models,'hf_hub_download',side_effect=lambda **_:self.path.write_bytes(self.payload)) as download:
            download_models.download_all()
        self.assertEqual(download.call_args.kwargs['revision'],'a'*40)
        self.path.unlink()
        with patch.object(download_models,'hf_hub_download',side_effect=lambda **_:self.path.write_bytes(b'bad')):
            with self.assertRaisesRegex(RuntimeError,'manifest'):
                download_models.download_all()

    def test_missing_bundled_asset_never_downloads(self):
        self.manifest['files'][self.name]['source']='bundled'
        with patch.object(download_models,'hf_hub_download') as download:
            with self.assertRaises(FileNotFoundError):
                download_models.download_all()
        download.assert_not_called()


if __name__=='__main__':
    unittest.main()
