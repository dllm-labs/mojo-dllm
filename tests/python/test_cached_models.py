from __future__ import annotations

import os
from pathlib import Path

import pytest

from launcher.hub import Hub, cached_repos
from launcher.models import list_cached, quant_of
from launcher.verified import VerifiedStore

# Spread-out values: two directories made microseconds apart never decide the order by chance.
OLD_MTIME, NEW_MTIME = 1_000_000_000, 1_700_000_000


def _snapshot(cache: Path, repo: str, rev: str, name: str, mtime: float, content: bytes = b"12345") -> Path:
    # Copied from _snapshot in test_hub_cache.py:18; change both together.
    owner, _, model = repo.partition("/")
    snap = cache / f"models--{owner}--{model}" / "snapshots" / rev
    blob = cache / f"models--{owner}--{model}" / "blobs" / f"blob-{rev}-{name}"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(content)
    snap.mkdir(parents=True, exist_ok=True)
    link = snap / name
    link.symlink_to(blob)
    # _snapshots sorts on the mtime of the snapshot directory, so that is the one to set, after the link
    # exists (creating the link moves it). The blob's own mtime plays no part.
    os.utime(snap, (mtime, mtime))
    return link


def test_cached_repos_lists_the_model_repositories(tmp_path: Path) -> None:
    _snapshot(tmp_path, "o/r", "rev1", "m.Q4_K_M.gguf", OLD_MTIME)
    _snapshot(tmp_path, "a/b", "rev1", "m.Q6_K.gguf", OLD_MTIME)
    (tmp_path / "datasets--x--y").mkdir()
    assert cached_repos(tmp_path) == ["a/b", "o/r"]
    assert cached_repos(tmp_path / "missing") == []


@pytest.mark.parametrize(
    ("filename", "quant"),
    [
        ("LLaDA-8B-Instruct.Q4_K_M.gguf", "Q4_K_M"),
        ("Dream-v0-Instruct-7B-Q4_K_M.gguf", "Q4_K_M"),
        ("m.q4_k_m.gguf", "Q4_K_M"),
        ("m.Q8_0.gguf", "Q8_0"),
        ("x-IQ4_XS.gguf", "IQ4_XS"),
        ("model-f16.gguf", "F16"),
        ("a/b/m.Q6_K.gguf", "Q6_K"),
        ("tiny.gguf", "?"),
    ],
)
def test_quant_of_reads_the_quant_from_the_file_name(filename: str, quant: str) -> None:
    assert quant_of(filename) == quant


def test_list_cached_gives_one_entry_per_file_from_the_newest_revision(tmp_path: Path, store: VerifiedStore) -> None:
    # The newer snapshot is created first, so neither creation order nor name order can give the answer.
    new = _snapshot(tmp_path, "o/r", "a-new", "m.Q4_K_M.gguf", NEW_MTIME, b"1234567890")
    _snapshot(tmp_path, "o/r", "z-old", "m.Q4_K_M.gguf", OLD_MTIME, b"123")
    _snapshot(tmp_path, "o/r", "z-old", "m.Q8_0.gguf", OLD_MTIME)
    _snapshot(tmp_path, "a/b", "rev1", "tiny.gguf", OLD_MTIME)

    models = list_cached(Hub(tmp_path, offline=True), store)

    assert [(m.repo, m.filename, m.quant) for m in models] == [
        ("a/b", "tiny.gguf", "?"),
        ("o/r", "m.Q4_K_M.gguf", "Q4_K_M"),
        ("o/r", "m.Q8_0.gguf", "Q8_0"),
    ]
    q4 = models[1]
    assert q4.path == new
    assert q4.size == 10


def test_list_cached_reports_which_files_were_verified(tmp_path: Path, store: VerifiedStore) -> None:
    checked = _snapshot(tmp_path, "o/r", "rev1", "m.Q4_K_M.gguf", OLD_MTIME)
    _snapshot(tmp_path, "o/r", "rev1", "m.Q6_K.gguf", OLD_MTIME)
    store.record(checked, "x")

    verified = {m.filename: m.verified for m in list_cached(Hub(tmp_path, offline=True), store)}

    assert verified == {"m.Q4_K_M.gguf": True, "m.Q6_K.gguf": False}


class _RemoteListingHub(Hub):
    """An online hub: list_files names what the remote repo holds, cached or not. No network is used."""

    def __init__(self, cache_dir: Path, remote: dict[str, int]) -> None:
        super().__init__(cache_dir, offline=False)
        self.remote = remote

    def list_files(self, repo: str) -> dict[str, int]:
        return dict(self.remote)


def test_list_cached_leaves_out_a_listed_file_that_is_not_in_the_cache(tmp_path: Path, store: VerifiedStore) -> None:
    cached = _snapshot(tmp_path, "o/r", "rev1", "m.Q4_K_M.gguf", OLD_MTIME)
    hub = _RemoteListingHub(tmp_path, {"m.Q4_K_M.gguf": 5, "m.Q8_0.gguf": 9})

    assert [(m.filename, m.path) for m in list_cached(hub, store)] == [("m.Q4_K_M.gguf", cached)]
