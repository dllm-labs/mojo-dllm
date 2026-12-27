from __future__ import annotations

import errno
import re
import time
import tomllib
from pathlib import Path

import httpx2
from huggingface_hub import constants, file_download, set_client_factory
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError
from huggingface_hub.utils._http import default_client_factory
import pytest

from launcher.errors import LauncherError
from launcher.hub import Hub, _hub_errors

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "error",
    [
        httpx2.ConnectError("connection refused"),
        httpx2.ReadTimeout("timed out"),
    ],
    ids=["connect", "timeout"],
)
def test_network_failures_name_the_offline_flag(error: Exception) -> None:
    with pytest.raises(LauncherError) as e:
        with _hub_errors("a/b"):
            raise error
    assert "could not reach Hugging Face for a/b" in str(e.value)
    assert "--offline" in str(e.value)


def _response(status: int) -> httpx2.Response:
    return httpx2.Response(status, request=httpx2.Request("GET", "https://huggingface.co/api/x"))


def _raised(error: Exception) -> str:
    with pytest.raises(LauncherError) as e:
        with _hub_errors("a/b", cache_dir=Path("/cache/hub")):
            raise error
    return str(e.value)


def test_a_gated_repo_names_the_token_and_not_the_network() -> None:
    msg = _raised(GatedRepoError("gated", response=_response(403)))
    assert "a/b is gated" in msg and "HF_TOKEN" in msg and "--offline" not in msg


def test_a_missing_repo_says_it_was_not_found() -> None:
    msg = _raised(RepositoryNotFoundError("gone", response=_response(404)))
    assert "was not found" in msg and "--offline" not in msg


@pytest.mark.parametrize("status", [401, 404, 500, 503])
def test_an_http_status_error_reports_its_status_code(status: int) -> None:
    msg = _raised(HfHubHTTPError("boom", response=_response(status)))
    assert f"HTTP {status}" in msg and "a/b" in msg and "--offline" not in msg


def test_a_full_disk_names_the_cache_and_not_the_network() -> None:
    msg = _raised(OSError(errno.ENOSPC, "No space left on device"))
    assert "cannot write to /cache/hub" in msg and "No space left on device" in msg
    assert "network" not in msg and "--offline" not in msg


def test_a_read_only_cache_names_the_cache() -> None:
    msg = _raised(PermissionError(errno.EACCES, "Permission denied"))
    assert "cannot write to /cache/hub" in msg and "Permission denied" in msg


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch):
    """Answer huggingface_hub's requests from a function, so hf_hub_download runs without a socket."""
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)  # its retries back off for seconds
    yield lambda handler: set_client_factory(lambda: httpx2.Client(transport=httpx2.MockTransport(handler)))
    set_client_factory(default_client_factory)


def _answers(status: int):
    return lambda request: httpx2.Response(status, request=request)


def _fails(error: type[httpx2.RequestError], text: str):
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise error(text, request=request)

    return handler


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (_answers(503), "Hugging Face answered HTTP 503 for a/b: "),
        (_fails(httpx2.ReadTimeout, "timed out"), "could not reach Hugging Face for a/b: timed out\n"),
        (_fails(httpx2.ConnectError, "refused"), "could not reach Hugging Face for a/b: refused\n"),
        # A 200 without the hub's headers: a proxy's page, or a wrong HF_ENDPOINT.
        (_answers(200), "could not reach Hugging Face for a/b: Response from "),
    ],
    ids=["503", "timeout", "refused", "not-the-hub"],
)
def test_a_failed_request_for_the_file_is_not_a_disk_error(transport, tmp_path: Path, handler, expected: str) -> None:
    # The real hf_hub_download wraps each of these in LocalEntryNotFoundError, a FileNotFoundError.
    transport(handler)
    with pytest.raises(LauncherError) as e:
        Hub(tmp_path).download("a/b", "m.gguf")
    assert str(e.value).startswith(expected), str(e.value)
    assert "cannot write to" not in str(e.value)


def _serves_a_file(request: httpx2.Request) -> httpx2.Response:
    headers = {"X-Repo-Commit": "c" * 40, "ETag": f'"{"e" * 64}"', "Content-Length": "4"}
    return httpx2.Response(200, headers=headers, request=request)


def test_a_disk_that_fills_during_the_download_names_the_cache(
    transport, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write_to_a_full_disk(*args: object, **kwargs: object) -> None:
        with open("/dev/full", "wb", buffering=0) as full:  # the kernel answers ENOSPC
            full.write(b"data")

    transport(_serves_a_file)
    monkeypatch.setattr(file_download, "http_get", write_to_a_full_disk)
    with pytest.raises(LauncherError) as e:
        Hub(tmp_path).download("a/b", "m.gguf")
    assert str(e.value).startswith(f"cannot write to {tmp_path} for a/b: No space left on device\n"), str(e.value)


def test_a_cache_that_cannot_be_written_names_the_cache(transport, tmp_path: Path) -> None:
    transport(_serves_a_file)
    (tmp_path / "file").write_text("")
    cache = tmp_path / "file" / "hub"  # under a file, so no user can create it, root included
    with pytest.raises(LauncherError) as e:
        Hub(cache).download("a/b", "m.gguf")
    assert str(e.value).startswith(f"cannot write to {cache} for a/b: Not a directory\n"), str(e.value)


def test_a_file_the_system_cannot_find_is_still_a_disk_error() -> None:
    # LocalEntryNotFoundError is a FileNotFoundError too; the operating system's own stays with the disk.
    msg = _raised(FileNotFoundError(errno.ENOENT, "No such file or directory"))
    assert "cannot write to /cache/hub" in msg


def test_a_missing_copy_with_no_cause_gives_the_hubs_own_reason() -> None:
    msg = _raised(LocalEntryNotFoundError("no copy in the cache"))
    assert msg.startswith("could not reach Hugging Face for a/b: no copy in the cache\n")


def test_other_exceptions_pass_through() -> None:
    with pytest.raises(KeyError):
        with _hub_errors("a/b"):
            raise KeyError("x")


def test_the_test_group_pins_the_hub_version_the_script_uses() -> None:
    script = (ROOT / "mojo-dllm").read_text()
    in_script = re.search(r'"(huggingface-hub==[^"]+)"', script)
    assert in_script is not None, "mojo-dllm has no huggingface-hub pin"
    group = tomllib.loads((ROOT / "pyproject.toml").read_text())["dependency-groups"]["test"]
    assert in_script.group(1) in group
