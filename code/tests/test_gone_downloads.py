"""A download whose server answers that the file is not there (HTTP 404, 410): no dropped connection, so not "check
your internet connection" or "start again", but that the address no longer exists and an update of Spellcast3D brings
the new one - in one wording (install/models.py gone_words) for every pinned download the installer and the hub make.
No test here uses the network."""

from __future__ import annotations

import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from spellcast import certs, model_downloads
from spellcast.install import components, models, sdcpp
from spellcast.install.runner import Ctx, InstallError, Output

SHA = "0" * 64


def _gone(code: int = 404) -> models.NotServed:
    return models.NotServed(f"file.bin: the server answered HTTP {code} for https://example.invalid/file.bin", code)


def _says_gone(reason: str, what: str) -> None:
    """The artist's words for an address that no longer exists, about `what`, with the server's answer and the log."""
    assert reason.startswith(f"The download address of {what} no longer exists")
    assert "Starting again will not help" in reason
    assert ("tools\\update.bat" if sys.platform == "win32" else "tools/update.sh") in reason
    assert "HTTP 404" in reason and reason.endswith(components.LOG_HINT)
    assert "internet connection" not in reason and "interrupted" not in reason


def _ctx() -> Ctx:
    out = Output(transient=False)
    out.line = lambda text="": None         # type: ignore[method-assign]
    return Ctx(out=out, dry_run=False, base_python=Path(sys.executable))


def test_the_wording_is_decided_in_one_place() -> None:
    words = models.gone_words("MoGe-2's AI model", "model.pt: the server answered HTTP 404 for https://x/model.pt")
    updater = "tools\\update.bat" if sys.platform == "win32" else "tools/update.sh"
    assert words == ("The download address of MoGe-2's AI model no longer exists: the server answered that the file "
                     "is not there (model.pt: the server answered HTTP 404 for https://x/model.pt). Starting again "
                     f"will not help; updating Spellcast3D ({updater}) brings the new address.")
    assert _gone(404).gone and _gone(410).gone and not _gone(403).gone and not _gone(401).gone


@pytest.mark.parametrize("code", [404, 410])
def test_a_file_that_is_not_there_is_said_after_one_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            code: int) -> None:
    """Both of the installer's downloaders: a file (download_file) and a GitHub archive (download_code)."""
    asked: list[str] = []

    def urlopen(request: Any, timeout: float) -> Any:
        asked.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, code, "Gone", None, None)     # type: ignore[arg-type]

    monkeypatch.setattr(certs, "urlopen", urlopen)
    monkeypatch.setattr(models.time, "sleep", lambda s: pytest.fail("waited to try again"))
    with pytest.raises(models.NotServed) as e:
        models.download_file("http://127.0.0.1:9/file.bin", tmp_path / "file.bin", 10, SHA, lambda line: None)
    assert e.value.gone and asked == ["http://127.0.0.1:9/file.bin"]
    with pytest.raises(models.NotServed) as e:
        models.download_code("http://127.0.0.1:9/archive.zip", "a-b/", SHA, tmp_path / "code", "b's code",
                             lambda line: None)
    assert e.value.gone and f"HTTP {code}" in str(e.value) and asked[-1] == "http://127.0.0.1:9/archive.zip"
    assert not (tmp_path / "code.zip").exists()


def test_the_installers_words_for_it_and_the_others_keep_theirs() -> None:
    _says_gone(components._download_error(_gone(), "a file", "Check your internet connection.").reason, "a file")
    for other in (_gone(403), OSError("timed out"), OSError(28, "No space left on device")):
        assert components._download_error(other, "a file", "Check your internet connection.").reason \
            == "Check your internet connection."
    refused = certs.Refused(certs.refused_words("huggingface.co"))
    assert components._download_error(refused, "a file", "Check your internet connection.").reason == str(refused)


def test_every_pinned_download_of_the_installer_says_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(*args: Any, **kwargs: Any) -> None:
        raise _gone()

    # a Linux wheel (install/wheels.py)
    monkeypatch.setattr(components.prebuilt, "fetch", gone)
    with pytest.raises(InstallError) as failed:
        components.fetch_wheels(_ctx(), ("flash_attn",), "TriFlow")
    _says_gone(failed.value.reason, "a package of TriFlow")

    # MoGe-2's file
    monkeypatch.setattr(components.Pixal3D, "missing_files", lambda self: ["MoGe-2"])
    monkeypatch.setattr(models, "fetch_moge", gone)
    with pytest.raises(InstallError) as failed:
        components.Pixal3D()._fetch_moge(_ctx(), until=1.0)
    _says_gone(failed.value.reason, "MoGe-2's AI model")

    # the AI models of the retopology tools and of Qwen-Image (download_file)
    monkeypatch.setattr(models, "download_file", gone)
    for tool in (components.Triflow(), components.Lato2(), components.Qwen()):
        first = next(iter(tool.manifest))
        monkeypatch.setattr(type(tool), "missing_files", lambda self, first=first: [first])
        monkeypatch.setattr(type(tool), "unverified", lambda self: [])
        monkeypatch.setattr(type(tool), "_check_present", lambda self, ctx: None)
        monkeypatch.setattr(type(tool), "_seed_models", lambda self, ctx: None)
        with pytest.raises(InstallError) as failed:
            tool._fetch_models(_ctx(), until=1.0)
        _says_gone(failed.value.reason, f"an AI model file of {tool.title}")

    # Qwen-Image's engine (stable-diffusion.cpp's zip)
    monkeypatch.setattr(sdcpp, "runtime_missing", lambda folder=None: ["stable-diffusion.dll"])
    monkeypatch.setattr(sdcpp, "on_this_pc", lambda archive: True)
    monkeypatch.setattr(sdcpp, "fetch", gone)
    with pytest.raises(InstallError) as failed:
        components.Qwen()._install_runtime(_ctx(), until=0.1)
    _says_gone(failed.value.reason, f"a file of {components.Qwen.title}'s runtime")


def test_the_hubs_downloads_say_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hi3D's, Direct3D-V3's and the Images stage's optional models: the download script's exit code for it."""
    from spellcast.launchers import qwen_download

    monkeypatch.setattr(models, "download_file", lambda *a: (_ for _ in ()).throw(_gone(410)))
    assert qwen_download.download_one(tmp_path, "file.bin", (10, SHA), "https://x/file.bin") \
        == qwen_download.EXIT_GONE
    hi3d = model_downloads.BackgroundDownload("hi3d", "Q4_K_M", tmp_path, log_file=tmp_path / "hi3d-download.log")
    assert hi3d._exit_error(model_downloads.EXIT_GONE) == (
        f"{models.gone_words('a file of ' + hi3d.spec.says())} The details are in code/logs/hi3d-download.log.")
    assert "another try would change nothing" in str(hi3d._exit_error(model_downloads.EXIT_NOT_SERVED))


class _EndsOn(Ctx):
    """Runs nothing: the command ends with `ending` as its last lines, and fails."""

    def __init__(self, ending: list[str]) -> None:
        super().__init__(Output(transient=False), False, Path(sys.executable))
        self.out.line = lambda text="": None    # type: ignore[method-assign]
        self.ending = ending

    def run(self, argv: list[str], *, cwd: Path, env: dict[str, str], fail: str,
            notes: tuple[tuple[str, str], ...] = (), on_line: Any = None) -> None:
        self._tail.clear()
        self._tail.extend(self.ending)
        raise InstallError(fail)


HF_ANSWERS = [
    "Revision Not Found for url: https://huggingface.co/api/models/TencentARC/Pixal3D/revision/main.",
    "Repository Not Found for url: https://huggingface.co/api/models/TencentARC/Pixal3D/revision/main.",
]


@pytest.mark.parametrize("answer", HF_ANSWERS)
def test_pixal3ds_installer_stopping_on_the_hubs_not_found_says_it(monkeypatch: pytest.MonkeyPatch,
                                                                    answer: str) -> None:
    """install.py's HuggingFace download ends on huggingface_hub's words for a repository, revision or file that is
    not there: no interrupted download."""
    monkeypatch.setattr(components.Pixal3D, "missing_files", lambda self: ["Pixal3D"])
    monkeypatch.setattr(models, "partial_download_bytes", lambda folder: 0)
    ending = ["  Downloading TencentARC/Pixal3D...",
              "  Download interrupted (attempt 3/3): 404 Client Error. (Request ID: Root=1-abc)", "", answer,
              "[ERROR] Failed to download TencentARC/Pixal3D after 3 attempts. Progress is kept - re-run install.py "
              "to continue."]
    with pytest.raises(InstallError) as failed:
        components.Pixal3D()._download_models(_EndsOn(ending), "--models-only", until=1.0)
    reason = failed.value.reason
    assert reason.startswith("The download address of Pixal3D's AI models no longer exists")
    assert f"({answer.rstrip('.')})" in reason and "Starting again will not help" in reason
    assert reason.endswith(components.LOG_HINT) and "interrupted" not in reason
    # any other ending keeps install.py's words
    with pytest.raises(InstallError) as failed:
        components.Pixal3D()._download_models(_EndsOn(["  Download failed: timed out"]), "--models-only", until=1.0)
    assert "most often because a download was interrupted" in failed.value.reason
