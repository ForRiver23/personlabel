from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from personlabel import review_app
from personlabel.common import PipelineError, Workspace, write_json
from personlabel.review import EXPORT_FILE


class FakeProcess:
    def __init__(self, exit_code: int | None) -> None:
        self.exit_code = exit_code

    def wait(self, timeout: float) -> int:
        if self.exit_code is None:
            raise subprocess.TimeoutExpired("xanylabeling", timeout)
        return self.exit_code


@pytest.fixture
def batch(workspace: Workspace) -> str:
    write_json(workspace.review_root / "r1_001" / EXPORT_FILE, {"items": []})
    return "r1_001"


@pytest.fixture
def isolated(monkeypatch, tmp_path: Path) -> Path:
    """把工具路径和配置目录指到临时目录，测试不碰真实安装。"""
    tool = tmp_path / "xanylabeling.exe"
    tool.write_text("", encoding="utf-8")
    config_dir = tmp_path / "配置"
    monkeypatch.setattr(review_app, "BUNDLED_TOOL", tool)
    monkeypatch.setattr(review_app, "CONFIG_DIR", config_dir)
    return config_dir


def test_opens_the_batch_folder_with_isolated_config(monkeypatch, workspace, batch, isolated):
    calls = []

    def fake_popen(command, **options):
        calls.append(command)
        return FakeProcess(None)

    monkeypatch.setattr(review_app.subprocess, "Popen", fake_popen)
    batch_dir = review_app.launch(workspace, batch)

    assert batch_dir == workspace.review_root / batch
    command = calls[0]
    assert command[command.index("--filename") + 1] == str(batch_dir)
    assert command[command.index("--work-dir") + 1] == str(isolated)


def test_first_launch_defaults_to_chinese(monkeypatch, workspace, batch, isolated):
    monkeypatch.setattr(review_app.subprocess, "Popen", lambda *a, **k: FakeProcess(None))
    review_app.launch(workspace, batch)
    assert (isolated / ".xanylabelingrc").read_text(encoding="utf-8") == "language: zh_CN\n"


def test_existing_settings_are_not_overwritten(monkeypatch, workspace, batch, isolated):
    isolated.mkdir()
    config = isolated / ".xanylabelingrc"
    config.write_text("language: en_US\nauto_save: false\n", encoding="utf-8")
    monkeypatch.setattr(review_app.subprocess, "Popen", lambda *a, **k: FakeProcess(None))
    review_app.launch(workspace, batch)
    assert "en_US" in config.read_text(encoding="utf-8")


def test_startup_failure_is_reported_not_silent(monkeypatch, workspace, batch, isolated):
    def failing_popen(command, stdout, **options):
        stdout.write("启动时崩溃的原因".encode())
        return FakeProcess(3)

    monkeypatch.setattr(review_app.subprocess, "Popen", failing_popen)
    with pytest.raises(PipelineError, match="退出码 3[^$]*启动时崩溃的原因"):
        review_app.launch(workspace, batch)


def test_unknown_batch_is_refused_before_launching(monkeypatch, workspace, isolated):
    monkeypatch.setattr(review_app.subprocess, "Popen", lambda *a, **k: pytest.fail("不应该启动"))
    with pytest.raises(PipelineError, match="找不到复核批次"):
        review_app.launch(workspace, "r9_001")


def test_missing_tool_explains_how_to_install(monkeypatch, workspace, batch, tmp_path):
    monkeypatch.setattr(review_app, "BUNDLED_TOOL", tmp_path / "没有这个文件.exe")
    monkeypatch.setattr(review_app.shutil, "which", lambda name: None)
    with pytest.raises(PipelineError, match="requirements-review.txt"):
        review_app.launch(workspace, batch)
