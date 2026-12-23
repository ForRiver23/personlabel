"""在真实子进程里检查中文输出：这类问题只有去掉 PYTHONUTF8、走真实管道才能复现。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from personlabel import common

PROJECT = Path(__file__).resolve().parent.parent
TEXT = "工作区还没有帧"

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="只有 Windows 有代码页问题")


def default_environment() -> dict[str, str]:
    """去掉显式的编码设置，模拟用户的默认环境。"""
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}


def captured_by_program() -> dict:
    """隐藏控制台：IDE 或其他程序捕获输出时的情形。"""
    return {"creationflags": subprocess.CREATE_NO_WINDOW}


def in_real_console() -> dict:
    """有窗口的控制台（这里隐藏显示，避免测试时弹窗）：在终端里用管道或重定向时的情形。"""
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return {"creationflags": subprocess.CREATE_NEW_CONSOLE, "startupinfo": startup}


def run_child(code: str, mode: dict, **extra_env: str) -> bytes:
    environment = default_environment()
    environment["PYTHONPATH"] = str(PROJECT)
    environment.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env=environment,
        cwd=PROJECT,
        check=True,
        **mode,
    )
    return result.stdout


def report_code(setup: str = "") -> str:
    """最后两行分别用 ASCII 报告代码页、输出中文，这样无论测试机是什么语言，父进程都知道该怎么解码。"""
    return (
        "from personlabel.common import configure_output, console_code_page\n"
        "configure_output()\n"
        f"{setup}"
        "print(console_code_page(), flush=True)\n"
        f"print({TEXT!r}, flush=True)\n"
    )


def decode_report(raw: bytes) -> tuple[int, str]:
    lines = raw.strip().split(b"\n")
    code_page = int(lines[-2].strip())
    encoding = "utf-8" if code_page in (0, 65001) else f"cp{code_page}"
    return code_page, lines[-1].decode(encoding).strip()


@pytest.mark.parametrize("code_page, expected", [(0, "utf-8"), (65001, "utf-8"), (936, "gbk"), (999999, "utf-8")])
def test_encoding_follows_console_code_page(monkeypatch, code_page, expected):
    monkeypatch.setattr(common, "console_code_page", lambda: code_page)
    assert common.output_encoding() == expected


@windows_only
def test_output_captured_by_a_program_is_utf8():
    assert decode_report(run_child(report_code(), captured_by_program())) == (0, TEXT)


@windows_only
def test_pipe_in_a_terminal_matches_its_code_page():
    code_page, text = decode_report(run_child(report_code(), in_real_console()))
    assert code_page != 0
    assert text == TEXT


@windows_only
def test_output_survives_ultralytics_import():
    """回归测试：导入 ultralytics 会把 stdout 强制改成 UTF-8，GBK 终端里之后的中文就乱了。"""
    setup = (
        "from unittest import mock\n"
        "import ultralytics\n"
        "import personlabel.detectors as detectors\n"
        "with mock.patch.object(ultralytics, 'YOLO'):\n"
        "    detectors.load_yolo('weights/any.pt')\n"
    )
    assert decode_report(run_child(report_code(setup), in_real_console()))[1] == TEXT


@windows_only
def test_explicit_utf8_setting_is_respected():
    code = f"from personlabel.common import configure_output\nconfigure_output()\nprint({TEXT!r}, flush=True)\n"
    raw = run_child(code, in_real_console(), PYTHONUTF8="1")
    assert raw.decode("utf-8").strip() == TEXT


@windows_only
def test_real_cli_output_is_readable_through_a_pipe(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, "-m", "personlabel", "--workspace", str(tmp_path / "空工作区"), "status"],
        capture_output=True,
        env=default_environment(),
        cwd=PROJECT,
        check=True,
        **captured_by_program(),
    )
    output = result.stdout.decode("utf-8")
    assert output.startswith(TEXT)
    assert "空工作区" in output
