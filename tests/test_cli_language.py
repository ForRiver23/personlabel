"""命令行的帮助和报错都应该是中文，不能和英文混杂。"""

from __future__ import annotations

import pytest

from personlabel.cli import build_parser

ENGLISH_LEFTOVERS = ("usage:", "options:", "positional arguments", "show this help", "error:", "required:")
SUBCOMMANDS = (
    "extract",
    "split",
    "prelabel",
    "export-review",
    "review",
    "import-review",
    "status",
    "build-dataset",
    "train",
    "evaluate",
    "crops",
)


def run_parser(capsys, *argv: str) -> tuple[int, str]:
    with pytest.raises(SystemExit) as stopped:
        build_parser().parse_args(list(argv))
    captured = capsys.readouterr()
    return stopped.value.code, captured.out + captured.err


@pytest.mark.parametrize("argv", [["--help"], *([name, "--help"] for name in SUBCOMMANDS)])
def test_help_is_chinese(capsys, argv):
    code, text = run_parser(capsys, *argv)
    assert code == 0
    assert "用法：" in text
    assert "显示帮助信息并退出" in text
    for leftover in ENGLISH_LEFTOVERS:
        assert leftover not in text


def test_every_option_explains_itself(capsys):
    """每个参数都要有中文说明，不能只有名字。"""
    parser = build_parser()
    subparsers = next(action for action in parser._actions if action.dest == "command")
    for name, command in subparsers.choices.items():
        for action in command._actions:
            assert action.help, f"{name} 的 {action.dest} 没有说明"


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], "缺少必需的参数：命令"),
        (["prelabel"], "缺少必需的参数：--round"),
        (["nope"], "无效的选择 'nope'"),
        (["status", "--nope"], "无法识别的参数：--nope"),
        (["extract", "a.mp4", "--fps", "abc"], "参数 --fps：float 类型的值无效：'abc'"),
        (["prelabel", "--round"], "需要提供一个值"),
    ],
)
def test_errors_are_chinese(capsys, argv, expected):
    code, text = run_parser(capsys, *argv)
    assert code == 2
    assert expected in text
    assert "personlabel" in text and "错误：" in text
    for leftover in ENGLISH_LEFTOVERS:
        assert leftover not in text
