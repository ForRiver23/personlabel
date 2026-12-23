"""启动 X-AnyLabeling 打开复核批次。

复核工具装在项目自己的 .venv-review 里，配置放在 .review-config，不碰用户主目录的配置。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .common import PipelineError, Workspace
from .review import EXPORT_FILE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_TOOL = PROJECT_ROOT / ".venv-review" / "Scripts" / "xanylabeling.exe"
CONFIG_DIR = PROJECT_ROOT / ".review-config"
STARTUP_SECONDS = 5


def find_tool() -> str:
    if BUNDLED_TOOL.exists():
        return str(BUNDLED_TOOL)
    found = shutil.which("xanylabeling")
    if found:
        return found
    raise PipelineError(
        "找不到 X-AnyLabeling。请先安装到项目的独立环境：\n"
        "  python -m venv .venv-review\n"
        "  .venv-review/Scripts/python.exe -m pip install -r requirements-review.txt"
    )


def _ensure_config() -> None:
    """第一次启动时设成中文界面。文件已存在就不动，以便保留用户后来的设置。"""
    config = CONFIG_DIR / ".xanylabelingrc"
    if not config.exists():
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        config.write_text("language: zh_CN\n", encoding="utf-8")


def launch(workspace: Workspace, batch: str) -> Path:
    batch_dir = workspace.review_root / batch
    if not (batch_dir / EXPORT_FILE).exists():
        raise PipelineError(f"找不到复核批次：{batch_dir}")

    tool = find_tool()
    _ensure_config()
    log_path = CONFIG_DIR / "xanylabeling.log"
    # 隐藏控制台窗口：图形界面不需要它，用户关掉当前终端时复核工具也不会跟着退出。
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    with open(log_path, "wb") as log:
        process = subprocess.Popen(
            [
                tool,
                "--work-dir",
                str(CONFIG_DIR),
                "--no-auto-update-check",
                "--filename",
                str(batch_dir),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
    # 启动失败时立刻报告，否则用户只会看到什么都没发生。
    try:
        code = process.wait(timeout=STARTUP_SECONDS)
    except subprocess.TimeoutExpired:
        return batch_dir
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
    raise PipelineError(f"X-AnyLabeling 启动失败（退出码 {code}）：\n{tail}")
