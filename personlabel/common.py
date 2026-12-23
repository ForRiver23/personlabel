"""工作区路径约定和文件读写工具。图像读写均兼容 Windows 中文路径。"""

from __future__ import annotations

import codecs
import ctypes
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence, TypeVar

import cv2
import numpy as np

SPLITS = ("train", "val", "test")
CATEGORY = "person"

T = TypeVar("T")


class PipelineError(Exception):
    """可预期的使用错误：CLI 只打印说明，不打印堆栈。"""


def console_code_page() -> int:
    """可见控制台的输出代码页；输出由其他程序捕获（隐藏控制台）或不是 Windows 时返回 0。

    隐藏控制台也会报告系统默认代码页，但读取方并不是它，所以要先看窗口是否存在。
    """
    if sys.platform != "win32" or not ctypes.windll.kernel32.GetConsoleWindow():
        return 0
    return ctypes.windll.kernel32.GetConsoleOutputCP()


def output_encoding() -> str:
    """输出被管道接走时应该用的编码。

    终端按控制台代码页解码管道内容；由其他程序捕获时，读取方通常按 UTF-8 解码。
    """
    code_page = console_code_page()
    if code_page in (0, 65001):
        return "utf-8"
    try:
        return codecs.lookup(f"cp{code_page}").name
    except LookupError:
        return "utf-8"


def configure_output() -> None:
    """让中文输出在管道和重定向时也不乱码。

    Windows 上 Python 写管道时固定用系统 ANSI 编码（中文系统是 GBK），不一定和读取方一致。
    真实控制台走 Unicode 接口，不能改编码；用户显式设置了 PYTHONUTF8 或 PYTHONIOENCODING 时也不改。
    """
    explicit = bool(sys.flags.utf8_mode or os.environ.get("PYTHONIOENCODING"))
    for stream in (sys.stdout, sys.stderr):
        if not hasattr(stream, "reconfigure"):
            continue
        if explicit or stream.isatty():
            stream.reconfigure(errors="replace")
        else:
            stream.reconfigure(encoding=output_encoding(), errors="replace")


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @property
    def manifest(self) -> Path:
        return self.root / "frames.jsonl"

    @property
    def splits(self) -> Path:
        return self.root / "labels" / "splits.json"

    @property
    def reviewed(self) -> Path:
        return self.root / "labels" / "reviewed.coco.json"

    @property
    def rejected(self) -> Path:
        return self.root / "labels" / "rejected.json"

    @property
    def review_root(self) -> Path:
        return self.root / "review"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    def prelabel_dir(self, round_name: str) -> Path:
        return self.root / "prelabels" / round_name

    def dataset_dir(self, name: str) -> Path:
        return self.root / "datasets" / name

    def crops_dir(self, name: str) -> Path:
        return self.root / "crops" / name


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL。只容忍中断写入造成的最后一行残缺，其他损坏都报错。"""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise PipelineError(f"{path} 第 {index + 1} 行不是合法 JSON")
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    write_text_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def append_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    write_text_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_coco_json(path: Path, value: Any) -> None:
    """COCO 文件要交给第三方读取。pycocotools 等用系统默认编码打开文件（中文 Windows 是 GBK），
    所以中文一律转义成纯 ASCII，这样在任何编码下都能读出正确内容。"""
    write_text_atomic(path, json.dumps(value, ensure_ascii=True, indent=2) + "\n")


def write_text_atomic(path: Path, text: str) -> None:
    """先写临时文件再替换，避免中断时损坏标注这类不可再生的数据。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def imread(path: Path) -> np.ndarray:
    """cv2.imread 在 Windows 上打不开非 ASCII 路径，这里用字节解码代替。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise PipelineError(f"无法读取图像：{path}")
    return image


def imwrite_jpeg(path: Path, image: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise PipelineError(f"JPEG 编码失败：{path}")
    encoded.tofile(str(path))


def link_or_copy(source: Path, destination: Path) -> None:
    """优先用硬链接节省磁盘，跨盘等情况退回复制。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def chunks(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个 xyxy 框的 IoU。"""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_boxes(
    first: Sequence[Sequence[float]], second: Sequence[Sequence[float]], threshold: float
) -> list[tuple[int, int, float]]:
    """按 IoU 从高到低做一对一贪心匹配，返回 (first 下标, second 下标, IoU)。"""
    candidates = sorted(
        (
            (iou(a, b), i, j)
            for i, a in enumerate(first)
            for j, b in enumerate(second)
        ),
        reverse=True,
    )
    used_first: set[int] = set()
    used_second: set[int] = set()
    matches = []
    for value, i, j in candidates:
        if value < threshold:
            break
        if i in used_first or j in used_second:
            continue
        used_first.add(i)
        used_second.add(j)
        matches.append((i, j, value))
    return matches
