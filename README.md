# personlabel：视频人物预标注、人工复核与微调训练

把视频变成可训练的人物检测数据集，再用训练出的模型继续预标注，逐轮减少人工量。

```text
extract → split → prelabel → export-review → 人工复核 → import-review → build-dataset → train → evaluate
                     ↑                                                                            │
                     └───────────────────────── 用新模型预标注下一轮 ────────────────────────────┘
```

## 安装

需要 Python 3.12。本机已有 `.venv`，下面的命令都用它运行。它复用全局 Python 里的 `torch`（省去重新下载），并单独安装了匹配的 CUDA 版 `torchvision`，因为全局的是 CPU 版。**如果升级全局的 `torch`，要同步更新 `.venv` 里的 `torchvision`。**

新机器上从头安装：

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

复核工具 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) 单独装在 `.venv-review`，它的依赖和训练环境有冲突，不要装在一起。本机已经装好；新机器上这样安装：

```bash
python -m venv .venv-review
```

```bash
.venv-review/Scripts/python.exe -m pip install -r requirements-review.txt
```

## 使用流程

以下命令都在项目根目录运行，先激活虚拟环境（PowerShell）：

```bash
.venv\Scripts\Activate.ps1
```

`workspace_demo` 是用行人示例视频生成的演示数据，可以用来熟悉复核操作，和正式的 `workspace` 完全隔离。不需要时可以直接删除。查看它的方式是在命令里加 `--workspace workspace_demo`：

```bash
python -m personlabel --workspace workspace_demo review --batch r1_001
```

### 1. 抽帧

```bash
python -m personlabel extract D:/videos/camera01 --scene camera01 --fps 1
```

**同一摄像头或同一地点的多段视频，请使用相同的 `--scene`。** 划分数据集时同一场景只会进入一个划分，这样才能防止相似画面同时出现在训练集和测试集。不传 `--scene` 时，每段视频算一个场景。

### 2. 划分场景

```bash
python -m personlabel split
```

至少需要 3 个场景才能同时有训练、验证和测试集。已分配的场景不会再移动；以后新增视频时再运行一次，只分配新场景。

### 3. 预标注

```bash
python -m personlabel prelabel --round r1
```

默认运行 YOLO11m 和 RF-DETR Medium，权重在第一次运行时下载。结果逐批写入磁盘，中断后重跑会跳过已完成的帧。复核顺序写在 `workspace/prelabels/r1/queue.csv`。

### 4. 导出并复核

```bash
python -m personlabel export-review --round r1 --limit 300
```

然后打开复核工具，默认是中文界面。文件名已按优先级编号，从第一张开始看即可，改动会自动保存：

```bash
python -m personlabel review --batch r1_001
```


| 操作 | 快捷键 | 含义 |
|---|---|---|
| 合格 | `Ctrl+Alt+K` | 这一帧的框已经正确。删光所有框再判合格，表示确认这一帧没有人 |
| 不合格 | `Ctrl+Alt+J` | 这一帧不可用（花屏、严重模糊等），不进入数据集 |
| 不操作 | 无 | 不导入，可以以后接着复核 |

复核时除了删除误检和调整框，**还要专门找漏标的人**：只检查已有的框，漏标不会被发现。

### 5. 导入

```bash
python -m personlabel import-review --batch r1_001
```

导入可以重复运行，随时反映批次的最新状态。任何一帧有问题（如标签不是 `person`）都会整批中止，并列出需要修改的文件。输出里的“框的改动”统计表明模型还需要多少人工修正，可以用来判断是否值得继续迭代。

如果确实看过了前 N 张，只是没有逐张确认，可以用 `--through N` 批量确认。判为“不合格”的帧不受影响。

### 6. 标注测试集

```bash
python -m personlabel export-review --test-set --limit 200
```

测试集批次不带预标注框，请从零标注，导入方式相同。这样评估结果才不会偏向模型自身的错误。

### 7. 生成数据集并训练

```bash
python -m personlabel build-dataset --name d1
```

```bash
python -m personlabel train --dataset d1
```

训练 RF-DETR：

```bash
python -m personlabel train --dataset d1 --model rfdetr:medium
```

数据集和裁剪集按名称只写一次，不会覆盖，因此每个模型都能追溯到确定的数据。

预标注和部署用不同的模型：预标注离线运行，用大模型保证质量；训练默认用 YOLO11s，面向实时定位。在 RTX 5070 Ti Laptop 上单帧实测（640 输入，含预处理和 NMS，不含解码和取流）：

| 模型 | 平均延迟 | P95 延迟 | FPS |
|---|---|---|---|
| YOLO11n | 9.9 ms | 13.2 ms | 101 |
| YOLO11s（默认） | 11.0 ms | 11.6 ms | 91 |
| YOLO11m | 20.5 ms | 24.9 ms | 49 |
| RF-DETR Medium（576 输入） | 32.6 ms | 40.3 ms | 31 |

训练结束后会打印验证集 mAP 的变化，并检查曲线。**如果出现“训练中途崩溃”的警告，不要使用这次的权重**：崩溃后 `best.pt` 还是崩溃前的早期权重，评估结果看起来依然正常，很容易被误认为训练成功。

Ultralytics 模型默认用 SGD、学习率 0.001（`train.optimizer`、`train.lr0`），不要改回 `auto`。实测在小数据上 `auto` 会选 AdamW，第 2 轮 mAP 就从 0.97 掉到 0。

### 8. 评估

把预训练模型和微调模型放在同一个测试集上对比：

```bash
python -m personlabel evaluate --dataset d1 --model ultralytics:weights/yolo11s.pt --model ultralytics:workspace/runs/<运行目录>/weights/best.pt
```

只有这里的提升才能说明训练有效。

如果 AP 正常，但 P 和 R 接近 0，说明模型排序没问题，只是置信度还没校准，通常是训练轮数不够。RF-DETR 在数据少、轮数少时尤其明显，命令会给出提示。这样的模型还不能用于预标注，因为它的框会被 `prelabel.conf` 全部过滤。

### 9. 下一轮

确认 P 和 R 正常后，用训练好的模型预标注还没复核的帧，可以和原来的模型搭配：

```bash
python -m personlabel prelabel --round r2 --model ultralytics:workspace/runs/<运行目录>/weights/best.pt --model rfdetr:medium
```

然后回到第 4 步。随时可以查看进度：

```bash
python -m personlabel status
```

### 裁剪人物图

```bash
python -m personlabel crops --name c1 --padding 0.1 --min-size 32
```

裁剪图按 `train / val / test` 分目录存放，并附带 `index.csv`，适合分类、ReID、属性识别等后续任务。**检测模型不要用裁剪图训练**，否则模型缺少背景和尺度信息。

## 模型写法

| 写法 | 含义 |
|---|---|
| `ultralytics:weights/yolo11m.pt` | Ultralytics 模型，官方权重会自动下载到该路径 |
| `rfdetr:medium` | RF-DETR 官方权重，缓存在 `~/.roboflow/models`，可选 `nano`、`small`、`medium`、`large`、`base` |
| `rfdetr:medium:<路径>/checkpoint_best_total.pth` | 微调后的 RF-DETR |

Ultralytics 的代码和模型为 AGPL-3.0，闭源商用通常需要企业授权；商用前请核对各项目当前的许可证。

## 工作区结构

```text
workspace/
  frames.jsonl                 帧清单
  frames/<视频>/               抽出的帧
  labels/
    splits.json                场景划分
    reviewed.coco.json         人工标注主数据（标准 COCO）
    rejected.json              判为不可用的帧
  prelabels/<轮次>/
    raw/                       各模型原始结果
    fused.jsonl                融合结果
    queue.csv                  复核队列
  review/<批次>/               图片和标注文件，也是复核的工作目录
  datasets/<名称>/             yolo/ 和 coco/ 两种布局
  runs/<运行>/                 训练结果
  crops/<名称>/                人物裁剪图
```

COCO 文件（`reviewed.coco.json`、`_annotations.coco.json`）里的中文会写成 `一` 这样的转义，这不是乱码：pycocotools 等第三方库按系统编码读文件，纯 ASCII 才能保证在中文 Windows 上也读对。任何 JSON 库读出来都是正常的中文。

## 复核队列怎么排序

每个融合后的框取以下三项中的最大值作为不确定度：

- 模型之间的分数差（只有一个模型检出时差距最大）
- 平均分数接近 0.5 的程度
- 两个模型的框定位不一致的程度

一帧的优先级主要看其中最不确定的框。队列里还混入 `prelabel.random_fraction`（默认 10%）的随机帧，这样无论复核到哪里停下，数据都不会全部偏向难样本。

## 配置

所有参数都在 [config.yaml](config.yaml)，并附有说明。写错键名会直接报错，不会被静默忽略。

## 运行测试

```bash
python -m pytest
```
