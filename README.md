# Official Replay Methods with Distilled Images

这个仓库现在提供一条严格的 **source-only replay 对照实验**：直接运行
[Mammoth](https://github.com/aimagelab/mammoth) 官方方法代码，原实验使用方法自己的真实样本
buffer，对照实验只把写入同一个 buffer 的图像张量替换成我们已经生成的蒸馏 PNG。

Mammoth 固定在提交：
[`e75a491c69fd729edeb01431afb753d9157d9a81`](https://github.com/aimagelab/mammoth/commit/e75a491c69fd729edeb01431afb753d9157d9a81)。
它以 Git submodule 形式保存在 `third_party/mammoth`，官方方法文件没有修改。

## 实验定义

每个方法、每个 seed 都运行一对实验：

| 配置 | replay 内容 |
|---|---|
| `original` | Mammoth 官方 `Buffer` 写入真实训练样本 |
| `distilled` | 同一个 `Buffer`、同一个 label、同一个 reservoir 决策，只替换写入的 image tensor |

一对实验中以下内容完全一致：方法实现、模型、loss、优化器、训练轮数、buffer 容量、batch
size、数据顺序、类别顺序、随机种子和评估代码。唯一实验变量是 replay image 的来源。

这里的 `original` 指“官方代码在本次相同配置下跑出的真实 replay 基线”，不是从论文表格抄录的数字。
这样得到的 `distilled - original` 才是可解释的配对提升。

## 当前可做严格 source-only 对照的方法

| 启动名 | 方法 | 说明 |
|---|---|---|
| `er` | Experience Replay | 基础 replay 锚点 |
| `er_ace` | [ER-ACE, ICLR 2022](https://openreview.net/forum?id=N8MaByOzUfb) | Mammoth 官方实现 |
| `er_ace_lider` | [LiDER, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/cf10920ac985275845247f865b452529-Abstract-Conference.html) | Mammoth 官方 ER-ACE + LiDER 实现 |

DER++、X-DER 等方法的 buffer 除图像和标签外还存储与原图绑定的 logits。直接换图但保留原图 logits
会产生错误配对，因此本仓库会拒绝这类运行，而不会把它包装成“只替换 replay 数据”的实验。

旧版 `utils/replay_algorithms.py` 是把其他方法的目标适配进 MACIL 的研究原型，不属于上述严格实验，
不再作为结果入口。正式对比只使用 `official_benchmark/`。

## 蒸馏图路径

脚本直接从生成路径读取 PNG，不复制、不重新打包：

```text
<distilled-root>/
└── seed_1993/                 # 也可以直接把 root 指到这个目录
    ├── task_00/
    │   └── per_class/
    │       ├── class_000_ipc0.png
    │       ├── class_001_ipc0.png
    │       └── ...
    ├── task_01/
    └── ...
```

也支持 `<distilled-root>/lgm_official/seed_1993/task_00/...`，以及路径中的 `{seed}` 和
`{dataset}` 占位符。生成图会在写入官方 buffer 前缩放到官方数据集的原始输入尺寸；官方 replay
augmentation 随后照常执行。

生成端保存的是 **task-local label**：每个 `task_XX` 中的类别编号都从 0 重新开始。例如每个任务
10 类时，`task_00/per_class/class_000_*.png` 对应 Mammoth 全局增量标签 0，而
`task_01/per_class/class_000_*.png` 对应全局增量标签 10。读取器内部始终按
`(task_id, local_label)` 建索引，写 buffer 时才执行：

```text
global_label -> task_id, local_label = global_label - task_global_offset
```

`--distilled-label-mode local` 是默认值。只有外部准备的 PNG 文件名本身已经是全局增量标签时，才使用
`--distilled-label-mode global`。对生成器原生输出不要使用 `global`。

正式运行前会逐个检查全部 task、全部 class 和全部 PNG。任一目录缺失、类别缺失、标签越界或图片
损坏都会立即报错，而且检查发生在第一个真实基线训练启动之前。

## 服务器安装

必须递归拉取官方 Mammoth 子模块：

```bash
git clone --recurse-submodules \
  https://github.com/yanchengli3372637603-art/distilled-replay-cil-benchmarks.git
cd distilled-replay-cil-benchmarks
```

如果已经 clone：

```bash
git pull origin main
git submodule update --init --recursive
```

环境使用 Mammoth 官方依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r third_party/mammoth/requirements.txt
```

本仓库不会在本地保存虚拟环境、下载的数据或安装产物。

## 先检查蒸馏图

```bash
python official_benchmark/validate_exports.py \
  --distilled-root /path/to/generated/lgm_official \
  --seed 1993 \
  --dataset seq-cifar100 \
  --task-sizes 10,10,10,10,10,10,10,10,10,10
```

## 启动完整配对实验

下面运行 CIFAR-100 10-task，分别得到每个方法的官方真实 buffer 结果和蒸馏图 buffer 结果：

```bash
python official_benchmark/run_paired_benchmark.py \
  --distilled-root /path/to/generated/lgm_official \
  --data-root /path/to/mammoth_data \
  --output-dir outputs/cifar100_10task \
  --methods er er_ace er_ace_lider \
  --seeds 1993 1996 1997 \
  --buffer-size 500 \
  --device 0
```

默认使用 Mammoth 的 CIFAR-100 训练轮数。如果先做服务器冒烟测试，可以显式缩短：

```bash
python official_benchmark/run_paired_benchmark.py \
  --distilled-root /path/to/generated/lgm_official \
  --data-root /path/to/mammoth_data \
  --output-dir outputs/smoke \
  --methods er \
  --seeds 1993 \
  --buffer-size 500 \
  --n-epochs 1 \
  --num-workers 4 \
  --device 0
```

只检查全部路径并显示将要执行的命令：

```bash
python official_benchmark/run_paired_benchmark.py \
  --distilled-root /path/to/generated/lgm_official \
  --data-root /path/to/mammoth_data \
  --output-dir outputs/dry_run \
  --methods er er_ace er_ace_lider \
  --seeds 1993 1996 1997 \
  --dry-run
```

上游蒸馏配置默认 `shuffle=true`。脚本因此默认用同一个 seed 重建上游类别顺序，并把其逆映射同时
传给一对 Mammoth 实验。若蒸馏时没有打乱类别，增加：

```bash
--generator-class-order sequential
```

若使用自定义类别顺序，可传入生成器使用的原始 class order：

```bash
--generator-class-order file --generator-class-order-file /path/to/class_order.json
```

## 输出

`--output-dir` 下会生成：

- `RESULTS.md`：原始 replay、蒸馏 replay 及配对提升；
- `summary.json` / `summary.csv`：完整任务曲线和跨 seed 统计；
- `paired_deltas.csv`：同 seed 的 `distilled - original`；
- `runs/<method>/seed_<seed>/<source>/replay_audit.json`：官方提交、完整参数、类别映射及实际读取的 PNG 绝对路径；
- Mammoth 原始 `logs.pyd`，保留官方框架的结果记录。

只有一对实验全部完成且蒸馏运行的 audit 确认直接读取了 PNG，结果才会进入汇总。中断后使用
`--resume` 只复用已经存在的完整 `run.json`。

## 验证代码

```bash
python -m pytest -q tests/test_official_distilled_buffer.py
python -m compileall -q official_benchmark
```

Mammoth 的 MIT License 位于 `third_party/mammoth/LICENSE`。本仓库原始 MACIL 上游在检出时未提供
LICENSE；正式官方对照只调用子模块中的 Mammoth 代码。
