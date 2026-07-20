# Distilled Replay for Class-Incremental Learning

本仓库从 [dataset-distillation-for-cil](https://github.com/yanchengli3372637603-art/dataset-distillation-for-cil) 出发，把已生成的蒸馏图作为可替换 replay 源，接入同一 MACIL/ViT 训练框架，并提供同预算的真实 exemplar 对照。

核心问题是：在算法、骨干、随机种子和每类图片数（IPC）不变时，把方法原来的真实 replay 数据换成蒸馏图后，平均准确率和最终准确率改变多少？

## 已接入的方法

| 入口 | 论文核心 | 本仓库中的适配 |
|---|---|---|
| `er` | 标准 Experience Replay | 当前样本和 replay 样本都对所有已见类别做监督分类 |
| `er_ace` | [ER-ACE, ICLR 2022](https://openreview.net/forum?id=N8MaByOzUfb) | 当前任务使用 task-local 分母（等价于本任务分段设置下的 asymmetric mask），replay 使用全局分类头 |
| `derpp` | [DER++, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html) | replay 标签 CE + 旧 logits MSE；由于蒸馏图在任务结束后生成，旧 logits 由上一任务冻结模型在读取时计算 |
| `clser` | [CLS-ER, ICLR 2022](https://openreview.net/forum?id=uxxFrDwrE7Y) | replay 标签 CE + 快/慢 EMA 教师一致性；只保存曾训练参数的 EMA，冻结 ViT 主干共享，不额外复制两份完整模型 |

`macil` 保留上游仓库原有的蒸馏 replay 组合目标，`none` 是无 replay 参考。X-DER 没有放进默认矩阵：它依赖预先存在的 future heads 和 future-logit consistency，而当前网络只按任务扩展已见分类头；强行删掉该部分会变成名不副实的实现。

本仓库参考了方法论文和作者实现：[Mammoth](https://github.com/aimagelab/mammoth)（DER++、ER-ACE）及 [CLS-ER](https://github.com/NeurAI-Lab/CLS-ER)。训练骨干、数据顺序和 MACIL 特有的表示约束仍来自上游仓库，因此这里的数字应解释为“同一 MACIL 框架内的 replay 目标与 replay 数据源消融”，不是对原论文完整训练栈的逐位复现。

## 蒸馏图直接读取

默认使用 `--distilled-replay-source images`，直接读取生成目录中的 PNG，不经过复制或二次打包：

```text
<distilled-root>/
└── task_00/
    ├── manifest.json
    └── per_class/
        ├── class_000_ipc0.png
        ├── class_001_ipc0.png
        └── ...
```

也支持把 `<distilled-root>` 指向包含 `seed_1993/task_00` 或 `lgm_official/seed_1993/task_00` 的上级目录，以及在路径中使用 `{seed}`、`{dataset}` 占位符。`bundle` 模式可兼容上游的 `data.pth`，但正式对照建议用 `images`，因为运行审计会记录每个实际读取的 `per_class` 绝对路径。

先验证蒸馏图目录：

```bash
python scripts/validate_distilled_replay.py \
  --root /path/to/logs/cifar100/10_tasks/lgm_official \
  --seed 1993 \
  --task-sizes 10,10,10,10,10,10,10,10,10,10 \
  --source images
```

训练入口始终强制严格模式：从 task 1 开始，任一旧任务目录缺失、标签越界或图片无法读取都会立即抛出错误，避免实验悄悄退化成无 replay。`--strict-distilled-replay` 参数保留用于兼容已有启动脚本，但即使不传该参数，蒸馏 replay 仍然会严格检查。

## 环境与数据

推荐 Python 3.10+ 和 CUDA 版 PyTorch：

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

在所用基础配置（默认 `exps/cifar10.json`，名称表示 10 个 task，而非 CIFAR-10）中把 `data_path` 改成 CIFAR-100 路径。上游默认使用 ImageNet-21K 预训练 ViT-B/16，完整 10-task × 多方法 × 多 seed 实验需要 CUDA GPU。

## 一键成对实验

下面会运行无 replay 参考，以及 ER、ER-ACE、DER++、CLS-ER 各自的 `real`/`distilled` 两种来源。真实 replay 使用上游 herding exemplar；两种来源默认都是 1 IPC。

```bash
python scripts/run_replay_benchmark.py \
  --config exps/cifar10.json \
  --distilled-root /path/to/logs/cifar100/10_tasks/lgm_official \
  --algorithms er er_ace derpp clser \
  --sources real distilled \
  --real-replay-ipc 1 \
  --replay-batch-size 4 \
  --seed 1993 1996 1997 \
  --device 0 \
  --output-dir benchmark_outputs/cifar100_10task
```

先检查将要执行的命令而不训练：

```bash
python scripts/run_replay_benchmark.py \
  --config exps/cifar10.json \
  --distilled-root /path/to/distilled/images \
  --dry-run
```

也可以单独运行一种组合：

```bash
python main.py \
  --config exps/cifar10.json \
  --device 0 \
  --replay-algorithm derpp \
  --replay-data-source distilled \
  --distilled-replay-dir /path/to/distilled/images \
  --distilled-replay-source images \
  --strict-distilled-replay \
  --results-file benchmark_outputs/derpp_distilled.json
```

## 输出与“提升多少”

完成后 `benchmark_outputs/...` 包含：

- `RESULTS.md`：均值 ± 标准差及成对提升表；
- `paired_deltas.csv`：每个方法的 `distilled - real` 最终/平均准确率差（百分点）；
- `summary.json`：任务曲线、遗忘、后向迁移、准确率矩阵及 replay 路径审计；
- `logs/`：每个方法、来源、seed 的完整日志。

正的 delta 表示蒸馏 replay 优于同 IPC 的真实 exemplar。不要把不同 seed 的均值直接相减；汇总脚本按相同 seed 先做配对差，再计算均值和标准差。

本仓库不预填未运行的提升数字。只有完整训练成功且 `replay_audit` 确认读取了预期 PNG 路径后，结果才会进入汇总。

## 测试

```bash
python -m pytest -q
python -m compileall -q main.py trainer.py methods utils models lgm_official scripts
```

## 许可说明

上游仓库在本次检出时没有提供 `LICENSE` 文件，因此本仓库也不擅自为上游代码添加许可证。公开可见不等于获得复用授权；如需分发或商用，请向上游作者确认。方法公式参考的 Mammoth 和 CLS-ER 作者实现均声明 MIT License。
