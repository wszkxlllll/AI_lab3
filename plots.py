"""从训练记录和预测结果画报告图。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


LABELS = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车")
COLORS = ("#24587a", "#b7632e", "#2e7a6e", "#715681")


def configure_style():
    choices = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "PingFang SC")
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in choices if name in installed]
    if not fonts:
        raise RuntimeError("绘图需要中文字体，例如 Noto Sans CJK SC")
    plt.rcParams.update({
        "font.family": fonts + ["DejaVu Sans"], "font.size": 9, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "pdf.fonttype": 42,
    })


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_name(config):
    if config["arch"] == "cnn":
        return "自建 CNN"
    if config["arch"] == "cnn_blur":
        return "平滑池化 CNN"
    if config["arch"] == "resnet32":
        return "小图 ResNet-18"
    name = "ResNet-50" if config["arch"] == "resnet50" else "ResNet-18"
    origin = "预训练" if config["pretrained"] else "随机初始化"
    return f"{name}（{origin}）"


def curves(paths, labels):
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.55), layout="constrained")
    records = [read_json(path) for path in paths]
    legend = []
    for i, record in enumerate(records):
        color = COLORS[i % len(COLORS)]
        history = record["epochs"]
        epochs = [row["epoch"] for row in history]
        for axis, key, scale in zip(axes, ("loss", "accuracy"), (1, 100)):
            for split, style in (("train", "--"), ("explore", "-")):
                values = [scale * row[split][key] for row in history]
                axis.plot(epochs, values, color=color, ls=style, lw=1.3,
                          alpha=0.67 if split == "train" else 1.0)
        label = labels[i] if labels else model_name(record["config"])
        legend.append(Line2D([], [], color=color, lw=2, label=label))
    for axis, label in zip(axes, ("交叉熵", "准确率（%）")):
        axis.set(xlabel="训练轮次", ylabel=label)
        axis.grid(axis="y", lw=0.4, color="#dce3e8")
        axis.set_axisbelow(True)
    styles = [Line2D([], [], color="#444444", ls="--", label="训练"),
              Line2D([], [], color="#444444", ls="-", label="探索验证")]
    figure.legend(handles=legend + styles, loc="outside upper center", ncol=min(len(legend) + 2, 6),
                  frameon=False, fontsize=8)
    return figure


def confusion(path):
    result = read_json(path)
    matrix = np.asarray(result["confusion"])
    rates = matrix / np.maximum(matrix.sum(1, keepdims=True), 1) * 100
    figure, axis = plt.subplots(figsize=(5.4, 4.25), layout="constrained")
    shade = axis.imshow(rates, vmin=0, vmax=100, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if i == j or matrix[i, j]:
                axis.text(j, i, f"{rates[i, j]:.1f}", ha="center", va="center",
                          fontsize=7.8, color="white" if rates[i, j] >= 52 else "#193047")
    axis.set(xlabel="预测类别", ylabel="真实类别",
             title=f"{model_name(result['config'])}  {result['correct']:,}/{result['count']:,}"
                   f"（{result['accuracy']:.2%}）")
    axis.set_xticks(range(10), LABELS, rotation=30, ha="right")
    axis.set_yticks(range(10), LABELS)
    axis.tick_params(length=0)
    figure.colorbar(shade, ax=axis, label="该真实类别中占比（%）", shrink=0.9)
    return figure


def confidence_bins(path):
    with np.load(path) as saved:
        logits, labels = saved["logits"], saved["label"]
    score = np.exp(logits - logits.max(axis=1, keepdims=True))
    confidence = (score / score.sum(axis=1, keepdims=True)).max(axis=1)
    correct = logits.argmax(axis=1) == labels
    bins = np.minimum((confidence * 15).astype(int), 14)
    sizes = np.bincount(bins, minlength=15)
    occupied = sizes > 0
    average = np.bincount(bins, weights=confidence, minlength=15)[occupied] / sizes[occupied]
    accuracy = np.bincount(bins, weights=correct, minlength=15)[occupied] / sizes[occupied]
    errors = np.bincount(bins, weights=~correct, minlength=15)
    return average, accuracy, sizes[occupied], errors


def calibration(paths, labels):
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    axes[0].plot([0.25, 1], [0.25, 1], ls="--", color="#8c949a", lw=0.8)
    width = 0.054 / len(paths)
    offsets = (np.arange(len(paths)) - (len(paths) - 1) / 2) * width
    for i, path in enumerate(paths):
        mean, actual, size, errors = confidence_bins(path)
        color = COLORS[i % len(COLORS)]
        label = labels[i] if labels else Path(path).stem
        axes[0].scatter(mean, actual, s=12 + 3.0 * np.sqrt(size),
                        facecolor=color, edgecolor="white", linewidth=0.5, alpha=0.84, label=label)
        centers = (np.arange(15) + 0.5) / 15
        axes[1].bar(centers + offsets[i], errors, width=width * 0.94, color=color)
    axes[0].set(xlim=(0.25, 1.04), ylim=(-0.025, 1.05),
                xlabel="预测置信度的组内均值", ylabel="组内实际准确率")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1].set(xlim=(0.25, 1.015), xlabel="预测置信度", ylabel="预测错误的图像数")
    for axis in axes:
        axis.grid(axis="y", lw=0.4, color="#dce3e8")
        axis.set_axisbelow(True)
    return figure


def paired_changes(path):
    report = read_json(path)
    records = report["change_by_class"]
    x = np.arange(len(records))
    right = np.array([row["got_right"] for row in records])
    wrong = np.array([row["got_wrong"] for row in records])
    figure, axis = plt.subplots(figsize=(7.1, 2.65), layout="constrained")
    axis.bar(x, right, color=COLORS[0], width=0.64, label="由错变对")
    axis.bar(x, -wrong, color=COLORS[1], width=0.64, label="由对变错")
    axis.scatter(x, right - wrong, s=20, color="#26313a", marker="D", label="净增")
    axis.axhline(0, color="#a0a8ae", lw=0.7, zorder=0)
    axis.set(xticks=x, xticklabels=[row["label"] for row in records], ylabel="图像数")
    axis.tick_params(axis="x", length=0)
    axis.legend(frameon=False, loc="best", ncol=3, fontsize=8)
    return figure


def saturation_changes(path):
    with np.load(path) as saved:
        labels = saved["label"]
        correct = saved["logits"].argmax(axis=-1) == labels
    delta = 100 * (correct[1].astype(float) - correct[0])
    clean = [delta[0, labels == i].mean() for i in range(len(LABELS))]
    colored = [delta[1:, labels == i].mean() for i in range(len(LABELS))]
    figure, axis = plt.subplots(figsize=(7.1, 1.95), layout="constrained")
    x = np.arange(len(LABELS))
    axis.bar(x - .19, clean, .36, color=COLORS[1], label="原图")
    axis.bar(x + .19, colored, .36, color=COLORS[0], label="褪色、增艳的均值")
    axis.axhline(0, color="#a0a8ae", lw=.7)
    axis.set(xticks=x, xticklabels=LABELS, ylabel="准确率变化（百分点）")
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="y", lw=.4, color="#dce3e8")
    axis.set_axisbelow(True)
    figure.legend(loc="outside upper center", ncol=2, frameon=False, fontsize=8)
    return figure


def example_grid(folder, max_rows=None):
    notes = read_json(folder / "summary.json")
    rows = notes["cases"][:max_rows]
    if not rows:
        raise ValueError("这次对照没有符合选择规则的错例")
    with np.load(folder / "examples.npz") as saved:
        arrays = dict(saved)
    figure, axes = plt.subplots(len(rows), 5, figsize=(6.9, 1.22 * len(rows) + 0.33),
                               squeeze=False, layout="constrained")
    headers = ("原图", "基线的 Grad-CAM", "对照的 Grad-CAM", "基线的特征近邻", "对照的特征近邻")
    for axis, header in zip(axes[0], headers):
        axis.set_title(header, fontsize=8)
    for i, (axis_row, case) in enumerate(zip(axes, rows)):
        image = arrays["images"][i]
        axis_row[0].imshow(image, interpolation="nearest")
        captions = [f"{case['kind']} · 真值 {LABELS[case['true']]}"]
        for j, key in enumerate(("baseline", "comparison")):
            axis = axis_row[j + 1]
            axis.imshow(image, interpolation="nearest")
            cam = arrays[f"cam_pred_{j}"][i]
            axis.imshow(cam, cmap="magma", vmin=0, vmax=1, alpha=cam * 0.65)
            captions.append(f"预测 {LABELS[case[key]]}")
        for j in range(2):
            axis_row[j + 3].imshow(arrays[f"neighbors_{j}"][i, 0], interpolation="nearest")
            captions.append(f"近邻 {LABELS[arrays[f'neighbor_labels_{j}'][i, 0]]}")
        for axis, caption in zip(axis_row, captions):
            axis.set(xticks=[], yticks=[], xlabel=caption)
            axis.set_frame_on(False)
    return figure


def main():
    parser = argparse.ArgumentParser(description="绘制 CIFAR-10 实验图")
    parser.add_argument("figure", choices=["curves", "confusion", "examples", "calibration", "changes",
                                           "saturation"])
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_style()
    if args.figure in ("curves", "calibration"):
        if args.labels and len(args.labels) != len(args.inputs):
            parser.error("图例标签数应和输入文件数一致")
        draw = curves if args.figure == "curves" else calibration
        figure = draw(args.inputs, args.labels)
    elif len(args.inputs) != 1:
        parser.error("该图接收一个输入")
    elif args.figure == "confusion":
        figure = confusion(args.inputs[0])
    elif args.figure == "changes":
        figure = paired_changes(args.inputs[0])
    elif args.figure == "saturation":
        figure = saturation_changes(args.inputs[0])
    else:
        figure = example_grid(args.inputs[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
