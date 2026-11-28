"""对齐两组模型的预测，找错分、特征近邻和局部扰动的变化。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import CLASSES, CifarData, adjust_saturation
from evaluate import load_model, predict, probabilities, summarize
from train import configure_device, write_json


def shift(rgb, dy, dx):
    grid = torch.arange(32, device=rgb.device)
    rows, cols = (grid - dy).abs(), (grid - dx).abs()
    rows, cols = torch.minimum(rows, 62 - rows), torch.minimum(cols, 62 - cols)
    return rgb[:, rows[:, None], cols[None, :], :]


def comparisons(labels, a, b):
    right_a, right_b = a == labels, b == labels
    rows = []
    for label in range(10):
        mask = labels == label
        rows.append(dict(
            label=CLASSES[label], count=int(mask.sum()),
            both_right=int((mask & right_a & right_b).sum()),
            got_right=int((mask & ~right_a & right_b).sum()),
            got_wrong=int((mask & right_a & ~right_b).sum()),
            both_wrong=int((mask & ~right_a & ~right_b).sum()),
        ))
    return rows


def resample_by_image(labels, delta):
    # 成对抽取图像，各类保留原有张数。
    rng = np.random.default_rng(99)
    totals = np.zeros(2000)
    for label in range(10):
        values = delta[labels == label]
        if len(values):
            totals += rng.choice(values, size=(len(totals), len(values))).sum(1)
    low, high = np.quantile(totals / len(labels), [0.025, 0.975])
    return dict(gain=float(delta.mean()), low=float(low), high=float(high), resamples=len(totals))


def paired_interval(labels, a, b):
    delta = (b == labels).astype(np.int8) - (a == labels).astype(np.int8)
    return resample_by_image(labels, delta)


def perturbations(model, config, data, ids, labels, clean, common, focus):
    transforms = [
        ("shift_up", lambda x: shift(x, -1, 0)),
        ("shift_down", lambda x: shift(x, 1, 0)),
        ("shift_left", lambda x: shift(x, 0, -1)),
        ("shift_right", lambda x: shift(x, 0, 1)),
        ("sat_0.65", lambda x: adjust_saturation(x, 0.65)),
        ("sat_1.35", lambda x: adjust_saturation(x, 1.35)),
    ]
    rows, changed = [], []
    for name, transform in transforms:
        logits = predict(model, config, data, ids, transform=transform)["logits"]
        predicted = logits.argmax(axis=1)
        changed.append(predicted != labels)
        row = dict(change=name, accuracy=float((predicted == labels).mean()))
        for group, mask in (("both_clean_right", common), ("focus_clean_right", common & focus)):
            row[group] = dict(count=int(mask.sum()), lost=int((mask & (predicted != labels)).sum()))
        row["same_prediction"] = float((predicted == clean).mean())
        rows.append(row)
    return rows, np.asarray(changed)


def examples(labels, a, b, focus=None):
    helped = (a != labels) & (b == labels)
    pairs = np.bincount(10 * labels[helped] + a[helped], minlength=100).reshape(10, 10)
    if focus is None:
        if not helped.any():
            return None, []
        source, error = np.unravel_index(pairs.argmax(), pairs.shape)
    else:
        source, error = focus
    masks = [
        ("纠正", (labels == source) & (a == error) & (b == source)),
        ("仍错", (labels == source) & (a == error) & (b != source)),
        ("新错", (labels == source) & (a == source) & (b != source)),
        ("都正确", (labels == source) & (a == source) & (b == source)),
    ]
    rows = [(kind, int(np.flatnonzero(mask)[0])) for kind, mask in masks if mask.any()]
    return dict(true=int(source), confused=int(error), rescued=int(pairs[source, error])), rows


def grad_cam(model, config, data, ids, target):
    # 取尚有空间分辨率的卷积特征，不经过分类后的平均池化。
    layer = model.stages[-1][-2] if config.arch in ("cnn", "cnn_blur") else model.layer3
    collected = []

    def capture(module, inputs, output):
        collected.append(output)

    hook = layer.register_forward_hook(capture)
    try:
        x = data.input(data.rgb(ids), config.size, config.normalization).requires_grad_(True)
        logits = model(x)
        feature = collected[0]
        score = logits.gather(1, target[:, None]).sum()
        gradient, = torch.autograd.grad(score, feature)
        cam = (feature * gradient.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, (32, 32), mode="bilinear", align_corners=False).squeeze(1)
        return (cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-12)).detach().cpu().numpy()
    finally:
        hook.remove()


def neighbors(model, config, data, queries):
    reference = predict(model, config, data, data.indices("train"), features=True)
    train = F.normalize(torch.from_numpy(reference["features"]), dim=1)
    query = F.normalize(torch.from_numpy(queries), dim=1)
    indices = (query @ train.T).topk(4, dim=1).indices.numpy()
    return reference["index"][indices], reference["label"][indices]


def main():
    parser = argparse.ArgumentParser(description="比较同一批图上的模型错误")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--split", choices=["explore", "confirm"], default="explore")
    parser.add_argument("--focus", type=int, nargs=2, choices=range(10))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("work/diagnosis"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.split == "confirm" and args.focus is None:
        parser.error("用 --focus 指定探索阶段已经选好的真实类和误判类")
    if args.focus and args.focus[0] == args.focus[1]:
        parser.error("真实类和误判类需要不同")
    device = configure_device(args.device)
    data = CifarData(args.work, device)
    ids = data.indices(args.split)
    models = [load_model(path, device) for path in (args.baseline, args.comparison)]
    first, second = [predict(model, config, data, ids, features=True)
                     for model, config, _ in models]
    labels = first["label"]
    a, b = first["logits"].argmax(1), second["logits"].argmax(1)
    pair, case_rows = examples(labels, a, b, args.focus)
    common = (a == labels) & (b == labels)
    focus = labels == pair["true"] if pair else np.ones(len(labels), dtype=bool)
    notes = dict(split=args.split, checkpoints=[str(args.baseline), str(args.comparison)],
                 names=[config.name for _, config, _ in models],
                 epochs=[epoch for _, _, epoch in models],
                 metrics=[summarize(p) for p in (first, second)],
                 change_by_class=comparisons(labels, a, b),
                 paired_interval=paired_interval(labels, a, b), pair=pair, cases=[])
    checks = [
        perturbations(model, config, data, ids, labels, clean, common, focus)
        for (model, config, _), clean in zip(models, (a, b))
    ]
    notes["perturbations"] = [rows for rows, _ in checks]
    if common.any():
        changes = [errors[:4, common].mean(axis=0) for _, errors in checks]
        # 同一张图的四次平移先取平均，再按图像重采样。
        notes["shift_risk"] = dict(count=int(common.sum()),
                                 baseline=float(changes[0].mean()),
                                 comparison=float(changes[1].mean()),
                                 delta=resample_by_image(labels[common], changes[1] - changes[0]))
    args.output.mkdir(parents=True, exist_ok=True)
    if case_rows:
        kinds, loc = zip(*case_rows)
        loc = np.asarray(loc)
        case_ids = ids[torch.as_tensor(loc, device=device)]
        target = data.labels[case_ids]
        confidence_a = probabilities(first["logits"]).max(axis=1)
        confidence_b = probabilities(second["logits"]).max(axis=1)
        notes["cases"] = [
            dict(kind=kind, index=int(first["index"][j]), true=int(labels[j]),
                 baseline=int(a[j]), comparison=int(b[j]),
                 baseline_confidence=float(confidence_a[j]),
                 comparison_confidence=float(confidence_b[j]))
            for kind, j in zip(kinds, loc)
        ]
        arrays = {"images": data.rgb(case_ids).cpu().numpy()}
        for i, ((model, config, _), prediction, clean) in enumerate(zip(models, (first, second), (a, b))):
            pred = torch.tensor(clean[loc], device=device)
            arrays[f"cam_true_{i}"] = grad_cam(model, config, data, case_ids, target)
            arrays[f"cam_pred_{i}"] = grad_cam(model, config, data, case_ids, pred)
            close_ids, close_labels = neighbors(model, config, data, prediction["features"][loc])
            arrays[f"neighbors_{i}"] = data.images[torch.as_tensor(close_ids, device=device)].cpu().numpy()
            arrays[f"neighbor_labels_{i}"] = close_labels
            arrays[f"neighbor_indices_{i}"] = close_ids
        np.savez_compressed(args.output / "examples.npz", **arrays)
    write_json(args.output / "summary.json", notes)
    print(f"{args.split}: 两组准确率 " +
          " / ".join(f"{row['accuracy']:.2%}" for row in notes["metrics"]))


if __name__ == "__main__":
    main()
