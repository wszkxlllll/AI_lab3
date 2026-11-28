"""保存逐图预测、混淆矩阵和各类准确率。"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from data import CLASSES, CifarData
from models import make_model
from train import Config, autocast, configure_device, write_json


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = Config(**checkpoint["config"])
    model = make_model(config.arch, dropout=config.dropout)
    model.load_state_dict(checkpoint["model"])
    model.to(device=device, memory_format=torch.channels_last).eval()
    return model, config, checkpoint["epoch"]


@torch.inference_mode()
def predict(model, config, data, ids, transform=None, features=False):
    logits, vectors = [], []

    def capture(module, inputs):
        vectors.append(inputs[0].detach().float())

    hook = model.fc.register_forward_pre_hook(capture) if features else None
    try:
        for batch_ids in ids.split(config.batch):
            rgb = data.rgb(batch_ids)
            if transform is not None:
                rgb = transform(rgb)
            x = data.input(rgb, config.size, config.normalization)
            with autocast(data.device):
                output = model(x)
            logits.append(output.detach().float())
    finally:
        if hook is not None:
            hook.remove()
    prediction = dict(index=ids.cpu().numpy(),
                      label=data.labels[ids].cpu().numpy(),
                      logits=torch.cat(logits).cpu().numpy())
    if features:
        prediction["features"] = torch.cat(vectors).cpu().numpy()
    return prediction


def probabilities(logits):
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    return probability


def summarize(prediction):
    true = prediction["label"]
    logits = prediction["logits"]
    predicted = logits.argmax(axis=1)
    matrix = np.bincount(10 * true + predicted, minlength=100).reshape(10, 10)
    probability = probabilities(logits)
    true_prob = probability[np.arange(len(true)), true]
    correct = true == predicted
    confidence = probability.max(axis=1)
    bins = np.minimum((confidence * 15).astype(int), 14)
    gaps = []
    for index in range(15):
        mask = bins == index
        if mask.any():
            gaps.append(mask.sum() * abs(correct[mask].mean() - confidence[mask].mean()))
    return dict(count=len(true), correct=int(correct.sum()), accuracy=float(correct.mean()),
                cross_entropy=float(-np.log(np.maximum(true_prob, 1e-38)).mean()),
                high_confidence_errors=int((~correct & (confidence >= 0.9)).sum()),
                calibration_error=float(sum(gaps) / len(true)), confusion=matrix.tolist(),
                per_class=[dict(name=name, count=int(row.sum()), correct=int(row[i]),
                                accuracy=float(row[i] / row.sum()) if row.sum() else None)
                           for i, (name, row) in enumerate(zip(CLASSES, matrix))])


def selected_checkpoint(work, family):
    record = json.loads((work / f"{family}-fit.json").read_text(encoding="utf-8"))["winner"]
    return work / "runs" / record["config"]["name"] / "best.pt"


def evaluate_paths(paths, work, device, split, features=False, output_dir=None):
    data = CifarData(work, device, test=split == "test")
    ids = data.indices(split)
    rows = []
    for path in paths:
        model, config, epoch = load_model(path, device)
        predict(model, config, data, ids[:config.batch])
        start = time.perf_counter()
        prediction = predict(model, config, data, ids, features=features)
        elapsed = time.perf_counter() - start
        summary = summarize(prediction)
        summary.update(epoch=epoch, split=split, config=asdict(config), device=str(device),
                       parameters=sum(p.numel() for p in model.parameters()), predict_seconds=elapsed)
        folder = output_dir or path.parent
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{config.name}.{split}" if output_dir else split
        np.savez_compressed(folder / f"{name}.npz", **prediction)
        write_json(folder / f"{name}.json", summary)
        rows.append(summary)
        print(f"{config.name} {split}: {summary['correct']}/{summary['count']} "
              f"{summary['accuracy']:.2%}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description="评估已保存的模型")
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--family", nargs="+",
                        choices=["cnn", "resnet32", "random", "pretrained", "resnet50"])
    parser.add_argument("--split", choices=["explore", "confirm", "test", "train"], default="explore")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--features", action="store_true")
    args = parser.parse_args()
    if not args.checkpoints and not args.family:
        parser.error("请给出权重路径或用 --family 选择已完成的实验")
    paths = args.checkpoints + [selected_checkpoint(args.work, f) for f in args.family or ()]
    device = configure_device(args.device)
    evaluate_paths(paths, args.work, device, args.split, args.features, args.output_dir)


if __name__ == "__main__":
    main()
