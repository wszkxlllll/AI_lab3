"""用同一套 CNN 设置比较训练时加不加饱和度增强。"""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from data import CifarData, adjust_saturation
from diagnose import resample_by_image
from evaluate import load_model, predict
from experiments import evaluate_configs
from train import Config, configure_device, write_json


FACTORS = (1.0, 0.65, 1.35)


def compare(labels, correct):
    rows = []
    for i, factor in enumerate(FACTORS):
        a, b = correct[:, i]
        rows.append(dict(factor=factor, count=len(labels), correct=[int(a.sum()), int(b.sum())],
                         corrected=int((~a & b).sum()), new_errors=int((a & ~b).sum()),
                         delta=resample_by_image(labels, b.astype(float) - a)))

    # 每张图的两种变色一起抽取。
    color_scores = correct[:, 1:].mean(axis=1)
    color_delta = color_scores[1] - color_scores[0]
    clean_delta = correct[1, 0].astype(float) - correct[0, 0]
    common = correct[:, 0].all(axis=0)
    return dict(conditions=rows, color_mean=color_scores.mean(axis=1).tolist(),
                color_delta=resample_by_image(labels, color_delta),
                drop=(correct[:, 0].mean(axis=1) - color_scores.mean(axis=1)).tolist(),
                drop_reduction=resample_by_image(labels, color_delta - clean_delta),
                both_clean_right=dict(count=int(common.sum()),
                                      lost=(~correct[:, 1:, common]).sum(axis=(1, 2)).tolist()))


def experiment(work, device):
    fit = json.loads((work / "cnn-fit.json").read_text(encoding="utf-8"))
    cnn = Config(**fit["winner"]["config"])
    control = replace(cnn, name=f"cnn-color-control-s{cnn.seed}")
    augmented = replace(control, name=f"cnn-color-saturation-s{cnn.seed}", saturation=0.5)
    data = CifarData(work, device)
    training = evaluate_configs((control, augmented), work, data)

    ids = data.indices("confirm")
    labels = data.labels[ids].cpu().numpy()
    predictions = []
    for config in (control, augmented):
        model, config, _ = load_model(work / "runs" / config.name / "best.pt", device)
        predictions.append([
            predict(model, config, data, ids, features=True,
                    transform=partial(adjust_saturation, factor=factor) if factor != 1 else None)
            for factor in FACTORS
        ])
    logits = np.asarray([[p["logits"] for p in run] for run in predictions])
    vectors = np.asarray([[p["features"] for p in run] for run in predictions])
    unit = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True).clip(min=1e-12)
    feature_distance = (1 - (unit[:, :1] * unit[:, 1:]).sum(axis=-1)).clip(0, 2)
    drift = feature_distance.mean(axis=1)
    summary = compare(labels, logits.argmax(axis=-1) == labels)
    summary["feature_drift"] = dict(mean=drift.mean(axis=1).tolist(),
                                    delta=resample_by_image(labels, drift[1] - drift[0]))
    output = work / "saturation-confirm"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "predictions.npz", index=ids.cpu().numpy(), label=labels,
                        factors=FACTORS, logits=logits, feature_distance=feature_distance)
    write_json(output / "summary.json", dict(split="confirm", training=training, **summary))
    for row in summary["conditions"]:
        a, b = row["correct"]
        print(f"饱和度 {row['factor']:g}: {a / len(labels):.2%} → {b / len(labels):.2%}")


def main():
    parser = argparse.ArgumentParser(description="比较训练时的饱和度增强")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    experiment(args.work.resolve(), configure_device(args.device))


if __name__ == "__main__":
    main()
