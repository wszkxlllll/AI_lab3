"""先短训选参，再训练入围模型。全程用探索验证集选模型。"""

import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torchvision

from data import CifarData
from train import Config, configure_device, train, write_json


def scratch_configs(arch, epochs, batch):
    return [
        Config(f"{arch}-lr{lr:g}-wd{decay:g}-s66", arch=arch, batch=batch,
               epochs=epochs, lr=lr, decay=decay)
        for lr in (0.1, 0.03)
        for decay in (0.0005, 0.0001)
    ]


def transfer_configs(epochs, batch, pretrained):
    name = "pretrained" if pretrained else "random"
    return [
        Config(f"resnet-{name}-lr{lr:g}-wd0.0001-s66", arch="resnet", pretrained=pretrained,
               size=96, epochs=epochs, batch=batch, lr=lr, decay=0.0001,
               head_epochs=2, normalization="imagenet")
        for lr in (0.03, 0.01)
    ]


def resnet50_configs(batch):
    return [
        Config(f"resnet50-pretrained-{size}-s66", arch="resnet50", pretrained=True,
               size=size, epochs=60, batch=batch, lr=0.015, decay=0.0001,
               head_epochs=2, head_scale=3.0, normalization="imagenet")
        for size in (96, 128)
    ]


def evaluate_configs(configs, work, data, stop_after=None):
    table = []
    for config in configs:
        history = train(config, work, data, stop_after)
        stop = min(config.epochs, stop_after) if stop_after is not None else config.epochs
        best = max(history[:stop], key=lambda row: row["explore"]["correct"])
        table.append(dict(config=asdict(config), last_accuracy=history[stop - 1]["explore"]["accuracy"],
                          best_accuracy=best["explore"]["accuracy"], best_epoch=best["epoch"]))
    return table


def shortlist(family, configs, count, work, data, screening):
    table = evaluate_configs(configs, work, data, screening)
    write_json(work / f"{family}-search.json", table)
    ranking = sorted(table, key=lambda row: row["last_accuracy"], reverse=True)
    return [Config(**row["config"]) for row in ranking[:count]]


def run_family(family, configs, args, data):
    work = args.work
    if family == "resnet50":
        screening = min(args.screen_epochs, 15)
        count = 1
    elif family in ("pretrained", "random"):
        screening = min(args.screen_epochs, 20)
        count = 1
    else:
        screening = args.screen_epochs
        count = 2
    shortlisted = shortlist(family, configs, count, work, data, screening)
    table = evaluate_configs(shortlisted, work, data)
    if family == "cnn":
        chosen = Config(**max(table, key=lambda row: row["best_accuracy"])["config"])
        dropout_configs = [
            replace(chosen, name=f"{chosen.name}-drop{p:g}", dropout=p)
            for p in (0.2, 0.4)
        ]
        table.extend(evaluate_configs(dropout_configs, work, data))
    winner = max(table, key=lambda row: row["best_accuracy"])
    write_json(work / f"{family}-fit.json", dict(winner=winner, runs=table))
    print(f"{family}: {winner['config']['name']} {winner['best_accuracy']:.2%}", flush=True)


def repeat_transfer(work, data):
    selected = json.loads((work / "pretrained-fit.json").read_text(encoding="utf-8"))["winner"]
    baseline = Config(**selected["config"])
    groups = []
    for seed in (88, 99):
        base = replace(baseline, name=baseline.name.replace("-s66", f"-s{seed}"), seed=seed)
        random = replace(base, name=base.name.replace("pretrained", "random"), pretrained=False)
        smooth = replace(base, name=f"{base.name}-smooth0.05", smooth=0.05)
        groups.extend(evaluate_configs([base, random, smooth], work, data))
    write_json(work / "transfer-repeats.json", groups)


def main():
    parser = argparse.ArgumentParser(description="运行基线与预训练对照")
    parser.add_argument("stage", choices=["pilot", "baseline", "repeat", "repeat-transfer"])
    parser.add_argument("--family", choices=["pretrained", "cnn", "resnet32", "random", "resnet50"],
                        nargs="+", default=["pretrained", "cnn", "resnet32", "random"])
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--transfer-epochs", type=int, default=80)
    parser.add_argument("--screen-epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    args.work = args.work.resolve()
    device = configure_device(args.device)
    os.environ.setdefault("TORCH_HOME", str(args.work / "weights"))
    data = CifarData(args.work, device)
    modules = [Path(__file__).with_name(name) for name in
               ("data.py", "models.py", "train.py", "experiments.py")]
    tag = "-".join(args.family)
    write_json(args.work / f"{args.stage}-{tag}-environment.json", dict(
        python=platform.python_version(), pytorch=str(torch.__version__),
        torchvision=torchvision.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules},
    ))
    if args.stage == "repeat-transfer":
        repeat_transfer(args.work, data)
        return
    configs = {
        "cnn": scratch_configs("cnn", args.epochs, args.batch),
        "resnet32": scratch_configs("resnet32", args.epochs, args.batch),
        "pretrained": transfer_configs(args.transfer_epochs, args.batch, True),
        "random": transfer_configs(args.transfer_epochs, args.batch, False),
        "resnet50": resnet50_configs(args.batch),
    }
    for family in args.family:
        if args.stage == "pilot":
            evaluate_configs(configs[family][:1], args.work, data, 4)
        elif args.stage == "baseline":
            run_family(family, configs[family], args, data)
        else:
            fit = json.loads((args.work / f"{family}-fit.json").read_text(encoding="utf-8"))
            config = Config(**fit["winner"]["config"])
            repeats = [replace(config, name=config.name.replace("-s66", f"-s{seed}"), seed=seed)
                       for seed in (88, 99)]
            table = [fit["winner"], *evaluate_configs(repeats, args.work, data)]
            write_json(args.work / f"{family}-repeat.json", table)

    if args.stage == "baseline" and "random" in args.family:
        fit = args.work / "pretrained-fit.json"
        if fit.exists():
            record = json.loads(fit.read_text(encoding="utf-8"))
            selected = Config(**record["winner"]["config"])
            matched = replace(selected, name=selected.name.replace("pretrained", "random"),
                              pretrained=False)
            values = evaluate_configs([matched], args.work, data)
            write_json(args.work / "transfer-matched.json", [record["winner"], *values])


if __name__ == "__main__":
    main()
