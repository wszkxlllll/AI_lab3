"""用探索验证结果锁定权重，再统一评估确认集和测试集。"""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import evaluate_paths, selected_checkpoint
from train import configure_device, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(work):
    main = [(family, selected_checkpoint(work, family))
            for family in ("cnn", "resnet32", "random", "pretrained", "resnet50")]
    _, pretrained = main[-2]
    name = pretrained.parent.name
    related = [
        ("random_matched", work / "runs" / name.replace("pretrained", "random") / "best.pt"),
        ("smoothing", work / "runs" / f"{name}-smooth0.05" / "best.pt"),
        ("blurpool", work / "runs" / "cnn-blur-first-s66" / "best.pt"),
    ]
    checkpoints = {}
    for role, path in main + related:
        if path in checkpoints:
            checkpoints[path]["roles"].append(role)
            continue
        log = read_json(path.parent / "history.json")
        config = log["config"]
        if len(log["epochs"]) != config["epochs"]:
            raise ValueError(f"实验未完成 {config['name']}")
        best = max(log["epochs"], key=lambda row: row["explore"]["correct"])
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        checkpoints[path] = dict(roles=[role], run=config["name"], epoch=best["epoch"],
                                 explore_accuracy=best["explore"]["accuracy"],
                                 checkpoint=path.relative_to(work).as_posix(), sha256=digest)

    entries = list(checkpoints.values())
    winner = max(entries, key=lambda row: row["explore_accuracy"])
    record = dict(selected=winner["run"], rule="highest_explore_accuracy", models=entries)
    path = work / "final-selection.json"
    if path.is_file() and read_json(path) != record:
        raise ValueError("已有锁定记录与当前候选不同")
    write_json(path, record)
    return record, list(checkpoints)


def main():
    parser = argparse.ArgumentParser(description="冻结选模结果并计算正式测试成绩")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    selection, paths = freeze(args.work)
    print("探索验证选中", selection["selected"], flush=True)
    device = configure_device(args.device)
    repeats = read_json(args.work / "transfer-repeats.json")
    repeat_paths = [args.work / "runs" / row["config"]["name"] / "best.pt" for row in repeats]
    evaluate_paths(repeat_paths, args.work, device, "explore")
    confirmation = evaluate_paths(paths, args.work, device, "confirm")
    test = evaluate_paths(paths, args.work, device, "test")
    summary = dict(selection=selection, confirmation=confirmation, test=test)
    write_json(args.work / "final-metrics.json", summary)


if __name__ == "__main__":
    main()
