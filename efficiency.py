"""统计参数和乘加次数，独占显卡时测一次前向的开销。"""

import argparse
from pathlib import Path
from statistics import median

import torch
from torch import nn

from data import CifarData
from evaluate import load_model, selected_checkpoint
from models import BlurPool
from train import autocast, configure_device, input_batch, write_json


@torch.inference_mode()
def count_macs(model, x):
    counts = []

    def count(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            height, width = module.kernel_size
            counts.append(output.numel() * module.in_channels * height * width // module.groups)
        elif isinstance(module, BlurPool):
            counts.append(output.numel() * 9)
        else:
            counts.append(output.numel() * module.in_features)

    handles = [module.register_forward_hook(count) for module in model.modules()
               if isinstance(module, (nn.Conv2d, nn.Linear, BlurPool))]
    try:
        model(x[:1])
    finally:
        for handle in handles:
            handle.remove()
    return sum(counts)


@torch.inference_mode()
def measure(model, x, repeats=7, steps=40):
    # 把图像预先放在 GPU，只计前向。
    device = x.device
    times = []
    with autocast(device):
        for _ in range(20):
            model(x)
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(steps):
                model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / steps)
    return times


def main():
    parser = argparse.ArgumentParser(description="测量模型前向计算开销")
    parser.add_argument("--family", nargs="+",
                        choices=["cnn", "resnet32", "random", "pretrained", "resnet50"],
                        default=["cnn", "resnet32", "pretrained", "resnet50"])
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=[])
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    device = configure_device("cuda")
    data = CifarData(args.work, device)
    paths = [selected_checkpoint(args.work, family) for family in args.family]
    paths.extend(args.checkpoint)
    rows = []
    for path in paths:
        model, config, epoch = load_model(path, device)
        ids = data.indices("explore")[:args.batch]
        x = input_batch(data, ids, config)
        macs = count_macs(model, x)
        times = measure(model, x)
        elapsed = median(times)
        rows.append(dict(run=config.name, epoch=epoch, size=config.size, batch=len(ids),
                         parameters=sum(p.numel() for p in model.parameters()),
                         macs=macs, batch_ms=elapsed,
                         images_per_second=1000 * len(ids) / elapsed, samples_ms=times))
        print(config.name, macs, f"{elapsed:.2f} ms", flush=True)
    write_json(args.work / "efficiency.json", rows)


if __name__ == "__main__":
    main()
