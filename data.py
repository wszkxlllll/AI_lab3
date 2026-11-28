"""读取 CIFAR-10，保存分层划分和训练图的通道统计。"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR10


CLASSES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def adjust_saturation(rgb, factor):
    rgb = rgb.float()
    weights = rgb.new_tensor([0.299, 0.587, 0.114])
    gray = (rgb * weights).sum(-1, keepdim=True)
    return (gray + factor * (rgb - gray)).clamp(0, 255)


def data_info(dataset, path):
    if path.exists():
        with np.load(path) as saved:
            return dict(saved)

    rng = np.random.default_rng(66)
    labels = np.asarray(dataset.targets)
    groups = {"train": [], "explore": [], "confirm": []}
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        for name, subset in zip(groups, (indices[500:], indices[:300], indices[300:500])):
            groups[name].append(subset)
    info = {name: np.sort(np.concatenate(parts)) for name, parts in groups.items()}

    # 只用训练图估计均值与标准差。
    total, square = np.zeros(3), np.zeros(3)
    for indices in np.array_split(info["train"], 45):
        pixels = dataset.data[indices].astype(np.float64) / 255
        total += pixels.sum(axis=(0, 1, 2))
        square += np.square(pixels).sum(axis=(0, 1, 2))
    count = len(info["train"]) * 32 * 32
    info["mean"] = total / count
    info["std"] = np.sqrt(square / count - np.square(info["mean"]))
    temporary = path.with_name(f".{path.stem}-{os.getpid()}.npz")
    np.savez(temporary, **info)
    temporary.replace(path)
    return info


class CifarData:
    def __init__(self, work, device, test=False, download=False):
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        training = CIFAR10(work / "data", train=True, download=download)
        self.info = data_info(training, work / "split.npz")
        images = CIFAR10(work / "data", train=False) if test else training
        self.images = torch.as_tensor(images.data, device=device)
        self.labels = torch.tensor(images.targets, device=device)
        self.device = torch.device(device)
        self.grid = torch.arange(32, device=self.device)
        self.normalizers = {}

    def indices(self, split):
        if split == "test":
            return torch.arange(len(self.labels), device=self.device)
        return torch.as_tensor(self.info[split], device=self.device, dtype=torch.long)

    def rgb(self, ids, generator=None, padding=4, flip=True):
        if generator is None:
            return self.images[ids]
        size = len(ids)
        starts = torch.randint(2 * padding + 1, (size, 2), device=self.device,
                               generator=generator)
        mirror = torch.rand(size, device=self.device, generator=generator) < 0.5
        rows = (starts[:, :1] + self.grid - padding).abs()
        cols = torch.where(mirror[:, None], 31 - self.grid, self.grid) if flip else self.grid
        cols = (starts[:, 1:] + cols - padding).abs()
        rows = torch.minimum(rows, 62 - rows)
        cols = torch.minimum(cols, 62 - cols)
        return self.images[ids[:, None, None], rows[:, :, None], cols[:, None, :]]

    def input(self, rgb, size=32, normalization="cifar"):
        if normalization not in self.normalizers:
            mean, std = ((IMAGENET_MEAN, IMAGENET_STD) if normalization == "imagenet"
                         else (self.info["mean"], self.info["std"]))
            self.normalizers[normalization] = (
                torch.tensor(mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1),
                torch.tensor(std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1),
            )
        mean, std = self.normalizers[normalization]
        rgb = rgb.permute(0, 3, 1, 2).float().div_(255)
        if size != 32:
            rgb = F.interpolate(rgb, size=(size, size), mode="bilinear", align_corners=False)
        return rgb.sub_(mean).div_(std).contiguous(memory_format=torch.channels_last)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载 CIFAR-10 并生成划分")
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    data = CifarData(args.work, "cpu", download=True)
    for split in ("train", "explore", "confirm"):
        print(split, len(data.indices(split)))
    print("通道均值", data.info["mean"])
    print("通道标准差", data.info["std"])
