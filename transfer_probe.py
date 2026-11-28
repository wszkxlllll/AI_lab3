"""冻结骨干，用同样的线性分类器比较两种初始特征。"""

import argparse
import os
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from data import CifarData
from evaluate import predict, summarize
from models import make_model
from train import Config, configure_device, write_json


def probe(data, config, split):
    torch.manual_seed(config.seed)
    model = make_model(config.arch, config.pretrained)
    model.to(device=data.device, memory_format=torch.channels_last).eval()
    model.requires_grad_(False)
    train = predict(model, config, data, data.indices("train"), features=True)
    val = predict(model, config, data, data.indices(split), features=True)
    x = torch.as_tensor(train["features"], device=data.device)
    z = torch.as_tensor(val["features"], device=data.device)
    y = torch.as_tensor(train["label"], device=data.device)
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(1e-5)
    x = (x - mean) / std
    z = (z - mean) / std

    # 两组都从零开始拟合同样的线性分类器。
    head = torch.nn.Linear(x.shape[1], 10, device=data.device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optim = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optim.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(x), y) + 0.0001 * head.weight.square().sum()
        loss.backward()
        return loss

    optim.step(closure)
    val["logits"] = head(z).detach().cpu().numpy()
    return summarize(val)


def main():
    parser = argparse.ArgumentParser(description="比较冻结的随机与预训练特征")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--split", choices=["explore", "confirm"], default="explore")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = configure_device(args.device)
    os.environ.setdefault("TORCH_HOME", str(args.work.resolve() / "weights"))
    data = CifarData(args.work, device)
    config = Config("probe-random", arch="resnet", size=96, normalization="imagenet")
    results = {}
    for candidate in (config, replace(config, name="probe-pretrained", pretrained=True)):
        summary = probe(data, candidate, args.split)
        results[candidate.name] = summary
        print(f"{candidate.name}: {summary['accuracy']:.2%}", flush=True)
    write_json(args.work / f"linear-probe-{args.split}.json", results)


if __name__ == "__main__":
    main()
