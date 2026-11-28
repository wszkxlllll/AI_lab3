"""训练单个模型，按验证准确率保留权重。"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from data import CifarData, adjust_saturation
from models import make_model


@dataclass(frozen=True)
class Config:
    name: str
    arch: str = "cnn"
    pretrained: bool = False
    size: int = 32
    epochs: int = 160
    batch: int = 128
    lr: float = 0.1
    decay: float = 0.0005
    dropout: float = 0.0
    smooth: float = 0.0
    seed: int = 66
    warmup: int = 5
    head_epochs: int = 0
    head_scale: float = 1.0
    padding: int = 4
    normalization: str = "cifar"
    saturation: float = 0.0


def write_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path, data):
    temp = path.with_name(path.name + ".tmp")
    torch.save(data, temp)
    temp.replace(path)


def configure_device(device):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch 未检测到 CUDA")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 4
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def autocast(device):
    return torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16)


def input_batch(data, ids, config, rng=None, color_rng=None):
    rgb = data.rgb(ids, rng, config.padding)
    if color_rng is not None:
        sample = torch.rand((len(ids), 1, 1, 1), device=data.device, generator=color_rng)
        rgb = adjust_saturation(rgb, 1 + config.saturation * (2 * sample - 1))
    return data.input(rgb, config.size, config.normalization)


def learning_rate(config, epoch):
    if epoch < config.warmup:
        return config.lr * (epoch + 1) / config.warmup
    span = max(config.epochs - config.warmup - 1, 1)
    phase = (epoch - config.warmup) / span
    return config.lr * (0.02 + 0.98 * (1 + math.cos(math.pi * phase)) / 2)


def make_optimizer(model, config, device):
    groups = {}
    for name, parameter in model.named_parameters():
        decay = config.decay if parameter.ndim > 1 else 0.0
        is_head = name.startswith("fc.")
        groups.setdefault((decay, is_head), []).append(parameter)
    # 分类头和骨干在不同轮次开始更新，分别建立动量。
    options = [dict(params=parameters, weight_decay=decay,
                    scale=config.head_scale if is_head else 1.0)
               for (decay, is_head), parameters in groups.items()]
    return torch.optim.SGD(options, lr=config.lr, momentum=0.9,
                           nesterov=True, fused=device.type == "cuda")


def one_epoch(model, data, ids, config, optimizer=None, rng=None, color_rng=None):
    device = data.device
    counters = torch.zeros(3, device=device)
    is_train = optimizer is not None
    with torch.set_grad_enabled(is_train):
        for batch_ids in ids.split(config.batch):
            x = input_batch(data, batch_ids, config, rng, color_rng)
            y = data.labels[batch_ids]
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                logits = model(x)
            logits = logits.float()
            smooth = config.smooth if is_train else 0.0
            loss = F.cross_entropy(logits, y, label_smoothing=smooth)
            if is_train:
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                nll = F.cross_entropy(logits, y) if smooth else loss.detach()
                counters[0] += nll * len(y)
                counters[1] += (logits.argmax(1) == y).sum()
                counters[2] += loss.detach() * len(y)
    nll, correct, objective = counters.cpu().tolist()
    return dict(loss=nll / len(ids), accuracy=correct / len(ids),
                correct=int(correct), count=len(ids), objective=objective / len(ids))


def train(config, work, data, stop_after=None):
    work, device = Path(work), data.device
    if Path(config.name).name != config.name or config.name in ("", ".", ".."):
        raise ValueError("实验名不能包含目录")
    if not 0 <= config.saturation <= 1:
        raise ValueError("饱和度增强幅度需要在 0 到 1 之间")
    run = work / "runs" / config.name
    run.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(config)
    torch.manual_seed(config.seed)
    model = make_model(config.arch, config.pretrained, config.dropout)
    model = model.to(device=device, memory_format=torch.channels_last)
    optimizer = make_optimizer(model, config, device)
    last = run / "last.pt"
    best = run / "best.pt"
    log = []
    best_correct = -1
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if Config(**state["config"]) != config:
            raise ValueError(f"{config.name} 已使用另一配置，请换实验名")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        log = state["history"]
        best_correct = state["best_correct"]
        del state
    end = config.epochs if stop_after is None else min(config.epochs, stop_after)
    train_ids, explore_ids = data.indices("train"), data.indices("explore")
    shuffle_rng = torch.Generator(device=device)
    augment_rng = torch.Generator(device=device)
    color_rng = torch.Generator(device=device) if config.saturation else None
    trainable = sum(p.numel() for p in model.parameters())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(len(log), end):
        # 颜色另用一个随机数生成器，两组的裁剪和翻转保持一致。
        epoch_seed = config.seed + 10003 * epoch
        shuffle_rng.manual_seed(epoch_seed + 1000000)
        augment_rng.manual_seed(epoch_seed + 2000000)
        torch.manual_seed(epoch_seed + 3000000)
        if color_rng is not None:
            color_rng.manual_seed(epoch_seed + 4000000)
        sampler = torch.randperm(len(train_ids), generator=shuffle_rng, device=device)
        lr = learning_rate(config, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["scale"]
        if epoch < config.head_epochs:
            model.eval().requires_grad_(False)
            model.fc.train().requires_grad_(True)
        else:
            model.train().requires_grad_(True)
        t0 = time.perf_counter()
        training = one_epoch(model, data, train_ids[sampler], config, optimizer, augment_rng,
                             color_rng)
        train_seconds = time.perf_counter() - t0
        model.eval()
        validation = one_epoch(model, data, explore_ids, config)
        if not math.isfinite(training["loss"]) or not math.isfinite(validation["loss"]):
            raise FloatingPointError(f"{config.name} 第 {epoch + 1} 轮出现非有限损失")
        row = dict(epoch=epoch + 1, lr=lr, train=training, explore=validation,
                   train_seconds=train_seconds, epoch_seconds=time.perf_counter() - t0,
                   peak_mib=(torch.cuda.max_memory_allocated(device) / 2**20
                             if device.type == "cuda" else None))
        log.append(row)
        if validation["correct"] > best_correct:
            best_correct = validation["correct"]
            save_checkpoint(best, dict(config=config_dict, epoch=epoch + 1,
                                       model=model.state_dict()))
        save_checkpoint(last, dict(config=config_dict, model=model.state_dict(),
                                   optimizer=optimizer.state_dict(), history=log,
                                   best_correct=best_correct))
        write_json(run / "history.json", dict(config=config_dict, parameters=trainable, epochs=log))
        print(f"{config.name} {epoch + 1:3d}/{config.epochs} "
              f"train {training['loss']:.3f} {training['accuracy']:.2%} "
              f"val {validation['loss']:.3f} {validation['accuracy']:.2%} "
              f"{row['epoch_seconds']:.1f}s", flush=True)
    return log


def main():
    parser = argparse.ArgumentParser(description="训练 CIFAR-10 分类模型")
    parser.add_argument("name")
    parser.add_argument("--arch", choices=["cnn", "cnn_blur", "resnet32", "resnet", "resnet50"],
                        default="cnn")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--decay", type=float, default=0.0005)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--smooth", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--head-epochs", type=int, default=0)
    parser.add_argument("--head-scale", type=float, default=1.0)
    parser.add_argument("--padding", type=int, choices=range(0, 9), default=4)
    parser.add_argument("--saturation", type=float, default=0.0,
                        help="训练时饱和度因子在 1 的两侧浮动的幅度")
    parser.add_argument("--normalization", choices=["cifar", "imagenet"], default="cifar")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = vars(parser.parse_args())
    device = configure_device(args.pop("device"))
    work, stop_after = args.pop("work").resolve(), args.pop("stop_after")
    os.environ.setdefault("TORCH_HOME", str(work / "weights"))
    train(Config(**args), work, CifarData(work, device), stop_after)


if __name__ == "__main__":
    main()
