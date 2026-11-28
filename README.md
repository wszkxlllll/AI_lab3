# 作业三 · CIFAR-10 分类

从 CIFAR-10 官方训练集按类分出 45,000 张训练图、3,000 张探索验证图和 2,000 张确认图。用验证结果选模型和分析错误。最终按官方 10,000 张原图报告总体、每类准确率及混淆矩阵。

| 文件 | 用途 |
| --- | --- |
| `data.py` | 下载原始数据、保存划分、计算训练集像素统计、执行增强 |
| `models.py` | 三阶段自建 CNN、小图版 ResNet-18 和预训练骨干 |
| `train.py` | 训练单个配置，记录曲线并保存最优和最近一轮权重 |
| `experiments.py` | 短训筛选学习率与权重衰减、完整训练入围组合、比较 Dropout、复跑种子 |
| `evaluate.py` | 保存每个样本的预测、总体和每类准确率及混淆矩阵 |
| `final_evaluate.py` | 固定候选和权重校验值，计算确认集和官方测试集的结果 |
| `diagnose.py` | 比较改对与改错的图片，生成特征近邻、Grad-CAM 和扰动结果 |
| `saturation_experiment.py` | 用同一套 CNN 配置比较训练时加不加饱和度增强 |
| `transfer_probe.py` | 在同一输入和划分上比较两种冻结骨干的线性分类表现 |
| `efficiency.py` | 统计卷积与线性层的乘加次数，在单独使用显卡时测前向耗时 |
| `plots.py` | 用保存的结果绘制训练曲线、混淆矩阵和错例图 |
| `lab3.ipynb` | 复算划分、选参、准确率和逐图误差，生成主要表图 |

目前用 Python 3.12.3、PyTorch 2.5.1、torchvision 0.20.1 和 CUDA 12.4。AutoDL 基础镜像已带训练依赖。`work/` 保存数据、预训练权重、训练记录和检查点，在服务器上链接到数据盘。

```bash
python data.py
python experiments.py pilot
python experiments.py baseline
python experiments.py baseline --family resnet50
python experiments.py repeat-transfer
python train.py resnet-pretrained-lr0.01-wd0.0001-s66-smooth0.05 --arch resnet --pretrained --normalization imagenet --size 96 --epochs 80 --head-epochs 2 --lr 0.01 --decay 0.0001 --smooth 0.05
```

候选从第一轮起按完整训练规定的学习率更新。达到筛选轮次时比较准确率，入围后接着训练。重复命令从最后保存的轮次接续。完整训练按探索验证准确率选权重，同分取较早轮次。每轮训练输入有裁剪和翻转，验证只做调整尺寸和标准化。

第一批从头训练使用 32×32 图，通道统计来自训练部分。用于比较初始权重的两份标准 ResNet-18 都在增强后把图缩放到 96×96，采用相同的 ImageNet 标准化，分别从随机权重和 ImageNet 权重起步。ResNet-50 分别短训 96×96、128×128 两组，按验证集表现决定完整训练哪组。

`repeat-transfer` 在选定的 ResNet-18 日程上复跑种子 88 和 99。每个种子都比较标准微调、随机初始化和标签平滑三种设置。与种子 66 合在一起，可以查看两个成对比较在不同训练种子下的变化。

平滑池化实验复用入选的 CNN 参数。固定核由 `[1, 2, 1]` 的外积除以 16 得到。它放在第一处最大池化之后，再按步长 2 采样。

```bash
python train.py cnn-blur-first-s66 --arch cnn_blur --lr 0.1 --decay 0.0001
python diagnose.py work/runs/cnn-lr0.1-wd0.0001-s66/best.pt work/runs/cnn-blur-first-s66/best.pt --split confirm --focus 3 5 --output work/diagnosis-pooling-confirm
```

颜色实验从 `cnn-fit.json` 读取入选配置，用种子 66 重新训练两组。两组按同样的顺序读取同样的图片，使用相同的裁剪和翻转。增强组在标准化前给每张训练图独立抽取一个 0.5 到 1.5 的饱和度因子。权重按原图探索验证准确率选取，在确认集的同一批 2,000 张图上评估原图、饱和度 0.65 和 1.35。

```bash
python saturation_experiment.py
python plots.py saturation work/saturation-confirm/predictions.npz --output results/figures/saturation.pdf
```

`work/saturation-confirm/` 保存确认集逐图分数、分类前特征随变色的余弦距离和汇总结果。本次运行的确认数据与两份训练日志保存在 `results/saturation-confirm/`。

```bash
python evaluate.py work/runs/EXPERIMENT/best.pt --split explore --features
python diagnose.py work/runs/BASELINE/best.pt work/runs/COMPARISON/best.pt
python transfer_probe.py
```

每组输出在 `work/runs/实验名/`。查看 `history.json` 可追溯每一轮的训练和验证指标。`best.pt` 是验证表现最好的模型，`last.pt` 含继续训练所需的状态。各对照完成后运行 `python final_evaluate.py`，选模记录保存在 `work/final-selection.json`，测试成绩在 `work/final-metrics.json`。实验设置见 `plan.md`。

`results/official/` 收录本次运行的选参日志、正式选模记录和逐图预测。运行 `lab3.ipynb` 可以从这些数据复算准确率和错分结果。训练权重保存在服务器的 `work/runs/`。

报告是 `report/report.pdf`。修改 `report/report.tex` 或各节后，在 `report/` 目录用 XeLaTeX 编译两次。
