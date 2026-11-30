# 制作记录

## 方案和代码结构

训练输入是包含完整双手姿势的相机图像。使用 ImageNet 预训练的 MobileNetV3-Small，替换最后的分类层并微调整个网络，再导出 ONNX 供 Unity Sentis 使用。原型曾用 MediaPipe 提取手部坐标并训练随机森林。旧版的坐标 JSON 无法作为当前图像数据使用，同一个数据目录中的旧 JSON 会被忽略。

| 模块 | 职责 |
| --- | --- |
| `labels.py` | 固定 13 类的输出顺序和输入尺寸 |
| `camera.py` | 采集带标签的照片、本地实时预览 |
| `dataset.py` | 按录制场次发现图像并划分训练和验证集 |
| `model.py` | 图像预处理、MobileNetV3-Small 与模型加载 |
| `training.py` | 微调、验证和保存最佳权重 |
| `exporting.py` | 导出 ONNX、校验 PyTorch 和 ONNX 的输出 |

## 采集与整理

把相机摆在游戏将使用的位置，例如显示器上方。让玩家在画面中央、胸前结印，两只手和指尖完整入镜。采集窗口显示未镜像的完整画面。可以调整距离、照明和背景，并在场次之间放下双手后重新摆出姿势。录制时保持当前类别的动作，换姿势前暂停。

默认每次录制最多保存 60 张，每两张间隔至少 0.25 秒。可用 `--samples` 和 `--interval` 调整。目录结构如下，也可以按同样结构放入已有 JPG 或 PNG：

```text
data/
  rat/
    session-a/
      0001.jpg
    session-b/
      0001.jpg
  ...
  none/
    session-a/
      0001.jpg
    session-b/
      0001.jpg
```

`none` 可采集空画面、双手自然放下、未完成的手印、手势之间的过渡，以及其他日常手势。每个类至少收集两个独立场次。不要把同一段视频截成多个场次，也不要将同一张照片复制到多个场次。需要估计陌生玩家的表现时，用从未出现在训练和验证中的玩家另录一轮实测。

## 训练与验证

程序按类别划分完整录制场次，约五分之一用于验证，每类至少留出一场。训练时做轻微旋转、平移、缩放和亮度变化，保留左右手关系。验证与摄像头预测使用相同的 RGB 缩放流程。安装配置默认使用 CPU 版 PyTorch。

`train` 默认运行 10 轮，批大小为 16，学习率为 0.0003，数据划分种子为 42。训练使用 AdamW 和加权交叉熵。最佳轮次以验证集的宏平均召回率选出，分数相同再比较准确率。

- `models/gestures.pt` 保存最佳权重。
- `models/gestures.metrics.json` 记录划分种子、训练参数、每轮准确率和宏平均召回率、验证混淆矩阵及逐类召回率。混淆矩阵的行是真实类，列是预测类。
- `predict` 默认将低于 0.65 的最高 softmax 分数显示为 `uncertain`。正式使用时，用真实游戏场景验证阈值并检查 `none` 被误判成手印的频率。
- 模型准确率需要真实数据衡量。合成图像可用于检查命令和导出流程。

### 整体手印检测实验

第一阶段从 Lucas 的检测框学习一个覆盖完整双手的方框，使用 MobileNetV3-Small 的 ImageNet 特征和自建的方框回归层。用 Lucas 的原始 train 划分训练，val 选模，test 检查 IoU。三个划分来自同一拍摄者。独立来源的 12 张真人图例可供额外检查，参考方框取自原图中的标注叠层。

第二阶段沿用上一轮的 4,513 张训练图和 86 张 Kaggle 留出图。每张图先经第一阶段预测方框，增加 25% 边距，再用现有分类器训练。摄像头和保存照片使用同一个裁剪函数。对照实验保存在 `models/whole-seal-v1/`，使用自己的检测和分类训练代码。

检测器输出一个候选框，空画面仍会得到候选。上线前需用真实无手势场景和新拍摄者验证漏检、混淆与误触发。现有整帧 ONNX 的输入约定仍适用于整帧模型。整体手印实验在 Unity 中还需要实现检测器和相同的裁剪步骤。

## YOLOX-Nano 结印检测

YOLOX-Nano 从官方 COCO 预训练权重微调。每张正样本使用一个围住整个双手手印的框和一个生肖类别。Lucas 清单已有框和英文类名，数据准备会把原始框转成 COCO 像素坐标，并根据英文标签重排类别编号。输出同时保留英文标签和「子、丑、寅、卯、辰、巳、午、未、申、酉、戌、亥」的显示字符。

默认生成 `data/yolox-coco-v1/`，沿用 Lucas 的 1,050 张训练图、131 张验证图和 19 张测试图。这批图来自同一拍摄者，全部是正样本。每轮在验证集上算 COCO AP 并按 AP 选模。测试集独立留出，供比较摄像头流程时使用。

### 添加自采标注

在图像目录放置 UTF-8 的清单，图像路径相对于清单。正样本的 `box` 为四个以空格分隔、按图片宽高归一化的数，依次是中心横纵坐标、宽、高。空画面、自然手势和换印过渡使用 `none`，方框留空。每位拍摄者的全部场次放在同一划分中。

```csv
image,split,participant,label,box
p01/rat-001.jpg,train,p01,rat,0.50 0.55 0.35 0.42
p01/transition-001.jpg,train,p01,none,
p02/ox-001.jpg,val,p02,ox,0.47 0.51 0.37 0.40
p03/tiger-001.jpg,test,p03,tiger,0.48 0.52 0.32 0.43
```

准备新版本时指定新目录。只使用自采数据时加 `--no-lucas`。准备脚本会检查自采拍摄者是否跨划分。未标框的分类数据、增强图和合成图可在完成对应的框标注后加入。

```powershell
.\.venv\Scripts\python.exe train_yolox.py prepare --manifest data/seal-boxes/manifest.csv --dataset data/yolox-coco-v2
```

### 安装训练环境

下面用独立的 Python 3.12 虚拟环境和 CUDA 12.1 版 PyTorch。YOLOX 源码版本和预训练权重路径与训练脚本的默认值一致。已有环境可直接训练。

```powershell
$toolchain = 'models/yolox-toolchain'
$revision = '6ddff4824372906469a7fae2dc3206c7aa4bbaee'
New-Item -ItemType Directory -Force $toolchain | Out-Null
Invoke-WebRequest "https://codeload.github.com/Megvii-BaseDetection/YOLOX/zip/$revision" -OutFile "$toolchain/source.zip"
Expand-Archive "$toolchain/source.zip" -DestinationPath $toolchain
Invoke-WebRequest 'https://github.com/Megvii-BaseDetection/storage/releases/download/0.0.1/yolox_nano.pth' -OutFile "$toolchain/yolox_nano.pth"
.\.venv\Scripts\python.exe -m venv "$toolchain/venv"
$detectorPython = "$toolchain/venv/Scripts/python.exe"
& $detectorPython -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
& $detectorPython -m pip install 'numpy<2' loguru tqdm thop tabulate psutil tensorboard pycocotools 'onnx>=1.17,<2' opencv-python==4.11.0.86 packaging onnxruntime
& $detectorPython -u train_yolox.py train --epochs 30 --batch-size 8 --fp16
```

每次实验可用 `--output` 指定新目录。默认输出到 `models/yolox-seals-v1/`。训练日志和 TensorBoard 记录保存在该目录。脚本用 ONNX Checker 校验导出文件，并比较 PyTorch 与 ONNX Runtime 的输出。

需要从已有权重重新导出时，用 `train_yolox.py export` 加上检查点路径。首轮五轮基线保存在 `models/yolox-seals-baseline/`，131 张 Lucas 验证图上的最佳 COCO mAP（IoU 0.50–0.95）为 86.75%。这批图用于选模型，验证仍限于同一位拍摄者。

检测版 ONNX 输入为 `[1,3,416,416]` 的 float32 BGR 像素，值域为 0 到 255。等比例缩放后在右侧和底部填充 114。输出 `[1,3549,17]` 的每条记录包含解码后的中心坐标、宽高、目标分数和十二类分数。将目标分数与类别分数相乘，做阈值筛选和 NMS，再把坐标映射回原图。Unity 中的类别顺序和显示字符从 `seals.json` 读取。

参考 [YOLOX 自定义数据训练](https://yolox.readthedocs.io/en/latest/train_custom_data.html) 和 [Kazuhito00 的训练笔记本](https://github.com/Kazuhito00/YOLOX-Colaboratory-Training-Sample/blob/main/YOLOX_Colaboratory_Training_Sample.ipynb)。

### 用参考权重微调十二类检测模型

本地迭代模型从 Kazuhito00 的参考 ONNX 恢复权重，先校验原始输出，再按生肖字符选出十二类。微调只更新类别输出层，冻结其余参数和 BatchNorm 统计量。训练集仍来自已筛查公开图片。录像仅用于回归评估。

```powershell
$detectorPython = '.\models\yolox-toolchain\venv\Scripts\python.exe'
& $detectorPython restore_yolox_reference.py
& $detectorPython -u train_yolox.py train --dataset data/yolox-coco-balanced-v2 --weights models/yolox-toolchain/reference-twelve-class.pth --output models/yolox-seals-reference-tuned-v1 --class-head-only --lr-scale 0.02 --epochs 3 --batch-size 16 --fp16
```

使用重新导出的 ONNX 和同名 JSON，沿用上文的检测版输入和输出约定。左边是微调版，右边是原版，同帧预览使用 `test_yolox_model.py --compare-reference`。

## 导出到 Unity

执行 `.\.venv\Scripts\python.exe -m naruto_gestures export`，把生成的 `gestures.onnx` 和 `gestures.json` 一起保存。导出会运行 ONNX Checker，并用同一个测试张量比较 PyTorch 与 ONNX Runtime 的输出。将 ONNX 文件导入 Unity 的 Assets 目录，用项目中的 Sentis/Inference Engine 包加载模型。类别索引从 JSON 的 `labels` 读取。

| 字段 | 约定 |
| --- | --- |
| 输入 | `images`，FP32，形状 `[1, 3, 224, 224]`（NCHW） |
| 像素 | 完整相机画面双线性缩放到 224 × 224，RGB 通道顺序，范围 0 到 1 |
| 方向 | 与采集画面一致，图像第一行在顶部，禁止额外镜像或中心裁剪 |
| 归一化 | ImageNet 均值和标准差已写进模型 |
| 输出 | `logits`，形状 `[1, 13]`，应用 softmax 后取最高分 |
| ONNX | opset 15，固定单图输入 |

在 Unity 里先用同一张保存的照片对照 Python 推理，检查纹理方向、RGB 顺序、缩放以及输出类别索引，再接实时相机。以下命令输出标签、分数及全部 logits。把路径换成你的样本。

```powershell
.\.venv\Scripts\python.exe -m naruto_gestures predict --image data/rat/session-a/0001.jpg
```

## 验证记录

2026-11-30，在 Windows / Python 3.12 / PyTorch 2.7.1 CPU 环境通过两项数据划分测试和依赖检查。使用 26 张临时合成图像模拟 13 类、每类两个独立场次，完成一轮预训练权重微调并导出 ONNX。ONNX Checker 通过，ONNX Runtime 与 PyTorch 的 logits 在设定误差内一致。临时图像和模型随测试清理。正式验收需要真实摄像头数据，以及在目标 Unity 编辑器和硬件中导入、运行并对照同一张图的输出。

参考：[Torchvision MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) · [PyTorch ONNX](https://docs.pytorch.org/docs/stable/onnx.html) · [Unity 模型导入](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.4/manual/import-a-model-file.html)
