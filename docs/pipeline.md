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
