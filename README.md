# Naruto 十二生肖结印识别

用带框和生肖标签的双手图像微调 YOLOX-Nano，导出检测 ONNX 供 Unity Sentis 接入。项目也提供 MobileNetV3-Small 分类基线，输出十二生肖和 `none`，用于对照。

## 浏览器试玩

打开[十二印试玩](https://qsama95.github.io/naturo/)，点击 **开始试玩** 并允许摄像头。网页在本机运行 `webcam-v2`，识别成功时显示对应法阵。四首背景音乐从固定开场曲开始循环，右上角可以静音。

## 在 Windows 上试玩

下载或克隆本仓库的试玩分支，在项目目录打开 PowerShell。使用 Python 3.12 和摄像头即可运行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-preview.txt
.\.venv\Scripts\python.exe test_yolox_model.py
```

预览默认使用 `webcam-v2` 权重。镜头前摆出手印，会显示对应的透明法阵和置信度。开场曲固定为《Raising Fighting Spirit》，其余三首每轮随机播放。按 **Q** 或 **Esc** 退出，加 `--mute` 可静音启动。查看 [webcam-v2 测试报告](models/yolox-seals-webcam-v2/README.md)。

## 项目方向

以十二生肖的标准双手结印为采集基准，建立适合游戏摄像头场景的真人图像集。用十二类结印和 `none` 微调 MobileNetV3-Small，按独立采集场次验证，再导出 ONNX 给 Unity。十二张对照图、公开数据来源、标签别名和入库规则见[十二生肖结印图鉴与数据来源](docs/hand-seals.md)。

本 README 记录当前实现方向。每次需求或设计变更时，同步更新本 README 中受影响的范围、标签、数据约定或使用方式，并同步修订涉及的详细文档。

下一轮优先补充多位拍摄者、不同肤色和真实偏移视角的图片，重点覆盖容易混淆的手印。以未参与训练的玩家在游戏摄像头上的测试结果，比较新版和当前基线的逐类表现。

合成样张的相机范围限定在手势正前方。水平分左斜约 45°、正中和右斜约 45°，高度分俯看约 45°、平视和仰看约 45°。画面保留双手、手腕和自然延伸的前臂。角度用于整理素材，模型仍按手势类别输出。

首批图像增强已整理到 `data/sources/augmented-v1/`，共 960 张，每类 80 张。增强图沿用原片的拍摄者分组，仅用于训练。具体变体和清单见[数据来源说明](docs/hand-seals.md)。

狗印前方九宫格保存在 `data/sources/synthetic-angle-review/dog/front-grid/`。其余 11 类的合成图集中保存在 `data/sources/synthetic-front-grid-v1/`，每类 9 个视角、每视角 2 张，共 198 张。审阅通过的图片仅用于训练，对照实验输出到 `models/kaggle-lucas-front-grid-v1/`。查看[多角度合成记录](docs/hand-seals.md#多角度合成样张)。

## 快速开始

### 按识别表现采集十二种手印

在 PyCharm 中运行 [collect_yolox_samples.py](collect_yolox_samples.py)，或在 PowerShell 中执行：

```powershell
.\.venv\Scripts\python.exe collect_yolox_samples.py
```

默认用试玩版的 `yolox-seals-webcam-v2`，按子到亥的顺序采集。每种先试拍 12 张，再按均分决定总张数。

| 试拍均分 | 总张数（含试拍） |
| --- | ---: |
| 至少 85% | 16 |
| 75% 到低于 85% | 30 |
| 65% 到低于 75% | 55 |
| 低于 65% | 90 |

子印优先补样，至少拍 75 张，低于 65% 则拍 90 张。漏检、串类和低于识别阈值的画面按 0 分计入试拍均分。

每次保存后按提示稍微换角度，再保持手印。模型漏检或串类时，确认自己做的是目标手印，再按**空格**保存稳定画面。按 **Q** 或 **Esc** 随时结束，已拍照片立即保存。

照片和逐帧记录写入 `data/sources/webcam-low-score/<场次>/`。原图没有预览框和文字。清单记录目标类别、模型预测、分数和候选框，样本先留在待审核状态。`summary.json` 记录每种印的试拍均分和实际张数。可用 `--labels 子 巳 亥` 只拍指定手印，或用 `--camera 1` 切换摄像头。

### 用摄像头测试最新版 YOLOX

在 PyCharm 中右键运行 [test_yolox_model.py](test_yolox_model.py)，或在 PowerShell 中执行：

```powershell
.\.venv\Scripts\python.exe test_yolox_model.py
```

识别到手印后，预览会在手部周围显示对应的[透明法阵](assets/seal-rings)，用顶部楷体字标记手印，并在旁边显示置信度。默认阈值为 0.65。按 **Q** 或 **Esc** 关闭。可以用 `--camera 1` 切换摄像头，或用 `--image <路径>` 测试单张照片。

Windows 摄像头预览会从 `assets/musics/naruto_the-raising-fighting-spirit.mp3` 开始播放背景音乐。每轮其余 MP3 随机播放一次，播完再从开场曲开始。退出预览时音乐会停止。加上 `--mute` 可静音启动。

加上 `--compare-reference` 会把同一帧并排交给新模型和相邻目录里的 `naruto-coding` 模型。左侧是当前选择的新模型，右侧是参考项目，两边使用相同的显示阈值。

### 按原项目流程微调 YOLOX-Nano

[train_yolox.py](train_yolox.py) 把完整的双手手印作为一个检测目标。训练时同时学习方框和十二生肖类别。训练完成后导出 ONNX 以及包含中文手印字符和输出顺序的 JSON。

```powershell
.\.venv\Scripts\python.exe train_yolox.py prepare
.\models\yolox-toolchain\venv\Scripts\python.exe -u train_yolox.py train
```

数据准备只需运行一次。默认使用已有的 1,200 张 Lucas 带框图片。训练需要 CUDA 版 PyTorch，环境安装、标注格式和导出约定见[YOLOX 训练说明](docs/pipeline.md#yolox-nano-结印检测)。整帧和两阶段 MobileNet 入口可用于对照。

### 测试整体手印检测模型

在 PyCharm 里使用项目的 `.venv`，右键运行 [test_whole_seal_model.py](test_whole_seal_model.py) 测试摄像头。也可在文件顶部设置 `IMAGE = Path(r"C:\path\to\photo.jpg")` 测试单张图片。实验先预测整个双手手印的方框，再对加边距的裁剪图做 13 类分类。两个权重分别保存在 `models/whole-seal-v1/detector.pt` 和 `models/whole-seal-v1/gestures.pt`。

复现实验时，在 PyCharm 依次运行 [train_seal_detector.py](train_seal_detector.py) 和 [train_seal_classifier.py](train_seal_classifier.py)。第二个脚本用第一个脚本保存的检测器生成训练和验证裁剪图。原有整帧分类入口可用来对照。这个检测器只在有标注手印框的图片上训练，摄像头里没有手印时的误触发率仍需用真实空画面测试。实现和验证说明见[制作记录](docs/pipeline.md#整体手印检测实验)。

### 检查手部追踪裁剪

在 PyCharm 中使用项目的 `.venv`，右键运行 [inspect_hand_tracking.py](inspect_hand_tracking.py)。绿色框是拟用于分类的双手区域，橙色点是 MediaPipe Hand Landmarker 检出的关键点。一只手仍可用来定位扩大后的裁剪框。按 **Q** 或 **Esc** 退出；也可设置脚本顶部的 `IMAGE` 检查已有照片。该入口需要当前环境中的 MediaPipe 和已下载的 `models/hand-tracking-eval/hand_landmarker.task`。当前预测模型仍使用整帧输入，追踪入口用于比较新裁剪方案。

离线抽查中，扩大后的裁剪框在 240 张 Lucas 图片上有 219 张覆盖了至少 90% 的标注框面积，其中虎、蛇、羊各 20 张全部达到该标准。同一拍摄者的照片只能验证裁剪覆盖。实际摄像头跟踪稳定性和新分类模型效果需要分别测量。

### 在 PyCharm 重训

选择项目的 `.venv\Scripts\python.exe` 解释器，打开项目根目录的 [train_model.py](train_model.py)，右键选择 **Run 'train_model'**。也可以在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -u train_model.py
```

默认使用 2,155 张 Kaggle 训练图、1,200 张 Lucas 原图、960 张离线增强图和 198 张审阅通过的前方角度合成图，共 4,513 张。沿用基线的 86 张 Kaggle 留出图选模型，便于对比分数。评估对新拍摄者的表现需要另外留出真人摄像头图像。Lucas 整批作为训练来源。

| 脚本顶部参数 | 默认值 | 作用 |
| --- | --- | --- |
| `EPOCHS` | `5` | 完整遍历训练集的次数。轮数增多会延长训练，验证指标可能先升后降。 |
| `BATCH_SIZE` | `16` | 每次更新使用的图片数。批次变大通常更占内存，每轮的更新次数也会减少。 |
| `LEARNING_RATE` | `0.0003` | AdamW 每次更新权重的步长。过大容易震荡，过小通常收敛较慢。 |
| `SEED` | `42` | 控制分类层初始化、批次顺序和在线增强的随机性。公开数据的验证划分固定。 |
| `USE_OFFLINE_AUGMENTATION` | `True` | 是否加入 960 张预先生成的增强图。关闭后仍保留训练时的随机增强。 |
| `USE_FRONT_GRID` | `True` | 加入前方九宫格数据清单中标记为 `approved` 的单图。关闭后可复现上一轮的训练数据。 |
| `CHECKPOINT` | `models/kaggle-lucas-front-grid-v1/gestures.pt` | 保存最佳模型的位置。对照实验可改用不同目录，保留每次权重和指标。 |

使用 PyTorch 训练、torchvision 加载 ImageNet 预训练的 MobileNetV3-Small 并变换图片、Pillow 读取图像。模型输入为 224 × 224 的 RGB 图像，分类头输出 13 类，训练用 AdamW 和加权交叉熵。OpenCV 用于摄像头测试，ONNX 与 ONNX Runtime 用于导出及校验。

训练后，将 [test_trained_model.py](test_trained_model.py) 顶部的 `CHECKPOINT` 改为 `PROJECT_ROOT / "models" / "kaggle-lucas-front-grid-v1" / "gestures.pt"`，右键运行即可测试。对应的 `gestures.metrics.json` 记录每轮指标、最佳轮次、混淆矩阵和逐类召回率。

### 复现 Kaggle 基线

本地已有 Kaggle 数据时，可先跑公开数据基线，无需打开摄像头。脚本读取整理好的 `data/sources/kaggle-pure/manifest.csv`，用来源的 train 划分训练、test 划分选模型。为沿用现有 13 类接口，暂用来源的 `zero` 手印作为 `none` 的代理。该模型在空画面和日常动作上的表现仍需用对应场景评估。

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -u data/sources/train_kaggle_baseline.py
```

脚本和数据位于本地忽略目录 `data/sources/`。训练过程写在 `naruto_gestures/training.py`，图像预处理和模型定义在 `naruto_gestures/model.py`。基线输出到 `models/kaggle-mobile/`。

在 PyCharm 中选择项目的 `.venv\Scripts\python.exe` 解释器，右键运行 [test_trained_model.py](test_trained_model.py) 即可打开摄像头测试基线模型。按 **Q** 或 **Esc** 退出。要测试单张图片，把脚本顶部的 `IMAGE` 改为照片路径。测试脚本调用本项目的推理代码，Kaggle 提供训练图片。

### 用摄像头采集并训练

在 Windows PowerShell 中打开项目根目录，使用 64 位 Python 3.12。已有 `.venv` 时可直接运行采集命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m naruto_gestures collect rat
.\.venv\Scripts\python.exe -m naruto_gestures collect none
```

打开采集窗口后，按 **空格**开始或暂停。按 **Q** 或 **Esc** 退出。拍到的照片会立即保存。每个类别至少单独运行两次采集，训练程序才有独立场次可做验证。若默认摄像头打不开，可传入 `--camera 1`。

采集完所有类别后执行：

```powershell
.\.venv\Scripts\python.exe -m naruto_gestures train
.\.venv\Scripts\python.exe -m naruto_gestures predict
.\.venv\Scripts\python.exe -m naruto_gestures export
.\.venv\Scripts\python.exe -m unittest
```

首次训练会下载 ImageNet 预训练权重。采集文件和模型产物保存在本地，默认由 Git 忽略。

| 标签 | 动作 | 标签 | 动作 |
| --- | --- | --- | --- |
| `rat` | 鼠 | `horse` | 马 |
| `ox` | 牛 | `goat` | 羊 |
| `tiger` | 虎 | `monkey` | 猴 |
| `rabbit` | 兔 | `rooster` | 鸡 |
| `dragon` | 龙 | `dog` | 狗 |
| `snake` | 蛇 | `pig` | 猪 |
| `none` | 无有效结印 | | |

[制作记录与 Unity 接入说明](docs/pipeline.md)包含采集规范、训练配置、验证指标和模型输入输出约定。
