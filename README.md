# Naruto 十二生肖结印识别

用标注好的双手图像微调 PyTorch MobileNetV3-Small，导出 ONNX 供 Unity Sentis 推理。模型输出 13 类，包括十二生肖和 `none`。

## 快速开始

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
