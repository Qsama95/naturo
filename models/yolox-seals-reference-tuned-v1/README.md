# YOLOX-Nano 十二生肖结印微调版

- `seals.onnx` 和 `seals.json` 用于 Python 或 Unity 推理。
- `best_ckpt.pth` 是第 2 轮验证 mAP 最高的训练检查点。
- 初始权重来自 Kazuhito Takahashi 的 NARUTO-HandSignDetection。上游许可与版权声明见 [LICENSE.reference](LICENSE.reference)。[上游模型](https://github.com/Kazuhito00/NARUTO-HandSignDetection/blob/main/model/yolox/yolox_nano.onnx)
- 微调沿用十二生肖类别，只更新分类输出层。训练用筛选后的 Lucas 和 Roboflow 图像，并增加了少数类的采样次数。[Lucas 数据](https://github.com/lucasfernandoprojects/hand-sign-detection) · [Roboflow 数据，CC BY 4.0](https://universe.roboflow.com/adityas-workshop-kr2u8/naruto-hand-sign-cyq8u/dataset/4)

在同一段录屏重建的 129 张稳定结印帧上，以 0.70 为阈值，微调版认对 100 张，原版认对 104 张，两版均无超过阈值的错类。帧之间存在相关性，换印和空画面未计分。

从仓库根目录运行同帧摄像头对比。参考版放在相邻的 `naruto-coding` 目录。

```powershell
.\.venv\Scripts\python.exe test_yolox_model.py --compare-reference
```
