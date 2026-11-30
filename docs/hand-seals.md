# 十二生肖结印图鉴与数据来源

采集时先对照真人图例确认指尖朝向、手掌朝向和两手的相对位置。表中的英文原名是常见的公开数据标签，导入时统一使用本项目的目录名。

| 生肖 | 项目标签 | 常见英文标签 | 真人图例 |
| --- | --- | --- | --- |
| 鼠 | `rat` | Rat | [查看鼠印](https://user-images.githubusercontent.com/37477845/95611897-6d032d00-0a9d-11eb-86c4-de1c50c0d7b6.jpg) |
| 牛 | `ox` | Ox | [查看牛印](https://user-images.githubusercontent.com/37477845/95611906-6ffe1d80-0a9d-11eb-9054-4e68c42e52ca.jpg) |
| 虎 | `tiger` | Tiger | [查看虎印](https://user-images.githubusercontent.com/37477845/95611912-712f4a80-0a9d-11eb-8cb8-fc7097e16f60.jpg) |
| 兔 | `rabbit` | Hare | [查看兔印](https://user-images.githubusercontent.com/37477845/95611915-72607780-0a9d-11eb-9995-66524ce4f978.jpg) |
| 龙 | `dragon` | Dragon | [查看龙印](https://user-images.githubusercontent.com/37477845/95611920-7391a480-0a9d-11eb-8e74-db39acf90f83.jpg) |
| 蛇 | `snake` | Snake | [查看蛇印](https://user-images.githubusercontent.com/37477845/95611922-742a3b00-0a9d-11eb-8a21-8bdf207db9bb.jpg) |
| 马 | `horse` | Horse | [查看马印](https://user-images.githubusercontent.com/37477845/95611928-755b6800-0a9d-11eb-86c0-67605ffd6e9b.jpg) |
| 羊 | `goat` | Ram | [查看羊印](https://user-images.githubusercontent.com/37477845/95611930-768c9500-0a9d-11eb-81c6-067b632dc43d.jpg) |
| 猴 | `monkey` | Monkey | [查看猴印](https://user-images.githubusercontent.com/37477845/95611931-77252b80-0a9d-11eb-97d6-e3efc6f1aac3.jpg) |
| 鸡 | `rooster` | Bird | [查看鸡印](https://user-images.githubusercontent.com/37477845/95611935-77bdc200-0a9d-11eb-95e1-feb8bf7f61de.jpg) |
| 狗 | `dog` | Dog | [查看狗印](https://user-images.githubusercontent.com/37477845/95611936-78eeef00-0a9d-11eb-90b3-f565e4763c50.jpg) |
| 猪 | `pig` | Boar | [查看猪印](https://user-images.githubusercontent.com/37477845/95611938-7a201c00-0a9d-11eb-9d5f-1daf2405f20f.jpg) |

真人图例来自 [Kazuhito00 的十二生肖结印对照表](https://github.com/Kazuhito00/NARUTO-HandSignDetection/blob/main/README_EN.md#kind-of-hand-sign)。

本地总览在 `data/sources/reference/overview.jpg`。图例含检测框和文字，供拍摄时对照。

## 公开候选数据

- Kaggle 数据卡将授权标为 Unknown。作者为个人用途额外定义了 `zero` 手印，归档时保留原标签。项目的 `none` 仍按下方规则自采。 [Kaggle Naruto Hand Sign Dataset](https://www.kaggle.com/vikranthkanumuru/naruto-hand-sign-dataset/activity)
- [Roboflow Universe 的 Naruto Hand Sign v4](https://universe.roboflow.com/adityas-workshop-kr2u8/naruto-hand-sign-cyq8u) 标注为 CC BY 4.0，页面列出 6,146 张图、十二种手印和物体检测框。导入分类数据时只保留能确定唯一目标类别的图像。两个来源可能存在重复，合并前按原图和拍摄来源查重。

- [Roboflow v4 导出页](https://universe.roboflow.com/adityas-workshop-kr2u8/naruto-hand-sign-cyq8u/dataset/4) 列出训练 4,302、验证 1,229、测试 615 张。该版本把图片缩放至 416 × 416，未额外增强。COCO JSON 导出需要登录。另一个 vgu 项目的同名版本也列出 6,146 张，数量暂不叠加，拿到标注包后再检查重叠。
- 本地收到的 Roboflow COCO 导出包含 6,142 张图。排除 4 张无标注的图后，训练 4,297、验证 1,228、测试 613 张，原划分保持不变。按文件哈希和导出中的原始文件名检查未发现重复。十二类都有框，其中羊印原名为 `ram`，映射到项目的 `goat`，三个划分分别为 354、103、35 张。整理后的数据和 24 张带框抽查图位于 `data/yolox-coco-roboflow-v4/`。
- [ben-tiki 的 GitHub 数据](https://github.com/ben-tiki/naruto-handsign-dataset) 有 2,334 张原始图和 7,002 张增强图，含十一种生肖手印及 `release`。缺少羊印、检测框和明确的授权说明，目前作为候选。

### 本地 Kaggle 候选集

原始包位于 `data/sources/kaggle.zip`，整理后的图片位于 `data/sources/kaggle-pure/<标签>/<原始划分>/`。同目录下的 `manifest.csv` 记录项目标签、原始 train/test 划分、文件路径和 SHA-256。已逐张解码并移除 4 张文件内容完全相同的重复图。

| 标签 | 张数 | 标签 | 张数 |
| --- | ---: | --- | ---: |
| `rat` | 130 | `horse` | 162 |
| `ox` | 176 | `goat` | 122 |
| `tiger` | 172 | `monkey` | 137 |
| `rabbit` | 184 | `rooster` | 192 |
| `dragon` | 156 | `dog` | 273 |
| `snake` | 151 | `pig` | 182 |

十二种结印共 2,037 张，另有 204 张 `zero`。原始 train/test 划分也用于公开数据基线的训练和选模，其中 `zero` 临时映射到 `none` 输出。原始标签和图片归档照旧保存。目前尚未逐图复核手印和近似重复帧，也未确认独立采集场次。

## 训练数据入库

### 多角度合成样张

为筛选可用于 YOLOX 的合成素材，抽查了 11 类的 22 张平视正中图，与真人图例并排检查。兔印 A/B 的手指伸展不同，羊印 B 的伸指数量需要确认。抽查图保存在 `data/sources/synthetic-yolox-audit/`。这次抽查未把合成样本加入 YOLOX。

当前采用前方九宫格：按俯看、平视、仰看分行，按左侧、正中、右侧分列，上下左右的请求角度均约为 45°。狗印样张及逐张清单位于 `data/sources/synthetic-angle-review/dog/front-grid/`。目标角度由生成提示指定，未经标定。下面记录的环拍样张是早期审阅记录。

狗印之外的 11 类集中归档于 `data/sources/synthetic-front-grid-v1/`。每类使用同一真人参考生成两套九宫格 A/B，改变肤色、袖口、光线和背景。目录包含 22 张原始九宫格、198 张切分图、3 张审阅总览及带 SHA-256 的 `manifest.csv`。单图按 `images/<标签>/<高度>/<横向>/<变体>.png` 存放，高度使用 `high`、`level`、`low`，横向使用 `left`、`center`、`right`。牛印两组按原图纠正了前臂走向后重新切分并刷新总览。用户确认开始训练后，这 198 张的状态记为 `approved`，仅加入训练划分。独立的实验输出目录是 `models/kaggle-lucas-front-grid-v1/`。

狗印的前臂构图样张位于 `data/sources/synthetic-angle-review/dog/forearms-orbits/`。手腕和短袖前臂自然延伸出画面，躯干保留在画面外。平视和从上方 15°、30°、45° 俯看各一套，共 48 张切分图。清单记录请求的相机高度和方位，角度未经标定。所有样张保留在审阅区。

首批审阅样张保存在 `data/sources/synthetic-angle-review/`。蛇印和羊印各有一张分镜总览和 12 张按请求角度分组的单图。清单中的角度是生成提示所指定的方位，尚未实测。初查发现部分羊印背面图把手挪到了背后，部分蛇印背面图重复了正面或侧前方。明显错误标为 `reject`，其余标为 `pending-review`。每个手势每 30° 十张的批量生成尚未完成，审阅目录不参与训练。

### 首批训练增强图

`data/sources/augmented-v1/` 共 960 张，每类从 Kaggle 和 Lucas 的上游训练划分各选 10 张原图，每张生成偏暗冷光、偏亮暖光、向左偏移和向右偏移四种版本。偏移版模拟双手在画面中的位置与画面占比变化，保留原片里可见的手指。清单 `manifest.csv` 记录原片路径、SHA-256、变体和用途。

只有原片所属拍摄者被分到训练集时，才加载其增强图。若用 Lucas 做跨拍摄者测试，其整批原图及变体都从训练中排除。冷暖光变化用于模拟成像条件，真实肤色及斜侧视角的覆盖仍需新拍摄者的原片。

已新增 `data/sources/lucas-webcam/`，共 1,200 张真人摄像头图，每类 100 张。其 `manifest.csv` 保留原始路径、划分和检测框。作者用自己的摄像头逐类采集，这批数据可增加一个来源，但仍按单一拍摄者处理。原始 train/val/test 划分只用于溯源，后续按拍摄者分组。 [Lucas Fernando 的采集说明](https://github.com/lucasfernandoprojects/hand-sign-detection#set-up)

继续筛查的来源包括 [yylunxie 的十二类数据](https://universe.roboflow.com/yylunxie/naruto-hand-sign-p8toe) 和 [cs 的 Naruto Hand Seals](https://universe.roboflow.com/cs-pw2ff/naruto-hand-seals-4qrkp)。目前尚未确认其中有多少独立拍摄者、侧视原片或与现有数据重复的图片。

下一轮优先检查牛、兔和鸡。当前基线的留出数据中，牛印只识别对 2/7 张，其中 3 张被判为兔。鸡印识别对 2/4 张，另外两张被判为龙和马。样本数较少，补充各类时也保留猴、狗、猪等现场表现较好的类别。

优先筛选正面、斜左和斜右的实拍图，再补轻微俯拍、仰拍与不同距离。可以从左右各约 15–30° 开始，保留两只手及指尖。肤色、光线、背景和视角应跨类别分布。以可确认的拍摄者和原始场次归档，避免同一个人的连拍和增强图跨训练与测试集。

- 将下载归档和待审核图片保存在 `data/sources/`。对照图例，优先挑出姿势正确、双手和指尖完整可见、视角接近实际游戏摄像头的真人照片。
- 录制真人数据时覆盖不同演员、背景、光照和距离。原始视频、连拍、重复图和增强版本沿用同一个来源场次。来源场次无法确认的外部图像继续留在候选区。
- 将确认过的素材放入 `data/<项目标签>/<独立场次>/`。每个类别至少需要两个独立场次。另用未参加训练和验证的玩家实测，以检查对新玩家的表现。
- 自采 `none`，覆盖空画面、自然手势、未完成的手印和切换动作。十二类结印图例的公开数据无法替代游戏场景中的负样本。

采集命令与输入约定见 [项目 README](../README.md) 和 [制作记录](pipeline.md)。
