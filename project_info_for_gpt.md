# 0. 项目识别（基于证据）

- 项目当前可识别为一个“手语—语音双向跨模态交互系统”的混合工程。
- 根工作台入口为 `D:\Erenshkigal\sign_speech_bridge\bridge_app.py`，主界面实例化了四个服务：
  - `SLRTRuntimeService`：手语识别与翻译运行层
  - `ASRService`：语音识别
  - `TTSService`：语音合成
  - `SignMatchService`：文字到手语样本匹配【证据：`bridge_app.py` 第 27-32、35-46 行】
- 该工程不是单一模型仓库，而是“现有 TwoStream 手语识别/翻译后端 + 新增桥接层 + 新增 GUI + 新增 ASR/TTS/文本到手语匹配模块”的组合。
- 手语识别与翻译核心后端来自 `SLRT_v1` 备份目录，运行时实际指向原始 `TwoStreamNetwork` 根目录【证据：`slrt_runtime_v2/service.py` 第 12-16、25-28 行】。


# 1. 系统整体结构（推断 + 标注可信度）

## 1.1 结构判断

- 路径 A：`听障人士 -> 健听人士`
  - 输入：手语视频 / 手语图片序列 / 手语图片文件夹序列
  - 中间：TwoStreamSLTService 进行手语识别与翻译
  - 输出：文本结果；如果开关开启，则调用 TTSService 进行语音合成和播放
  - 可信度：高
  - 证据：
    - `bridge_app.py` 第 169-212、449-507 行
    - `slrt_runtime_v2/service.py` 第 25-42 行
    - `tts_edge_v1/service.py` 第 25-86 行

- 路径 B：`健听人士 -> 听障人士`
  - 输入：语音文件，或直接手动输入文本
  - 中间：ASRService 将语音转文字；SignMatchService 从 `CSL-Daily` 标注样本中按文本/Gloss 相似度做匹配
  - 输出：文本结果 + 匹配样本帧预览
  - 可信度：高
  - 证据：
    - `bridge_app.py` 第 293-364、514-564 行
    - `asr_faster_whisper_v1/service.py` 第 20-53 行
    - `text_to_sign_match_v1/service.py` 第 28-64 行

## 1.2 不确定点

- “健听人士 -> 听障人士”路径当前未发现真正的“手语生成模型”。
- 实际实现是“文字/语音 -> 文本 -> 手语样本匹配与帧预览”，不是神经生成式手语视频合成。
- 可信度：高
- 证据：
  - `text_to_sign_match_v1/service.py` 仅加载 `csl-daily.{train,dev,test}` 并做 `SequenceMatcher` 相似度检索，第 32-64 行
  - 未在当前工程中发现 VITS/Tacotron 之外的手语生成模型配置文件或推理代码


# 2. 模块分析（逐模块）

## 2.1 根工作台 GUI

- 文件：`D:\Erenshkigal\sign_speech_bridge\bridge_app.py`
- 作用：
  - 负责双页面切换式 GUI
  - 负责调用 4 个服务模块
  - 负责图片序列逐帧播放
  - 负责结果展示与日志输出
- 技术证据：
  - 模式切换变量 `mode_var`：第 48 行
  - 切换按钮与悬浮提示：第 106-153 行
  - 图片序列逐帧播放：第 405-444 行
  - 模式一执行：第 449-507 行
  - 模式二执行：第 514-564 行

## 2.2 手语识别与翻译运行层

- 文件：`D:\Erenshkigal\sign_speech_bridge\slrt_runtime_v2\service.py`
- 作用：
  - 将新工程与 `SLRT_v1/gui_inference.py` 中的 `TwoStreamSLTService` 对接
  - 提供 `run_image` / `run_image_sequence` / `run_image_folder` / `run_video` / `run_camera`
- 可信度：高
- 证据：第 16、25-42 行

## 2.3 ASR（语音识别）模块

- 文件：`D:\Erenshkigal\sign_speech_bridge\asr_faster_whisper_v1\service.py`
- 作用：
  - 优先加载 `faster-whisper`
  - 失败时回退 `openai-whisper`
- 可信度：高
- 证据：
  - `WhisperModel` 导入：第 30-33 行
  - `whisper.load_model` 导入：第 38-41 行
  - 语音转写主函数：第 48-53 行

## 2.4 TTS（语音合成）模块

- 文件：`D:\Erenshkigal\sign_speech_bridge\tts_edge_v1\service.py`
- 作用：
  - 优先用 `edge_tts` 保存音频文件
  - 失败时回退 `pyttsx3`
  - `speak_text` 会尝试直接播放
- 可信度：高
- 证据：
  - `edge_tts`：第 33-43 行
  - `pyttsx3` 回退：第 49-58 行
  - `winsound` 播放：第 63-77 行

## 2.5 文本到手语样本匹配模块

- 文件：`D:\Erenshkigal\sign_speech_bridge\text_to_sign_match_v1\service.py`
- 作用：
  - 读取 `CSL-Daily` 的 train/dev/test 标注
  - 对输入文本与 `text` / `gloss` 做相似度检索
  - 返回最佳样本的 `sample_name`、`frame_dir`、`split`
- 可信度：高
- 证据：
  - 读取压缩标注：第 32-38 行
  - 合并 train/dev/test：第 40-44 行
  - 相似度检索：第 46-64 行

## 2.6 原始 TwoStream 推理桥接代码

- 文件：`D:\Erenshkigal\sign_speech_bridge\SLRT_v1\gui_inference.py`
- 作用：
  - 接收视频、图片序列、摄像头帧
  - 构造视频张量和关键点张量
  - 加载 S2G、S2T（joint/video/keypoint）和 ensemble 模型
  - 生成 Gloss 和翻译文本
- 可信度：高
- 证据：
  - `TwoStreamSLTService` 定义：第 284-334 行
  - 官方关键点分支：第 337-343、729-759 行
  - S2G 加载：第 485-493 行
  - S2T 三流加载：第 495-503 行
  - Ensemble 加载：第 504-511 行


# 3. 模型识别（重点）

## 3.1 手语识别模型：TwoStream S2G 识别网络

- 模型名称：
  - 配置层命名为 `RecognitionNetwork`
  - 运行时由 `TwoStreamSLTService._load_s2g_model()` 加载 `csl-daily_s2g.yaml`
- 推断类型：
  - 双流视频识别网络
  - 包含 `s3d` 与 `keypoint_s3d`
  - 含 `lateral`、`pyramid`、`visual_head`
- 任务：连续手语识别（Gloss）
- 输入：
  - RGB 视频帧
  - 关键点序列
- 输出：
  - Gloss logits / Gloss decoding 相关输出
- 所在文件：
  - 运行装配：`SLRT_v1/gui_inference.py` 第 485-493 行
  - 模型定义入口：`SLRT_v1/modelling/model.py` 第 17-28 行
  - 配置：`SLRT_v1/experiments/configs/TwoStream/csl-daily_s2g.yaml` 第 1-8、68-77 行
- 是否真实使用：真实使用
- 可置信度：高

## 3.2 TwoStream 视频 backbone：S3D

- 模型名称：`s3d`
- 推断类型：3D CNN
- 任务：视频特征提取 / 手语识别 backbone
- 输入：RGB 视频帧
- 输出：视觉特征，供 `RecognitionNetwork` 使用
- 所在文件：
  - 配置：`csl-daily_s2g.yaml` 第 73-76 行
  - 配置：`csl-daily_s2t_joint.yaml` 第 103-106 行
- 是否真实使用：真实使用（配置中启用）
- 可置信度：高

## 3.3 TwoStream 关键点 backbone：keypoint_s3d

- 模型名称：`keypoint_s3d`
- 推断类型：3D CNN（关键点流）
- 任务：关键点流特征提取
- 输入：79 通道关键点/热图相关输入
- 输出：关键点视觉特征
- 所在文件：
  - 配置：`csl-daily_s2g.yaml` 第 77-80 行
  - 配置：`csl-daily_s2t_joint.yaml` 第 82-85 行
- 是否真实使用：真实使用
- 可置信度：高

## 3.4 手语翻译模型：TranslationNetwork（joint/video/keypoint）

- 模型名称：
  - `TranslationNetwork`
  - 运行时三路：`joint` / `video` / `keypoint`
- 推断类型：
  - Transformer 系列（代码中使用 mBART 相关 tokenizer / pretrained model）
- 任务：手语到文本翻译
- 输入：
  - RecognitionNetwork 输出特征，经 `VLMapper` 映射后送入 TranslationNetwork
- 输出：
  - 解码后的中文文本
- 所在文件：
  - 模型装配：`SLRT_v1/modelling/model.py` 第 39-71 行
  - 运行加载：`SLRT_v1/gui_inference.py` 第 495-503 行
  - Joint 配置：`csl-daily_s2t_joint.yaml` 第 115-130 行
- 是否真实使用：真实使用
- 可置信度：高

## 3.5 翻译基座：mBART

- 模型名称：
  - `MBartForConditionalGeneration`
  - `MBart_Ensemble`
- 推断类型：Transformer Encoder-Decoder
- 任务：文本翻译生成 / 多流集成解码
- 输入：
  - `inputs_embeds` / `attention_mask`
- 输出：
  - `decoded_sequences`
- 所在文件：
  - `SLRT_v1/modelling/translation_ensemble.py` 第 20-34、189-220 行
  - `csl-daily_s2t_joint.yaml` 第 116-130 行
  - `csl-daily_s2t_ensemble.yaml` 第 18-37 行
- 是否真实使用：
  - 单路翻译：真实使用
  - Ensemble：代码中尝试使用，但运行时存在兼容性问题，曾在 GUI 日志中回退到 `joint` 分支
- 可置信度：高

## 3.6 多流集成翻译模型：TranslationNetwork_Ensemble

- 模型名称：`TranslationNetwork_Ensemble`
- 推断类型：多模型集成 + mBART 生成
- 任务：对 `joint / video / keypoint` 三路翻译模型进行融合
- 输入：
  - `inputs_embeds_list`
  - `attention_mask_list`
- 输出：
  - `decoded_sequences`
- 所在文件：
  - `SLRT_v1/modelling/model.py` 第 73-77、102-110 行
  - `SLRT_v1/modelling/translation_ensemble.py` 第 189-220 行
  - `SLRT_v1/gui_inference.py` 第 504-511、610-628 行
  - `csl-daily_s2t_ensemble.yaml` 第 1-37 行
- 是否真实使用：
  - 代码路径中真实调用
  - 但当前本地运行存在兼容性/依赖完整性问题，不能视为“稳定可用”
- 可置信度：高

## 3.7 ASR（语音识别）模型路径 A：faster-whisper

- 模型名称：`faster-whisper`
- 推断类型：Whisper 系列语音识别模型
- 任务：语音转文本
- 输入：音频文件
- 输出：识别文本
- 所在文件：`asr_faster_whisper_v1/service.py` 第 30-33、48-53 行
- 是否真实使用：真实使用（优先分支）
- 可置信度：高

## 3.8 ASR（语音识别）模型路径 B：openai-whisper

- 模型名称：`openai-whisper`
- 推断类型：Whisper 系列语音识别模型
- 任务：语音转文本
- 输入：音频文件
- 输出：识别文本
- 所在文件：`asr_faster_whisper_v1/service.py` 第 38-41、48-53 行
- 是否真实使用：真实使用（回退分支）
- 可置信度：高

## 3.9 TTS（语音合成）路径 A：edge-tts

- 模型名称：`edge-tts`
- 推断类型：在线/接口式语音合成
- 任务：文本转语音
- 输入：文本
- 输出：`mp3`
- 所在文件：`tts_edge_v1/service.py` 第 29-43 行
- 是否真实使用：真实使用（优先分支）
- 可置信度：高

## 3.10 TTS（语音合成）路径 B：pyttsx3

- 模型名称：`pyttsx3`
- 推断类型：本地 TTS 引擎封装
- 任务：文本转语音 / 直接播放
- 输入：文本
- 输出：`wav`
- 所在文件：`tts_edge_v1/service.py` 第 49-58、63-77 行
- 是否真实使用：真实使用（回退和直接播放分支）
- 可置信度：高

## 3.11 文本到手语“生成/展示”路径

- 模型名称：未在项目中发现真正的神经生成模型
- 实际实现：
  - `SignMatchService` 基于 `SequenceMatcher` 对标注文本和 Gloss 做相似度检索
  - 返回 `CSL-Daily` 现有样本帧目录用于展示
- 推断类型：规则/字符串相似度匹配，不是深度学习生成模型
- 任务：文本到手语样本展示
- 输入：文本
- 输出：匹配样本编号、样本帧目录、预览图
- 所在文件：`text_to_sign_match_v1/service.py` 第 46-64 行
- 是否真实使用：真实使用
- 可置信度：高


# 4. 技术栈

- Python：全项目主语言【证据：项目中各模块均为 `.py`】
- Tkinter：主 GUI 与子模块 GUI【证据：`bridge_app.py` 第 5-7 行】
- Pillow（PIL）：图像显示【证据：`bridge_app.py` 第 9-10 行】
- OpenCV / cv2：视频读取、摄像头、图片序列处理【证据：`bridge_app.py` 第 9 行；`gui_inference.py` 第 9、635-666 行】
- PyTorch：TwoStream / Translation 模型实现【证据：`SLRT_v1/modelling/model.py` 第 1-2 行】
- Transformers：mBART 集成翻译【证据：`SLRT_v1/modelling/translation_ensemble.py` 第 2 行】
- faster-whisper / whisper：ASR【证据：`asr_faster_whisper_v1/service.py` 第 30-41 行】
- edge-tts / pyttsx3 / winsound：TTS 与播放【证据：`tts_edge_v1/service.py` 第 9、33-58、63-77 行】


# 5. 可用素材片段（原始文本）

以下片段适合后续让 GPT 提炼成材料表述：

## 5.1 双向目标描述

- 根界面文案（当前项目代码）：
  - `手语识别与翻译、ASR（语音识别）、TTS（语音合成）与文字到手语样本匹配`
  - 证据：`bridge_app.py` 第 97-100 行

## 5.2 手语识别/翻译配置片段

```yaml
task: S2G
input_streams:
  - keypoint
  - rgb
RecognitionNetwork:
  s3d:
  keypoint_s3d:
```

- 证据：`csl-daily_s2g.yaml` 第 1-8、68-80 行

```yaml
task: S2T
TranslationNetwork:
  GlossEmbedding:
  TextTokenizer:
  pretrained_model_name_or_path: pretrained_models/mBart_zh/
```

- 证据：`csl-daily_s2t_joint.yaml` 第 1、115-130 行

```yaml
task: S2T_Ensemble
TranslationNetwork_Ensemble:
  load_ckpts:
  pretrained_model_name_or_path: ../SignLanguageTranslation_Baseline/pretrained_models/mBart_zh/gloss2text_cp_2000_bleu10
```

- 证据：`csl-daily_s2t_ensemble.yaml` 第 1、18-37 行


# 6. 运行方式

## 6.1 根工作台

```bash
python D:\Erenshkigal\sign_speech_bridge\bridge_app.py
```

## 6.2 独立子模块

```bash
python D:\Erenshkigal\sign_speech_bridge\slrt_runtime_v2\app.py
python D:\Erenshkigal\sign_speech_bridge\asr_faster_whisper_v1\app.py
python D:\Erenshkigal\sign_speech_bridge\tts_edge_v1\app.py
python D:\Erenshkigal\sign_speech_bridge\text_to_sign_match_v1\app.py
```

## 6.3 TwoStream 后端权重装载方式

- S2G：`gui_inference.py` 第 485-493 行
- S2T（joint/video/keypoint）：`gui_inference.py` 第 495-503 行
- Ensemble：`gui_inference.py` 第 504-511 行


# 7. 项目结构树

```text
sign_speech_bridge/
├─ bridge_app.py
├─ project_info_for_gpt.md
├─ common_v1/
│  ├─ bridge_paths.py
│  └─ ui_helpers.py
├─ slrt_runtime_v2/
│  ├─ service.py
│  └─ app.py
├─ asr_faster_whisper_v1/
│  ├─ service.py
│  └─ app.py
├─ tts_edge_v1/
│  ├─ service.py
│  └─ app.py
├─ text_to_sign_match_v1/
│  ├─ service.py
│  └─ app.py
├─ bridge_assets_v1/
└─ SLRT_v1/
   ├─ gui_inference.py
   ├─ modelling/
   ├─ experiments/configs/TwoStream/
   └─ results/
```


# 8. 信息缺失

- 未在当前工程中发现真正的“语音 -> 手语生成模型”或“文本 -> 手语视频生成模型”。
- 未在当前工程中发现 OCR 后端（如 `easyocr` / `pytesseract`）的真实使用代码。
- 未在当前工程中发现 Conformer。
- `S2T_Ensemble` 配置要求的路径
  - `../SignLanguageTranslation_Baseline/pretrained_models/mBart_zh/gloss2text_cp_2000_bleu10`
  - 当前本地检查结果为 `False`
  - 因此该官方 ensemble 底座是否完整存在：未在项目中发现
  - 证据：
    - `csl-daily_s2t_ensemble.yaml` 第 37 行
    - 本地路径检查结果：`False`
- 当前 GUI/桥接层中，文本到手语只发现“样本匹配展示”，没有发现生成式 avatar / diffusion / pose-to-video 模型。


# 9. 证据索引

## 9.1 根桥接工程

- `D:\Erenshkigal\sign_speech_bridge\bridge_app.py`
  - 第 27-32 行：4 个服务模块导入
  - 第 35-46 行：服务实例化
  - 第 48 行：模式切换变量
  - 第 106-153 行：切换按钮与悬浮提示
  - 第 203-272 行：模式一工具栏、逐帧播放控制
  - 第 326-364 行：模式二工具栏与文本桥接输入
  - 第 405-444 行：逐帧播放逻辑
  - 第 449-507 行：手语到文本/语音流程
  - 第 514-564 行：语音到文本/手语样本流程

## 9.2 语音识别 / 语音合成 / 文本匹配

- `D:\Erenshkigal\sign_speech_bridge\asr_faster_whisper_v1\service.py`
  - 第 20-53 行
- `D:\Erenshkigal\sign_speech_bridge\tts_edge_v1\service.py`
  - 第 25-86 行
- `D:\Erenshkigal\sign_speech_bridge\text_to_sign_match_v1\service.py`
  - 第 28-64 行

## 9.3 手语识别与翻译后端

- `D:\Erenshkigal\sign_speech_bridge\slrt_runtime_v2\service.py`
  - 第 16、25-42 行
- `D:\Erenshkigal\sign_speech_bridge\SLRT_v1\gui_inference.py`
  - 第 284-334 行：服务主入口
  - 第 337-343 行：官方关键点分支
  - 第 485-511 行：S2G / S2T / Ensemble 加载
  - 第 565-633 行：配置修补与路径重定向
  - 第 635-666 行：视频 / 摄像头读取
  - 第 729-759 行：官方关键点读取
- `D:\Erenshkigal\sign_speech_bridge\SLRT_v1\modelling\model.py`
  - 第 17-28 行：S2G
  - 第 39-71 行：S2T
  - 第 73-77 行：S2T_Ensemble
- `D:\Erenshkigal\sign_speech_bridge\SLRT_v1\modelling\translation_ensemble.py`
  - 第 20-34 行：MBart_Ensemble
  - 第 189-220 行：TranslationNetwork_Ensemble

## 9.4 配置文件

- `D:\Erenshkigal\sign_speech_bridge\SLRT_v1\experiments\configs\TwoStream\csl-daily_s2g.yaml`
  - 第 1-8、68-80 行
- `D:\Erenshkigal\sign_speech_bridge\SLRT_v1\experiments\configs\TwoStream\csl-daily_s2t_joint.yaml`
  - 第 1-16、67-130 行
- `D:\Erenshkigal\sign_speech_bridge\SLRT_v1\experiments\configs\TwoStream\csl-daily_s2t_ensemble.yaml`
  - 第 1-37 行

