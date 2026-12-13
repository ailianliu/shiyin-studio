# 第三方组件与模型

本仓库保留运行时所用的上游源码、配置及其许可文本。公开源码不包括第三方模型权重。各组件、模型和用户导入的音频分别适用其权利人的条件。

| 组件 | 用途和本地调整 | 来源 |
| --- | --- | --- |
| Applio | RVC 合成器、判别器、损失函数、RMVPE 与音频预处理。延迟导入可选生成器，梅尔滤组调用本地实现。 | [上游版本](https://github.com/IAHispano/Applio/tree/8463492a80132634fb624a880988a5846b18461d) · [MIT](vendor/Applio/LICENSE) · [使用条款](vendor/Applio/TERMS_OF_USE.md) |
| SoulX-Singer | 选用 SVC 分支。修改 soulxsinger_svc.py、llama.py、mel_transform.py 和 vocoder.py，适配本机 Whisper、Transformer 层和梅尔滤组实现。 | [上游版本](https://github.com/Soul-AILab/SoulX-Singer/tree/81aeb3ae772c70093c3de74dc23c92d983801ae4) · [Apache 2.0](vendor/SoulX-Singer/LICENSE) |
| Mel-Band RoFormer | 依据公开实现及权重配置编写的分轨推理模块。 | [来源和说明](vendor/separation/README.md) · [MIT](vendor/separation/LICENSE) |
| CAM++ | 基于 FunASR 和 3D-Speaker 的本地声纹嵌入与比较。 | [来源和说明](vendor/similarity/README.md) · [MIT](vendor/similarity/LICENSE) |

## 权重获取

| 脚本 | 上游 |
| --- | --- |
| setup_rvc.ps1 | [RVC v2 40 kHz 与 RMVPE](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/e6d0c1a17da07c33557852f9dfa2bd44cc75737d) · [ContentVec](https://huggingface.co/IAHispano/Applio/tree/5cab9acca00deb55a29bc2340acbcfc3568e00b5/Resources/embedders/contentvec) |
| setup_separation.ps1 | [人声分离模型](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model) · [Kijai 转换的权重](https://huggingface.co/Kijai/MelBandRoFormer_comfy) |
| setup_similarity.ps1 | [FunASR CAM++](https://huggingface.co/funasr/campplus) |
| setup_soul_weights.ps1 | [SoulX-Singer](https://huggingface.co/Soul-AILab/SoulX-Singer) · [Whisper Base](https://huggingface.co/openai/whisper-base) |

Python 依赖见 [requirements.txt](requirements.txt)。PyTorch 单独安装。音频转码由 imageio-ffmpeg 提供的 FFmpeg 执行。

## 许可范围

拾音自有代码采用 [Apache License 2.0](LICENSE)，署名见 [NOTICE](NOTICE)。上表所列第三方代码仍按各自的许可证使用。

SoulX-Singer 中的 `flow_matching.py` 标明了 Amphion 的 MIT 许可。`vocoder.py` 包含 Vocos 模块以及来自 ConvNeXt 和 HiFi-GAN 的改编代码。这些部分的版权及 MIT 许可全文见 [SoulX-Singer 第三方声明](vendor/SoulX-Singer/THIRD_PARTY_LICENSES.md)。
