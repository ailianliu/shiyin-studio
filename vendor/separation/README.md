# 本机人声分离

使用 [Kimberley Jensen 的人声模型](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model)，下载 [Kijai 转换的 FP16 安全张量权重](https://huggingface.co/Kijai/MelBandRoFormer_comfy/tree/main)。本地的 `setup_separation.ps1` 只用于安装或修复。它会核验 SHA-256。日常使用无需联网。

本目录的推理程序按 [Mel-Band RoFormer 论文](https://arxiv.org/abs/2310.01809)、[Phil Wang 的公开实现](https://github.com/lucidrains/BS-RoFormer) 和模型配置编写。LICENSE 对应上游的 MIT 代码许可。模型权重与音乐作品另有各自的权利归属。

每个窗口处理 8 秒立体声，间隔 2 秒。按窗加权重叠相加生成双声道人声，再从原曲中减去该轨得到伴奏。原唱和和声均可能保留在人声轨。对于多人合唱、强混响或主唱与乐器重叠的录音，仍可能有串音。

用本项目 Python 运行 `tests/separation_check.py --model` 可检查不同长度的片段是否对齐，并测量合成演示曲上两个分轨的信号失真比。这个测试用于发现模型加载、频段或拼接错误，不能据此推断任意真实歌曲的分离质量。

## 可选的男女声分离

`DuetSeparator` 使用独立的 [aufr33 BS-RoFormer Male-Female 权重](https://huggingface.co/Politrees/UVR_resources/blob/main/models/Roformer/BandSplit/bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt)，由 `setup_duet.ps1` 校验安装。采用 62 个相邻频带、8 层双轴注意力、末端归一化和两个输出头。频带等参数见 [配置](https://huggingface.co/Sucial/Chorus_Male_Female_BS_Roformer/blob/main/config_chorus_male_female_bs_roformer.yaml)。算法可参考 [ZFTurbo 的 BS-RoFormer 实现](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/models/bs_roformer/bs_roformer.py)。此处未附带模型或示例音频。
