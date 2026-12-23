# 本机人声分离

使用 [Kimberley Jensen 的人声模型](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model)，下载 [Kijai 转换的 FP16 安全张量权重](https://huggingface.co/Kijai/MelBandRoFormer_comfy/tree/main)。本地的 `.venv/bin/python download_mac.py separation/MelBandRoformer_fp16.safetensors` 只用于安装或修复。它会核验 SHA-256。日常使用无需联网。

本目录的推理程序按 [Mel-Band RoFormer 论文](https://arxiv.org/abs/2310.01809)、[Phil Wang 的公开实现](https://github.com/lucidrains/BS-RoFormer) 和模型配置编写。LICENSE 对应上游的 MIT 代码许可。模型权重与音乐作品另有各自的权利归属。

每个窗口处理 8 秒立体声，间隔 2 秒。按窗加权重叠相加生成双声道人声，再从原曲中减去该轨得到伴奏。原唱和和声均可能保留在人声轨。对于多人合唱、强混响或主唱与乐器重叠的录音，仍可能有串音。

用本项目 Python 运行 `tests/separation_check.py --model` 可检查不同长度的片段是否对齐，并测量合成演示曲上两个分轨的信号失真比。这个测试用于发现模型加载、频段或拼接错误，不能据此推断任意真实歌曲的分离质量。
