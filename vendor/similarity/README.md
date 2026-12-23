# 音色比较

工作室用 [FunASR 的 CAM++ 模型](https://huggingface.co/funasr/campplus) 提取两段人声的特征，再计算余弦相似度。模型运行在本机 CPU。日常使用无需联网，模块不上传音频，也不把录音或特征另存到磁盘。调用方若保存特征，应像保管自己的录音一样保管它。

## 如何看数值

分值范围为 −1 到 1。使用同一段参考录音，为各版本播放同一个旋律片段，尽量保持调性、歌词、分轨和混音条件一致。数值越高，代表模型提取的音色特征越接近。适合挑出几版再试听。差距很小时，优先听咬字、气息、高音以及是否有破音。

这个数值没有经过概率校准。0.7 不能读作“有七成像”。模型主要学习说话声，歌唱时的音高、唱法、混响、和声、伴奏残留和麦克风音质都会影响结果。不同歌曲或不同参考录音下的数值不宜直接横比。请勿将该结果用于身份识别、认证或判断录音真伪。

## 输入和实现

- 建议使用 8 到 20 秒清晰独唱。说话录音也能用，歌唱与说话差异可能降低分数。纯乐器和底噪也可能产生数值，请手动确认参考音频有人声。
- WAV 先合并为单声道并重采样至 16 kHz。自动略过明显停顿，保留活动部分附近的 100 毫秒。长录音按最长 20 秒分段，均匀抽取最多 6 段，每段至少要有 1 秒有效声音。对片段向量先归一化再取平均，最后再次归一化。
- `similarity.embedding(path)` 返回 192 维单位向量，`similarity.score(left, right)` 返回余弦相似度。特征提取使用 80 维 Kaldi 风格对数梅尔滤波器组和均值归一化。
- 推理代码按 [FunASR CAM++](https://github.com/modelscope/FunASR/tree/main/funasr/models/campplus) 与 3D-Speaker 的模型结构改写。上游模型代码标注的 MIT 许可见 LICENSE。[公开权重](https://huggingface.co/funasr/campplus/blob/0817bacbf3f87a85962e3b7bbe231ff3c606f404/campplus_cn_common.bin) 的模型页标注 [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)。仅在需要修复模型时运行根目录的 `.venv/bin/python download_mac.py similarity/campplus_cn_common.bin` 联网下载。脚本与本地加载器均核对 SHA-256。
- 根目录执行 `.venv/bin/python -m unittest discover -s tests -p test_similarity.py -v` 可用合成示例进行离线复测。
