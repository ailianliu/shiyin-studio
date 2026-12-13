<img src="web/logo.svg" width="56" alt="拾音">

# 拾音 Shiyin Studio

用自己的声音做一首翻唱。从录音、训练、分离人声，到修音和导出，在同一个中文工作台完成。音频处理在本机运行，安装完成后可离线使用，无需 API 密钥。

[使用说明](使用说明.md) · [技术说明](技术说明.md) · [第三方组件](THIRD_PARTY.md) · [Apache 2.0 许可证](LICENSE)

## 可以做什么

| 想做的事 | 在工作台里的入口 |
| --- | --- |
| 录下自己的声音 | **我的声音** 提供提词器、录音向导、清唱时长和音域统计 |
| 持续调整音色 | 追加录音、筛选素材、续训或从头训练，回听同一句并切换训练版本 |
| 只要伴奏或独唱 | **仅分离人声** 后可分别下载，也可直接导入已有的两条分轨 |
| 用训练出的音色翻唱 | **经典翻唱** 沿用原唱的旋律和节奏，可调音色融合度和人声八度 |
| 把长音和轻重修自然 | **录音室精修** 提供三档预设、颤音保护及异常跳音检查，支持同位置试听 |
| 尝试另一种演唱方式 | 可选的 **SoulX 演绎** 使用短清唱作为参考，可先生成 12 秒小样 |
| 导出多个版本 | 调整人声音色、齿音、音量、混响和延迟，分别保存人声、WAV 或 MP3 成品 |

## 在 Windows 上安装

已在 Windows x64、Python 3.13 和支持 CUDA 的 NVIDIA 显卡上测试核心流程。训练需要可用的 CUDA 环境。先安装 64 位 Python 3.13、PowerShell 7 和兼容的 NVIDIA 驱动，确保可以使用 curl.exe。

下载源码并解压，或使用 Git 获取项目。在项目根目录打开 PowerShell 7。

~~~powershell
git clone https://github.com/ailianliu/shiyin-studio.git
cd shiyin-studio
.\install.ps1
~~~

已经解压源码时，只需执行最后一行。安装脚本在项目内创建 .venv，安装 PyTorch 和 Python 依赖，下载并校验基础权重，再用程序生成一首 29 秒的示例曲《晴窗》。首次安装需要网络。基础模型约 1.26 GB，Python 依赖、训练版本和作品另外占用空间。

- 默认使用 PyTorch 的 CUDA 13.0 软件源。若显卡驱动适配 CUDA 12.8，新环境可用 `.\install.ps1 -TorchIndex cu128`。
- 需要 SoulX 时，首次可运行 `.\install.ps1 -SoulX`，已安装基础版也可以单独运行 `.\setup_soul_weights.ps1`。额外模型约 3.08 GB。
- 若已有可用的 Python 3.13 虚拟环境，先安装支持 CUDA 的 PyTorch，再用 `python -m pip install -r requirements.txt` 安装依赖。分别运行 setup_rvc.ps1、setup_separation.ps1、setup_similarity.ps1 和 `python tests/create_demo.py`。这时可直接用 `python -X utf8 studio.py --open` 启动。
- 安装脚本从公开模型站点下载文件，部分脚本在失败时会尝试镜像。权重摘要和预期位置见 [check_install.py](check_install.py)。请先了解[各组件及模型的使用条件](THIRD_PARTY.md)。

## 第一次使用

1. 双击 **启动拾音.cmd**，浏览器会打开 [本机工作台](http://127.0.0.1:17866/)。也可以在 PowerShell 中运行 `.\.venv\Scripts\python.exe -X utf8 studio.py --open`。
2. 想先看效果，可以点「试用示例曲」再点「仅分离人声」。示例曲由程序合成，只有模拟演唱的音节。
3. 在「我的声音」按向导录制自己的清唱。先收集约 10 分钟干净、自然的独唱，选择「保存并训练」。
4. 回到「翻唱工作台」，选择有主唱的歌曲和自己的音色，点「生成翻唱」。在「新歌声」和「成品」之间切换，检查人声和伴奏。
5. 想修饰个别长音，选择「录音室精修 → 唱片级精修」，拖到副歌点「精修前后」。喜欢这个版本就点「重新混音」另存，原始干声和旧成品都会保留。

多人合唱、强混响和分轨残留会影响换声效果。精修侧重局部音准和力度，不能保证消除失真，也不会重编伴奏。更多操作和排查见[使用说明](使用说明.md)。

## 示例和测试

基础安装会生成示例曲。**可选**的示例音色和两版对比音频需要额外训练。请在工作台空闲时执行。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m tests.make_voice
.\.venv\Scripts\python.exe -X utf8 -m tests.make_comparison
~~~

环境和测试可分别用以下命令检查。测试使用合成音频，音色比较测试需要基础安装带来的 CAM++ 权重和示例曲。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 check_install.py
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
~~~

## 隐私和使用范围

服务仅监听 127.0.0.1。请只处理自己或已获授权的声音和音乐。录音、训练特征和模型可能包含可识别的个人声音信息，请妥善保管。

源码仓库不含真人录音、声库、歌曲、成品、模型权重或 Python 运行环境。本机的 data/ 保存录音、音色、作品和任务记录，models/ 保存基础模型。两者均已加入 Git 忽略列表。请勿将本地项目目录整体打包公开。

## 开源许可

拾音的自有代码采用 [Apache License 2.0](LICENSE)（SPDX 标识 `Apache-2.0`），允许使用、修改、分发和商用。分发时请随附许可证，保留适用的版权和[署名声明](NOTICE)，并在改动过的文件中标明修改。

[第三方组件和模型](THIRD_PARTY.md)各自适用原有许可。项目代码的授权不包含任何人的声音、训练录音、歌曲或翻唱成品。
