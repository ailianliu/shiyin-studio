<img src="web/logo.svg" width="56" alt="拾音">

# 拾音 Shiyin Studio · Mac 版

在 Apple Silicon Mac 上录制和训练自己的音色，把歌曲分成人声和伴奏，再生成翻唱、修音、混音和导出。模型和音频都在本机处理，完成安装后可以离线使用。

**当前分支为 `mac`。** Windows 用户请使用 [main 分支](https://github.com/ailianliu/shiyin-studio/tree/main)。

[使用说明](使用说明.md) · [技术说明和应用打包](技术说明.md) · [第三方组件](THIRD_PARTY.md) · [Apache 2.0 许可证](LICENSE)

## Mac 版功能

- **Apple GPU**　通过 PyTorch MPS 加速人声分离、RVC 训练、续训、翻唱和音高分析。部分音频运算在 CPU 上运行。
- **AI 后期调音**　默认对照原唱调整长音的音准和力度，尽量保留滑音、颤音和换气。可以在同一位置匹配响度，对比处理前后各 12 秒的人声。
- **我的声音**　支持清唱录音、音域分析、版本试听和回退。可导入或导出原版拾音的 RVCv2-40k `voice.safetensors`。文件不含原始录音和续训状态。
- **作品库**　保存干声和不同的混音版本，支持人声美化、齿音控制、混响及 WAV、MP3 导出。Mac 版使用 RVC，不安装 SoulX 模型。

## 在 Mac 上运行

准备原生 arm64 Python 3.12 和 Git。已在 Apple M5 Pro、Python 3.12.16 和 PyTorch 2.14.1 上测试。第一次安装需要联网获取 Python 依赖和 6 个基础模型，权重约 1.26 GB。训练版本和作品会另外占用磁盘。

在终端执行以下命令。若已下载本分支的源码并解压，直接进入源码目录，从创建虚拟环境开始。

```sh
git clone --branch mac --single-branch https://github.com/ailianliu/shiyin-studio.git
cd shiyin-studio
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_mac.py
.venv/bin/python tests/create_demo.py
.venv/bin/python check_install.py
```

首次体验时可以先训练内置的《晴窗》合成音色并生成版本对比样例。若要直接导入已有音色或训练自己的声音，可跳过这一步。

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m tests.make_voice
.venv/bin/python -m tests.make_comparison
```

在项目根目录启动工作台。以后只需执行这一行。

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python studio.py --open
```

打开[本机工作台](http://127.0.0.1:17866/)，点「试用示例曲」，选好音色后点「生成翻唱」。听副歌时点「后期前后对比」，调整后点「重新混音」可另存一版。首次录制清唱时，浏览器会请求麦克风权限。

想从菜单栏打开工作台、声音库和作品库，可按[应用打包说明](技术说明.md)在本机构建 `拾音.app`。源码版与应用版共用本机端口，请一次只运行一个版本。

## 数据与许可

服务仅监听 `127.0.0.1:17866`。源码版使用项目内的 `data/`，应用版使用 `~/Library/Application Support/拾音/data`。请在退出后备份整个数据目录。公开仓库不包含模型权重、私人音色、训练素材、歌曲、成品或应用程序包。

请只使用自己或已获授权的声音和音乐。拾音自有代码使用 [Apache License 2.0](LICENSE)，署名见 [NOTICE](NOTICE)。第三方组件和模型各自适用原有许可。
