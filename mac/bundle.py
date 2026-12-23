"""Stage the local macOS application with a relocatable arm64 Python runtime."""
import json
from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from check_install import MODELS

res = root / 'package/拾音.app/Contents/Resources'
python = res / 'python'
studio = res / 'studio'
lib = Path('lib/python3.12')


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def tree(src, dest, *exclude):
    ignore = shutil.ignore_patterns('__pycache__', '.DS_Store', '*.pyc', *exclude)
    shutil.copytree(src, dest, ignore=ignore)


def main():
    base = Path(sys.base_prefix)
    if sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 12) or not (base/'lib/libpython3.12.dylib').is_file():
        raise SystemExit('请使用基于可重定位 Python 3.12 的独立虚拟环境。')
    if res.parent.parent.exists():
        raise SystemExit('输出目录已有拾音.app，请先将其移到别处。')
    # Only use the generated demo. Never copy an entire user library into the bundle.
    demo = root / 'data/voices' / ('0' * 31 + '1')
    info = json.loads((demo / 'info.json').read_text())
    if info.get('demo') is not True or info['id'] != demo.name:
        raise SystemExit('需要使用 tests.make_voice 生成的合成示例音色。')
    for name in ('info.json', 'voice.safetensors'):
        copy(demo / name, studio / 'demo/voice' / name)
    for name in ('song.wav', 'music.wav', 'vocals.wav'):
        copy(root / 'demo' / name, studio / 'demo' / name)
    for name in MODELS:
        copy(root / 'models' / name, studio / 'models' / name)
    for path in root.glob('*.py'):
        if path.name not in {'soul_layers.py', 'soul_whisper.py', 'soul_performance.py', 'download_mac.py'}:
            copy(path, studio / path.name)
    for name in ('LICENSE', 'NOTICE', 'THIRD_PARTY.md'):
        copy(root / name, studio / name)
    tree(root / 'vendor', studio / 'vendor', 'SoulX-Singer')
    tree(root / 'web', studio / 'web', 'example', 'soul.js', 'soul.css')
    for name in ('compare.json', 'reference.wav', 'v1.wav', 'v2.wav'):
        copy(root / 'web/example' / name, studio / 'web/example' / name)
    for name in ('bin/python3.12', 'lib/libpython3.12.dylib'):
        copy(base / name, python / name)
    tree(base / lib, python / lib, 'site-packages')
    tree(Path(sys.prefix) / lib / 'site-packages', python / lib / 'site-packages', 'pip', 'pip-*.dist-info')
    copy(root / 'requirements.txt', res / 'requirements-mac.txt')
    print(res)


if __name__ == '__main__':
    main()
