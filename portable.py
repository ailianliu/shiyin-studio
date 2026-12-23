"""Import and export only Shiyin's inference-only RVCv2-40k safetensors."""
from functools import lru_cache
import json
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
import time
import unicodedata

import numpy as np
from safetensors import SafetensorError, safe_open

import library

MAX_BYTES = 180 * 1024**2
_MAX_HEADER = 256 * 1024
_MODEL = 'voice.safetensors'
_INVALID = '请选择拾音导出的 RVCv2-40k 音色文件（.safetensors），不支持训练存档或其他模型。'


@lru_cache(maxsize=1)
def _shapes():
    # Derive the exact inference layout without allocating or loading weights.
    import torch
    from voice import generator
    with torch.device('meta'):
        net = generator()
        del net.enc_q
        return {k: list(v.shape) for k, v in net.state_dict().items()}


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError(_INVALID)
    return obj


def _validate(path):
    # Bound the JSON parser and reject ambiguous duplicate keys. Safetensors
    # enforces complete, non-overlapping binary ranges before reading values.
    try:
        with path.open('rb') as stream:
            length = int.from_bytes(stream.read(8), 'little')
            if not 2 <= length <= _MAX_HEADER:
                raise ValueError(_INVALID)
            header = json.loads(stream.read(length).decode('utf-8'), object_pairs_hook=_unique_fields)
        if not isinstance(header, dict):
            raise ValueError(_INVALID)
        with safe_open(str(path), framework='numpy') as store:
            meta = store.metadata() or {}
            if (set(meta) != {'version', 'epochs', 'steps'} or meta['version'] != 'RVCv2-40k'
                    or not re.fullmatch('[1-9][0-9]{0,6}', meta['epochs'])
                    or not re.fullmatch('[1-9][0-9]{0,9}', meta['steps'])):
                raise ValueError(_INVALID)
            epochs, steps = int(meta['epochs']), int(meta['steps'])
            if not epochs <= steps <= 2**31 - 1 or epochs > 1_000_000:
                raise ValueError('音色文件的训练轮数或步数有误。')
            expected = _shapes()
            if set(store.keys()) != expected.keys() | {'features'}:
                raise ValueError('音色文件的参数不完整或与拾音不兼容。')
            for key in store.keys():
                desc = store.get_slice(key)
                shape, dtype = desc.get_shape(), desc.get_dtype()
                if set(header[key]) != {'shape', 'dtype', 'data_offsets'}:
                    raise ValueError(_INVALID)
                if key == 'features':
                    if dtype != 'F16' or len(shape) != 2 or shape[1] != 768 or not 1 <= shape[0] <= 50000:
                        raise ValueError('音色检索特征的尺寸或数据类型有误。')
                elif dtype != 'F32' or shape != expected[key]:
                    raise ValueError('音色参数的尺寸或数据类型有误。')
            for key in store.keys():
                if not np.isfinite(store.get_tensor(key)).all():
                    raise ValueError('音色文件含无效数值，请重新导出。')
            return epochs, steps
    except (UnicodeError, json.JSONDecodeError, SafetensorError, RecursionError, OverflowError) as exc:
        raise ValueError(_INVALID) from exc


def import_voice(source: Path, name: str) -> str:
    """Publish a new standalone voice only after validating a private copy."""
    name = unicodedata.normalize('NFC', name.strip()) if isinstance(name, str) else ''
    if not name or len(name) > 36 or not name.isprintable():
        raise ValueError('请给音色起一个 1 到 36 个字的名称，不能包含控制字符。')
    root = library.VOICES
    if any(str(row.get('name', '')).casefold() == name.casefold() for row in library.catalog(root)):
        raise ValueError('已有同名音色，请换一个名称。')
    source = Path(source)
    attrs = source.lstat()
    if not stat.S_ISREG(attrs.st_mode) or not 8 < attrs.st_size <= MAX_BYTES:
        raise ValueError(_INVALID)
    key = library.uid()
    with TemporaryDirectory(dir=root.parent, prefix='.voice-import-') as folder:
        stage = Path(folder) / key
        stage.mkdir(mode=0o700)
        model = stage / _MODEL
        with source.open('rb') as src, model.open('xb') as dst:
            while chunk := src.read(1024**2):
                if dst.tell() + len(chunk) > attrs.st_size:
                    raise ValueError(_INVALID)
                dst.write(chunk)
            if dst.tell() != attrs.st_size:
                raise ValueError(_INVALID)
        epochs, steps = _validate(model)
        library.write(stage / 'info.json', dict(id=key, name=name, updated=time.time(), demo=False,
                                                imported=True, duration=0, epochs=epochs, steps=steps))
        destination = root / key
        if destination.exists() or destination.is_symlink():
            raise ValueError('音色目录已存在，请重试。')
        stage.rename(destination)
    return key


def _check_id(key):
    if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{32}', key):
        raise ValueError('音色或版本编号有误。')


def _local_file(path):
    if path.resolve() != path.absolute() or not path.is_file() or path.stat().st_nlink != 1:
        raise FileNotFoundError('没有找到对应的本机音色文件。')
    return path


def get_export(key: str, version: str = '') -> tuple[Path, str]:
    """Select an existing standalone or versioned voice. Never export training data."""
    _check_id(key)
    if version != '':
        _check_id(version)
    folder = library.VOICES.resolve() / key
    info = library.read(_local_file(folder / 'info.json'))
    if not isinstance(info, dict) or info.get('id') != key:
        raise ValueError('音色资料与声音库编号不一致。')
    suffix = ''
    if info.get('schema') == 2:
        version = version or info.get('current')
        if not version:
            raise FileNotFoundError('这个声音库尚未训练。')
        _check_id(version)
        versions = info.get('versions')
        row = next((v for v in versions if isinstance(v, dict) and v.get('id') == version),
                   None) if isinstance(versions, list) else None
        if not row or type(row.get('number')) is not int or not 1 <= row['number'] <= 10**7:
            raise FileNotFoundError('没有找到这个音色版本。')
        folder = folder / 'versions' / version
        suffix = f"-V{row['number']}"
    elif version or info.get('schema'):
        raise ValueError('这个音色没有可选的训练版本。')
    name = re.sub(r'[^\w ·（）()-]+', '-', str(info.get('name', '')))[:36].strip(' -') or '音色'
    return _local_file(folder / _MODEL), f'拾音-{name}{suffix}.safetensors'
