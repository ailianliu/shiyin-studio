"""Device policy shared by workers and the local Shiyin server."""
import os
from functools import lru_cache

@lru_cache(maxsize=1)
def available():
    import torch
    targets = []
    if torch.backends.mps.is_available():
        targets.append('mps')
    if torch.cuda.is_available():
        targets.append('cuda')
    return tuple(targets + ['cpu'])

def device_for(component):
    requested = os.getenv('SHIYIN_' + component.upper() + '_DEVICE',
                          os.getenv('SHIYIN_DEVICE', 'auto')).strip().lower()
    choices = available()
    if requested in ('', 'auto'):
        return choices[0]
    if requested not in choices:
        raise ValueError(f'所选的计算设备 {requested} 无法使用。可选设备为 {", ".join(choices)}。')
    return requested

def describe():
    d = device_for('rvc')
    if d == 'mps':
        import subprocess
        try:
            chip = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'],
                                            timeout=3, text=True).strip()
        except (OSError, subprocess.SubprocessError):
            chip = 'Apple GPU'
        return f'{chip} · MPS'
    if d == 'cuda':
        import torch
        return torch.cuda.get_device_name(0)
    return 'CPU'
