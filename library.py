"""On-disk library shared between the local UI and the GPU worker."""
from pathlib import Path
import json
import os
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SHIYIN_DATA_DIR", ROOT / "data")).expanduser().resolve()
PROJECTS, VOICES, JOBS = (DATA / name for name in ("projects", "voices", "jobs"))
for folder in [PROJECTS, VOICES, JOBS]:
    folder.mkdir(parents=True, exist_ok=True)


def uid():
    return uuid4().hex


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(uid()+".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.025)


def catalog(root):
    rows = []
    for path in root.glob("*/info.json"):
        try:
            rows.append(read(path))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    return sorted(rows, key=lambda r: (r.get("demo", False), -r["updated"]))
