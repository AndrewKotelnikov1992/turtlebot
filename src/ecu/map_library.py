"""Named snapshots of the map server's unique floor-<time_ns>.pgm files."""

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

SIDE_FILES = ("items.json", "dock-marker.json")
# Serialise snapshot publication, sidecar updates and map switches across API workers.
lock = threading.RLock()


def map_id(directory):
    try:
        yaml = (directory / "home.yaml").read_text()
    except FileNotFoundError:
        return None
    match = re.search(r"^image: (floor-[0-9]{1,20})\.pgm$", yaml, re.MULTILINE)
    if not match:
        raise ValueError("Неизвестный формат карты")
    return match[1]


def folder(root, key):
    if not isinstance(key, str) or not re.fullmatch(r"floor-[0-9]{1,20}", key):
        raise ValueError("Выберите карту из списка")
    return root / "maps" / key


def checked_name(name):
    if (
        not isinstance(name, str)
        or not 1 <= len(name.strip()) <= 80
        or not name.strip().isprintable()
    ):
        raise ValueError("Введите название карты от 1 до 80 символов")
    return name.strip()


def default_name(key):
    return time.strftime(
        "Карта %d.%m.%Y %H:%M:%S", time.localtime(int(key[6:]) // 10**9)
    )


def entry(root, key):
    path = folder(root, key)
    if map_id(path) != key or not (path / (key + ".pgm")).is_file():
        raise ValueError("Сохранённая карта недоступна")
    try:
        name = (path / "name.txt").read_text()
    except FileNotFoundError:
        name = default_name(key)
    return {"id": key, "name": name, "created": int(key[6:]) // 10**9}


def rename(root, key, name):
    with lock:
        item = entry(root, key)
        path = folder(root, key)
        item["name"] = checked_name(name)
        (path / "name.tmp").write_text(item["name"])
        (path / "name.tmp").replace(path / "name.txt")
        return item


def delete(root, key):
    """Remove only an inactive snapshot. Never touch the live map or its sidecars."""
    with lock:
        path = folder(root, key)
        if key == map_id(root):
            raise ValueError("Сначала загрузите другую карту или сбросьте текущую")
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Недопустимый каталог карты")
        entry(root, key)
        shutil.rmtree(path)


def sync(root, name=None):
    """Import old and automatic saves and keep only the current map's edits in sync."""
    with lock:
        key = map_id(root)
        if not key:
            return None
        path = folder(root, key)
        if not path.exists():
            path.parent.mkdir(mode=0o700, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                stage = Path(tmp)
                shutil.copyfile(root / "home.yaml", stage / "home.yaml")
                if map_id(stage) != key:
                    raise ValueError("Карта изменилась. Повторите сохранение")
                image = key + ".pgm"
                shutil.copyfile(root / image, stage / image)
                for file in SIDE_FILES:
                    if (root / file).exists():
                        shutil.copyfile(root / file, stage / file)
                if name:
                    (stage / "name.txt").write_text(checked_name(name))
                stage.rename(path)
        else:
            for file in SIDE_FILES:
                src, dst = root / file, path / file
                if not src.exists():
                    dst.unlink(missing_ok=True)
                elif not dst.exists() or src.read_bytes() != dst.read_bytes():
                    tmp = dst.with_suffix(".tmp")
                    shutil.copyfile(src, tmp)
                    tmp.replace(dst)
            if name:
                return rename(root, key, name)
        return entry(root, key)


def listing(root):
    with lock:
        current = sync(root)
        maps = []
        for path in (root / "maps").glob("floor-*"):
            try:
                maps.append(entry(root, path.name))
            except (OSError, ValueError):
                continue
        return {
            "current": current and current["id"],
            "maps": sorted(maps, key=lambda x: x["created"], reverse=True),
        }


def thumbnail(root, key):
    entry(root, key)
    path = folder(root, key)
    preview = path / "preview.png"
    if not preview.exists():
        # Use the same occupied, unknown and free colours as the main map.
        palette = ":".join(
            f"{channel}='if(lt(val,64),{wall},if(lt(val,180),{bg},{free}))'"
            for channel, wall, bg, free in (
                ("r", 179, 19, 46),
                ("g", 203, 30, 68),
                ("b", 216, 38, 80),
            )
        )
        with tempfile.NamedTemporaryFile(dir=path, suffix=".png", delete=False) as tmp:
            output = Path(tmp.name)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(path / (key + ".pgm")),
                    "-vf",
                    "scale=320:220:force_original_aspect_ratio=decrease:flags=neighbor,format=rgb24,lutrgb="
                    + palette,
                    "-frames:v",
                    "1",
                    "-threads",
                    "1",
                    str(output),
                ],
                check=True,
                timeout=8,
            )
            output.replace(preview)
        finally:
            output.unlink(missing_ok=True)
    return preview


def activate(root, key, archive_map):
    """Run only with ROS stopped. Stage all files before retiring the previous map."""
    with lock:
        entry(root, key)
        source = folder(root, key)
        files = [
            key + ".pgm",
            *(f for f in SIDE_FILES if (source / f).exists()),
            "home.yaml",
        ]
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            for file in files:
                shutil.copyfile(source / file, stage / file)
            archive = archive_map(root)
            try:
                for file in files:
                    os.replace(stage / file, root / file)
            except OSError:
                for file in files:
                    (root / file).unlink(missing_ok=True)
                for file in archive.iterdir():
                    file.rename(root / file.name)
                raise
