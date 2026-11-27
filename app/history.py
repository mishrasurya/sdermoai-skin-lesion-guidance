"""Local analysis history: one folder per analysis with record.json and its images.

Nothing leaves this computer. Records can be deleted one by one or all at once.
On a shared server (public demo) each record keeps an anonymous owner id, and listing,
deleting and clearing only touch the records of that owner.
"""
import io
import json
import os
import re
import shutil
import uuid
from datetime import datetime

import matplotlib.cm as cm
import tensorflow as tf
from PIL import Image, ImageOps

FILES = {"original.jpg", "input.png", "heatmap.png", "overlay.png", "thumb.jpg"}
_ID = re.compile(r"^[0-9a-f]{12}$")


class History:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        os.makedirs(root, exist_ok=True)

    def _dir(self, rid):
        if not _ID.match(rid or ""):
            raise KeyError(rid)
        return os.path.join(self.root, rid)

    def save(self, record, raw_bytes, model_input, overlay, owner=None):
        """Store a finished analysis; returns the new record id."""
        rid = uuid.uuid4().hex[:12]
        if owner:
            record["owner"] = owner
        d = self._dir(rid)
        os.makedirs(d)
        try:
            self._write(d, rid, record, raw_bytes, model_input, overlay)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return rid

    def _write(self, d, rid, record, raw_bytes, model_input, overlay):
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        img.thumbnail((640, 640))
        img.save(os.path.join(d, "original.jpg"), quality=90)
        thumb = img.copy()
        thumb.thumbnail((120, 120))
        thumb.save(os.path.join(d, "thumb.jpg"), quality=85)

        Image.fromarray(model_input.astype("uint8")).save(os.path.join(d, "input.png"))
        Image.fromarray(overlay).save(os.path.join(d, "overlay.png"))
        heat = tf.image.resize(record.pop("_cam")[..., None], model_input.shape[:2]).numpy()[..., 0]
        Image.fromarray((cm.jet(heat)[..., :3] * 255).astype("uint8")).save(os.path.join(d, "heatmap.png"))

        record.update(id=rid, created_at=datetime.now().isoformat(timespec="seconds"))
        tmp = os.path.join(d, "record.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(record, fh, indent=2)
        os.replace(tmp, os.path.join(d, "record.json"))  # atomic: never a half-written record

    def get(self, rid):
        try:
            with open(os.path.join(self._dir(rid), "record.json")) as fh:
                return json.load(fh)
        except (KeyError, OSError, ValueError):  # unknown id, missing or damaged record
            return None

    def all(self, owner=None):
        records = [self.get(n) for n in os.listdir(self.root) if _ID.match(n)]
        records = [r for r in records if r and (owner is None or r.get("owner") == owner)]
        return sorted(records, key=lambda r: r["created_at"], reverse=True)

    def file_path(self, rid, name):
        if name not in FILES:
            raise KeyError(name)
        return os.path.join(self._dir(rid), name)

    def delete(self, rid, owner=None):
        d = self._dir(rid)
        if owner is not None and (self.get(rid) or {}).get("owner") != owner:
            raise KeyError(rid)
        shutil.rmtree(d, ignore_errors=True)

    def clear(self, owner=None):
        for r in self.all(owner):
            shutil.rmtree(self._dir(r["id"]), ignore_errors=True)


def fmt_time(iso):
    return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M")
