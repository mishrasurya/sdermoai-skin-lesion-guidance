"""Download the trained ResNet-50 from the v1.0 GitHub release into models/ and check its SHA-256.

    python tools/fetch_model.py            ->  models/resnet50_tuned.keras
    python tools/fetch_model.py OUT_DIR    ->  OUT_DIR/resnet50_tuned.keras
"""
import hashlib
import json
import os
import sys
import urllib.request

REPO = "mishrasurya/sdermoai-skin-lesion-guidance"
TAG = "v1.0"
NAME = "resnet50_tuned.keras"
SHA256 = "f9c0dd42b9cce0b9751e3c00bc89c7e1739acf30b7e763c9cde9295ee9ab5861"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models")
    release = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"))
    asset = next(a for a in release["assets"] if a["name"] == NAME)
    req = urllib.request.Request(asset["url"], headers={"Accept": "application/octet-stream"})
    data = urllib.request.urlopen(req).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        sys.exit("checksum mismatch: the download is damaged, please try again")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, NAME)
    with open(path, "wb") as fh:
        fh.write(data)
    print(f"saved {path} ({len(data) / 1e6:.1f} MB, checksum ok)")


if __name__ == "__main__":
    main()
