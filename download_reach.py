"""Optional public training data. Run python download_reach.py data before retraining."""
import argparse
from hashlib import sha1
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MANIFEST = Path(__file__).resolve().parent / "assets" / "reach_data.json"
RAW = "https://raw.githubusercontent.com/Reyhaneh-Sabbagh/Grasp-Dataset"


def verified(stream, entry, name):
    size = entry["bytes"]
    if not 0 < size <= 20 * 1024**2:
        raise ValueError(f"Invalid manifest size for {name}")
    data = stream.read(size + 1)
    digest = sha1(f"blob {size}\0".encode() + data).hexdigest()
    if len(data) != size or digest != entry["git_blob_sha1"]:
        raise ValueError(f"Size or Git blob mismatch for {name}. No file was replaced.")
    return data


def ensure(path, entry, commit):
    if path.exists() or path.is_symlink():
        with path.open("rb") as src:
            verified(src, entry, path.name)
        return "Verified"
    url = f"{RAW}/{commit}/reaching_features/{path.name}"
    with urlopen(url, timeout=60) as src:
        data = verified(src, entry, path.name)
    # Publish only verified files. Never overwrite another process's download.
    temp = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    try:
        with temp:
            temp.write(data)
        if os.name == "nt":
            os.rename(temp.name, path)  # On Windows this fails if path exists.
        else:
            os.link(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return "Downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    commit = manifest["commit"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Invalid dataset commit")
    args.folder.mkdir(parents=True, exist_ok=True)
    for name, entry in manifest["files"].items():
        if not re.fullmatch(r"Task[13]_Reaching_User[0-9]+\.csv", name):
            raise ValueError("Invalid CSV filename in manifest")
        print(ensure(args.folder / name, entry, commit), name, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Download stopped. {exc}") from exc
