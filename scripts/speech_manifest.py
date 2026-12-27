"""Prepare release assets using the catalogue's pinned shared files."""

import hashlib
import json
from pathlib import Path


def prepare(dest: Path, name: str):
    source = Path(__file__).resolve().parents[1] / "addons" / name / "addon.json"
    pack = json.loads(source.read_bytes())
    summary = {
        "speech": "The decoder uses blockwise 4-bit matrix weights. The encoder uses half-precision weight storage.",
        "qwen-align": "Includes the local boundary head.",
        "omni-align": "Exposes logits for the requested characters.",
    }
    notice = (
        f"{pack['name']}\n{pack['homepage']}\nApache License 2.0\n\n"
        "Modified for Lumit. Converted to ONNX. "
        + summary.get(pack["model"]["arch"], summary["speech"])
        + "\n"
    )
    (dest / "NOTICE.txt").write_text(notice, encoding="utf-8", newline="\n")
    files = pack["platforms"]["any"]["downloads"]
    prefix = f"https://github.com/luminalmvm/lumit-addons/releases/download/{name}-"
    for entry in files:
        if entry["url"].startswith(prefix):
            path = dest / entry["dest"]
            with path.open("rb") as stream:
                entry["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            entry["size"] = path.stat().st_size
    pack["size"] = sum(f["size"] for f in files)
    (dest / "addon.json").write_text(
        json.dumps(pack, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
