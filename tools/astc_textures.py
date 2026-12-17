import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

VERSION = "1"
LADDER = ("10x10", "8x8", "6x6", "4x4")
SIGNATURE_NAME = "adaptive.txt"
STRIP_ROWS = 256


def clean_path(path):
    return os.path.normpath(path).replace("\\", "/")


def parse_block(block):
    width, height = block.split("x")
    return int(width), int(height)


def astc_bytes(width, height, block):
    block_width, block_height = parse_block(block)
    return -(-width // block_width) * -(-height // block_height) * 16


class AstcRules:
    def __init__(self, data):
        self.data = data
        self.input = clean_path(data["input"])
        self.output = clean_path(data["output"])
        self.excludes = [item.strip() for item in data.get("excludes") or []]
        self.custom = {item["asset"]: item for item in data.get("custom") or []}

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def is_excluded(self, path):
        for item in self.excludes:
            if item.endswith("/"):
                if path.startswith(clean_path(item)):
                    return True
            elif item.endswith("/*"):
                if os.path.dirname(path) == clean_path(item[:-2]):
                    return True
            elif path == item:
                return True
        return False

    def custom_entry(self, path):
        if path in self.custom:
            return self.custom[path]
        for asset, entry in self.custom.items():
            if asset.endswith("/"):
                if path.startswith(clean_path(asset)):
                    return entry
            elif asset.endswith("/*") and os.path.dirname(path) == clean_path(asset[:-2]):
                return entry
        return None

    def settings(self, path):
        entry = self.custom_entry(path)
        source = entry or {}

        def pick(name, default=None):
            value = source.get(name)
            return value if value is not None else self.data.get(name, default)

        return {
            "blocksize": pick("blocksize"),
            "quality": pick("quality"),
            "colorprofile": pick("colorprofile"),
            "premultiply": bool(pick("premultiplyAlpha", False)),
            "extra": list(source.get("extraParams") or []) + list(self.data.get("extraParams") or []),
            "custom": entry is not None,
        }

    def block_for(self, path):
        path = clean_path(os.path.relpath(path))
        if not path.endswith(".png") or not path.startswith(self.input + "/") or self.is_excluded(path):
            return None
        return parse_block(self.settings(path)["blocksize"])


def texture_hash(path, settings, block):
    with open(path, "rb") as handle:
        source = hashlib.md5(handle.read()).hexdigest()
    parts = [path, block, settings["quality"], settings["colorprofile"], "true" if settings["premultiply"] else "false"]
    return source + hashlib.md5("//".join(parts + settings["extra"]).encode("utf-8")).hexdigest()


def read_hash(path):
    try:
        with open(path, "rb") as handle:
            length = struct.unpack("<i", handle.read(4))[0]
            return handle.read(length).decode("utf-8")
    except (OSError, struct.error, UnicodeDecodeError):
        return None


def write_hash(path, value):
    data = value.encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<i", len(data)) + data)


def run_encoder(command):
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def compress(encoder, source, output, settings, block):
    command = [encoder, "-" + settings["colorprofile"], source, output, block, "-" + settings["quality"], "-silent", "-j", "1"]
    if settings["premultiply"]:
        command.append("-pp-premultiply")
    run_encoder(command + settings["extra"])


def visible_psnr(source_path, decoded_path):
    with Image.open(source_path) as image:
        source = np.asarray(image.convert("RGBA"))
    with Image.open(decoded_path) as image:
        decoded = np.asarray(image.convert("RGBA"))
    if source.shape != decoded.shape:
        raise ValueError("decoded texture has another size")
    error = 0.0
    count = 0
    for top in range(0, source.shape[0], STRIP_ROWS):
        left = source[top:top + STRIP_ROWS].astype(np.float32)
        right = decoded[top:top + STRIP_ROWS].astype(np.float32)
        visible = left[:, :, 3] > 0
        if not visible.any():
            continue
        left = left[visible]
        right = right[visible]
        left[:, :3] *= left[:, 3:4] / 255.0
        right[:, :3] *= right[:, 3:4] / 255.0
        error += float(np.sum((left - right) ** 2, dtype=np.float64))
        count += left.size
    if count == 0 or error == 0:
        return float("inf")
    return float(10 * np.log10(255 ** 2 / (error / count)))


def measure(encoder, source, texture, settings, folder):
    decoded = os.path.join(folder, "decoded.png")
    run_encoder([encoder, "-d" + settings["colorprofile"][1:], texture, decoded, "-silent", "-j", "1"])
    return visible_psnr(source, decoded)


def ladder_for(settings, pixels, options):
    base = settings["blocksize"]
    if settings["custom"] or settings["premultiply"] or settings["colorprofile"] not in ("cl", "cs") or base not in LADDER:
        return [base]
    steps = [base]
    for block in LADDER[LADDER.index(base) + 1:]:
        width, height = parse_block(block)
        if width < options.min_block:
            break
        if width < 8 and pixels > options.small_texture:
            break
        steps.append(block)
    return steps


def process(path, rules, options):
    settings = rules.settings(path)
    output = clean_path(os.path.join(rules.output, os.path.splitext(path)[0] + ".astc"))
    hash_path = os.path.splitext(output)[0] + ".hash"
    with Image.open(path) as image:
        width, height = image.size
    steps = ladder_for(settings, width * height, options)
    result = {"path": path, "base": steps[0], "raw": width * height * 4, "base_bytes": astc_bytes(width, height, steps[0])}

    if os.path.exists(output):
        stored = read_hash(hash_path)
        for block in steps:
            if stored == texture_hash(path, settings, block):
                return {**result, "block": block, "bytes": astc_bytes(width, height, block), "reused": True, "psnr": None}

    os.makedirs(os.path.dirname(output), exist_ok=True)
    if os.path.exists(hash_path):
        os.remove(hash_path)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(output)) as folder:
        best = None
        for block in steps:
            candidate = os.path.join(folder, block + ".astc")
            compress(options.encoder, path, candidate, settings, block)
            score = None
            if len(steps) > 1:
                score = measure(options.encoder, path, candidate, settings, folder)
            if best is not None and score < best[2] + options.min_gain:
                break
            best = (block, candidate, score)
            if score is None or score >= options.target_psnr:
                break
        block, candidate, score = best
        os.replace(candidate, output)
    write_hash(hash_path, texture_hash(path, settings, block))
    return {**result, "block": block, "bytes": astc_bytes(width, height, block), "reused": False, "psnr": score}


def collect_textures(rules):
    files = []
    for folder, _, names in os.walk(rules.input):
        for name in names:
            path = clean_path(os.path.join(folder, name))
            if name.endswith(".png") and not rules.is_excluded(path):
                files.append(path)
    return sorted(files, key=lambda path: (-os.path.getsize(path), path))


def prune_output(rules, paths):
    expected = {clean_path(os.path.join(rules.output, os.path.splitext(path)[0])) for path in paths}
    removed = 0
    for folder, _, names in os.walk(rules.output):
        for name in names:
            stem, extension = os.path.splitext(name)
            if extension in (".astc", ".hash") and clean_path(os.path.join(folder, stem)) not in expected:
                os.remove(os.path.join(folder, name))
                removed += 1
    return removed


def save_config(path, rules, results):
    data = dict(rules.data)
    custom = list(data.get("custom") or [])
    for result in sorted(results, key=lambda item: item["path"]):
        if result["block"] != result["base"]:
            custom.append({"asset": result["path"], "blocksize": result["block"]})
    data["custom"] = custom
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Compress ASTC textures in parallel and pick smaller blocks only where the quality needs them")
    parser.add_argument("--encoder", required=True, help="Path to astcenc")
    parser.add_argument("--config", default="astc-compression-data.json", help="ASTC settings used by the game build")
    parser.add_argument("--target-psnr", type=float, default=30.0, help="Quality that a texture must reach before smaller blocks are tried")
    parser.add_argument("--min-gain", type=float, default=1.0, help="Smallest quality gain in dB that justifies a smaller block")
    parser.add_argument("--min-block", type=int, default=6, help="Smallest block picked automatically")
    parser.add_argument("--small-texture", type=int, default=1048576, help="Only textures up to this many pixels may use blocks smaller than 8x8")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="Parallel workers")
    parser.add_argument("--report", help="JSON file that receives a summary of the run")
    options = parser.parse_args()

    if not os.path.exists(options.encoder):
        sys.exit(f"astcenc was not found: {options.encoder}")
    options.encoder = os.path.abspath(options.encoder)
    os.chmod(options.encoder, 0o755)

    started = time.time()
    rules = AstcRules.load(options.config)
    paths = collect_textures(rules)
    os.makedirs(rules.output, exist_ok=True)
    signature = f"{VERSION}:{options.target_psnr}:{options.min_gain}:{options.min_block}:{options.small_texture}"
    signature_path = os.path.join(rules.output, SIGNATURE_NAME)
    reuse = False
    if os.path.exists(signature_path):
        with open(signature_path, "r", encoding="utf-8") as handle:
            reuse = handle.read() == signature
    if not reuse:
        prune_output(rules, [])
        with open(signature_path, "w", encoding="utf-8") as handle:
            handle.write(signature)
    removed = prune_output(rules, paths)

    results = []
    failed = 0
    with ProcessPoolExecutor(max_workers=max(1, options.jobs)) as pool:
        jobs = {pool.submit(process, path, rules, options): path for path in paths}
        for index, job in enumerate(as_completed(jobs), 1):
            path = jobs[job]
            try:
                result = job.result()
            except Exception as error:
                failed += 1
                detail = getattr(error, "stderr", None)
                print(f"[{index}/{len(paths)}] failed {path}: {error} {detail.decode(errors='ignore').strip() if detail else ''}")
                continue
            results.append(result)
            if result["block"] != result["base"]:
                print(f"[{index}/{len(paths)}] {path} {result['base']} -> {result['block']}")

    save_config(options.config, rules, results)

    raw = sum(item["raw"] for item in results)
    base = sum(item["base_bytes"] for item in results)
    final = sum(item["bytes"] for item in results)
    reused = sum(1 for item in results if item["reused"])
    refined = sum(1 for item in results if item["block"] != item["base"])
    seconds = round(time.time() - started, 1)
    if options.report:
        with open(options.report, "w", encoding="utf-8") as handle:
            json.dump({"textures": len(results), "reused": reused, "refined": refined, "failed": failed, "removed": removed, "raw": raw, "base": base, "final": final, "seconds": seconds}, handle, indent=1)
    print(f"Done in {seconds:.0f}s: {len(results)} textures, {reused} reused, {refined} refined, {failed} failed, {raw / 1048576:.0f} MB of raw pixels -> {final / 1048576:.0f} MB of ASTC")


if __name__ == "__main__":
    main()
