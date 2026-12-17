import json
import os
import re
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import astc_textures
import optimize_assets

CONFIG = {
    "input": "./assets",
    "output": "./astc-textures/",
    "quality": "medium",
    "blocksize": "10x10",
    "colorprofile": "cl",
    "custom": [{"asset": "assets/ui/wire.png", "blocksize": "4x4"}],
    "excludes": ["assets/ui/fonts/", "assets/ui/icon.png", "assets/stage/*"],
}


def fill(height, width, seed):
    generator = np.random.default_rng(seed)
    region = generator.integers(1, 255, (height, width, 4), dtype=np.uint8)
    region[:, :, 3] = 255
    return region


def build_atlas():
    pixels = np.zeros((600, 900, 4), dtype=np.uint8)
    tags = []
    expected = {}
    for index in range(12):
        width, height = 30 + index * 5, 70 - index * 3
        x, y = (index % 4) * 220 + 5, (index // 4) * 190 + 7
        region = fill(height, width, index)
        pixels[y:y + height, x:x + width] = region
        name = f"idle{index:04d}"
        tags.append(f'<SubTexture name="{name}" x="{x - 4}" y="{y - 6}" width="{width + 9}" height="{height + 11}"/>')
        frame = np.zeros((height + 11, width + 9, 4), dtype=np.uint8)
        frame[6:6 + height, 4:4 + width] = region
        expected[name] = frame
    return pixels, f'<TextureAtlas imagePath="a.png">{"".join(tags)}</TextureAtlas>', expected


def render(pixels, tag):
    value = lambda name: int(optimize_assets.read_number(tag, name))
    frame = np.zeros((value("frameHeight"), value("frameWidth"), 4), dtype=np.uint8)
    left, top = -value("frameX"), -value("frameY")
    width, height = value("width"), value("height")
    frame[top:top + height, left:left + width] = pixels[value("y"):value("y") + height, value("x"):value("x") + width]
    return frame


class PackingTest(unittest.TestCase):
    def check_repack(self, block):
        pixels, xml, expected = build_atlas()
        frames = optimize_assets.read_frames(xml, pixels.shape[1], pixels.shape[0])
        result = optimize_assets.repack_atlas(pixels, xml, frames, 4096, 0, block)
        self.assertIsNotNone(result)
        atlas, new_xml, scale = result
        self.assertEqual(scale, 1.0)
        self.assertLess(atlas.shape[0] * atlas.shape[1], pixels.shape[0] * pixels.shape[1])
        tags = optimize_assets.SUBTEXTURE.findall(new_xml)
        self.assertEqual(len(tags), len(expected))
        for tag in tags:
            name = re.search(r'\bname="([^"]+)"', tag).group(1)
            self.assertTrue(np.array_equal(render(atlas, tag), expected[name]))
            if block is not None:
                self.assertEqual(optimize_assets.read_number(tag, "x") % block[0], 0)
                self.assertEqual(optimize_assets.read_number(tag, "y") % block[1], 0)

    def test_repack_keeps_every_frame(self):
        self.check_repack(None)

    def test_repack_on_block_borders_keeps_every_frame(self):
        self.check_repack((10, 10))

    def test_spritemap_bins_do_not_overlap(self):
        sizes = [(20 + i * 7 % 60, 15 + i * 11 % 70) for i in range(60)]
        for block in (None, (10, 10)):
            bins = optimize_assets.pack_spritemap_bins(sizes, 256, block)
            self.assertIsNotNone(bins)
            seen = []
            for members, width, height, spots in bins:
                self.assertLessEqual(max(width, height), 256)
                used = np.zeros((height, width), dtype=np.uint8)
                for slot, index in enumerate(members):
                    x, y = spots[slot]
                    used[y:y + sizes[index][1], x:x + sizes[index][0]] += 1
                self.assertEqual(int(used.max()), 1)
                seen += members
            self.assertEqual(sorted(seen), list(range(len(sizes))))


class AudioRuleTest(unittest.TestCase):
    def test_first_matching_rule_wins(self):
        rules = [optimize_assets.parse_audio_rule("*/Voices*=4"), optimize_assets.parse_audio_rule("*/sounds/*=3")]
        options = SimpleNamespace(audio_rules=rules, audio_quality=5)
        self.assertEqual(optimize_assets.audio_quality("assets/songs/bopeebo/Voices-bf.ogg", options), 4)
        self.assertEqual(optimize_assets.audio_quality("assets/ui/sounds/click.ogg", options), 3)
        self.assertEqual(optimize_assets.audio_quality("assets/songs/bopeebo/Inst.ogg", options), 5)


class AstcTest(unittest.TestCase):
    def setUp(self):
        self.previous = os.getcwd()
        self.folder = tempfile.TemporaryDirectory()
        os.chdir(self.folder.name)
        os.makedirs("assets/ui")
        Image.fromarray(fill(64, 64, 1), "RGBA").save("assets/ui/noise.png")
        self.rules = astc_textures.AstcRules(CONFIG)
        self.options = SimpleNamespace(encoder="astcenc", min_block=6, small_texture=1048576, target_psnr=30.0, min_gain=1.0)

    def tearDown(self):
        os.chdir(self.previous)
        self.folder.cleanup()

    def test_rules(self):
        self.assertEqual(self.rules.block_for("assets/ui/noise.png"), (10, 10))
        self.assertEqual(self.rules.block_for("assets/ui/wire.png"), (4, 4))
        self.assertIsNone(self.rules.block_for("assets/ui/fonts/a.png"))
        self.assertIsNone(self.rules.block_for("assets/ui/icon.png"))
        self.assertIsNone(self.rules.block_for("assets/stage/back.png"))
        self.assertEqual(self.rules.block_for("assets/stage/deep/back.png"), (10, 10))

    def test_smaller_block_only_when_needed_and_reused_later(self):
        scores = {"10x10": 25.0, "8x8": 31.0, "6x6": 40.0}

        def compress(encoder, source, output, settings, block):
            with open(output, "w") as handle:
                handle.write(block)

        def measure(encoder, source, texture, settings, folder):
            with open(texture) as handle:
                return scores[handle.read()]

        with mock.patch.object(astc_textures, "compress", compress), mock.patch.object(astc_textures, "measure", measure):
            first = astc_textures.process("assets/ui/noise.png", self.rules, self.options)
        self.assertEqual((first["block"], first["reused"]), ("8x8", False))
        with mock.patch.object(astc_textures, "compress", side_effect=AssertionError):
            second = astc_textures.process("assets/ui/noise.png", self.rules, self.options)
        self.assertEqual((second["block"], second["reused"]), ("8x8", True))
        self.assertEqual(os.listdir("astc-textures/assets/ui").__len__(), 2)

        astc_textures.save_config("config.json", self.rules, [second])
        with open("config.json") as handle:
            saved = json.load(handle)
        self.assertIn({"asset": "assets/ui/noise.png", "blocksize": "8x8"}, saved["custom"])
        self.assertEqual(saved["excludes"], CONFIG["excludes"])

    def test_psnr(self):
        self.assertEqual(astc_textures.visible_psnr("assets/ui/noise.png", "assets/ui/noise.png"), float("inf"))


if __name__ == "__main__":
    unittest.main()
