"""Plate-driven photographic colour correction in display-referred SDR RGB."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def smoothstep(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class Light:
    level: float
    warmth: float
    tint: float


def thumbnail(image):
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    # Bound the analysis cost even on a 4K plate. Discard the floor and the
    # lowest furniture, which tend to describe surface colours more than light.
    w, h = im.size
    im = im.crop((0, 0, w, max(1, round(.84 * h))))
    im.thumbnail((128, 96), Image.Resampling.BOX)
    return np.asarray(im.convert("RGB"), dtype=np.float32)


def measure(pixels):
    rgb = pixels.reshape(-1, 3)
    y = rgb @ LUMA
    mid, bright, glare = np.percentile(y, [48, 78, 96])
    level = float(.72 * mid + .28 * bright)

    # Bright diffuse surfaces are better white-balance evidence than dark
    # furniture, clipped practicals, green screens or LED signs. If the entire
    # plate is saturated, leave the white point close to the camera's.
    bright_weight = (.10 + .90 * smoothstep(mid - 10, bright + 8, y))
    bright_weight *= 1 - .85 * smoothstep(glare, glare + 20, y)
    chroma = (rgb.max(axis=1) - rgb.min(axis=1)) / np.maximum(rgb.max(axis=1), 20)
    confidence = (1 - smoothstep(.22, .78, chroma)) * smoothstep(12, 60, y)
    weights = bright_weight * confidence
    # Normalize by all potentially useful light, not solely the surviving
    # neutrals. A uniformly neon wall supplies almost no colour evidence.
    total = max(float(bright_weight.sum()), 1e-6)
    denom = np.maximum(y, 40)
    warmth = np.clip((rgb[:, 0] - rgb[:, 2]) / denom, -.55, .55)
    tint = np.clip((.5 * (rgb[:, 0] + rgb[:, 2]) - rgb[:, 1]) / denom, -.30, .30)
    return Light(level, float(weights @ warmth / total), float(weights @ tint / total))


def colour_lut(target, source):
    """Small smooth point transform. Never sample an adjacent foreground pixel."""
    # Pillow's cube stores red as the fastest-changing axis.
    codes = np.linspace(0, 255, 33, dtype=np.float32)
    b, g, r = np.meshgrid(codes, codes, codes, indexing="ij")
    y = LUMA[0] * r + LUMA[1] * g + LUMA[2] * b
    warmth = np.clip(target.warmth - source.warmth, -.14, .23)
    tint = np.clip(target.tint - source.tint, -.15, .15)
    stops = np.clip(np.log2((target.level + 15) / (source.level + 15)), -1.6, 1.2)

    # Preserve black, shoulder texture and specular whites. The target is
    # environmental bounce on a separately exposed person, not a grey-world
    # white balance of skin or clothing.
    rolloff = smoothstep(0, 38, y) * (1 - smoothstep(208, 255, y))
    exposure = np.clip(stops * (5 + .065 * y + 13 * smoothstep(85, 203, y)), -22, 16) * rolloff
    light = np.minimum(y + 8, 206) * rolloff
    # A cool plate supplies modest blue bounce. Red/orange skin pigments and
    # burgundy fabric are common even in daylight; keep their photographed
    # hue. Only decontaminate subdued cyan reflections under warmer light.
    bounce = warmth
    if warmth < 0:
        bounce = warmth * (1 - .65 * smoothstep(2, 24, r - g))
    colour_range = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    spill = (min(.62, 3.75 * max(warmth, 0)) * smoothstep(0, 20, b - r)
             * (1 - smoothstep(48, 115, colour_range)))
    # A slight green/magenta bounce is enough for cool scenes. Suppressing the
    # complementary hue as well would mistake magenta fabric for colour spill.
    if warmth > 0:
        opposing_tint = np.minimum(r - g, b - g) if tint < 0 else np.minimum(g - r, g - b)
        spill = np.maximum(spill, min(.14, 1.55 * abs(tint)) * smoothstep(2, 22, opposing_tint))
    rgb = np.stack([
        r + (y - r) * spill + exposure + light * (.24 * bounce + .065 * tint),
        g + (y - g) * spill + exposure - light * .075 * tint,
        b + (y - b) * spill + exposure + light * (-.42 * bounce + .065 * tint),
    ], axis=-1)
    values = np.clip(rgb / 255, 0, 1).astype(np.float32)
    return ImageFilter.Color3DLUT(33, values.reshape(-1, 3))


class StudioMatcher:
    """One immutable pair of light profiles per shot; alpha only steers the broad side light."""

    def __init__(self, plate, camera_reference=None):
        self.size = plate.size
        samples = thumbnail(plate)
        width = samples.shape[1]
        # Overlap at centre to avoid inferring two unrelated white points from
        # opposing walls. Actual corrections crossfade over the frame.
        left = measure(samples[:, :max(1, round(.56 * width))])
        right = measure(samples[:, min(width - 1, round(.44 * width)):])
        source = Light(128, 0, 0)
        if camera_reference is not None:
            camera = measure(thumbnail(camera_reference))
            # A single camera frame may be dominated by a face or by clothing;
            # shrink its estimate towards neutral to protect the photographed hue.
            source = Light(.70 * camera.level + .30 * 128,
                           .65 * camera.warmth, .65 * camera.tint)
        self.left = colour_lut(left, source)
        self.right = None if left == right else colour_lut(right, source)
        w, h = self.size
        scale = min(1, 128 / max(w, h))
        self.field_size = max(1, round(w * scale)), max(1, round(h * scale))
        x = (np.arange(self.field_size[0], dtype=np.float32) + .5) / self.field_size[0]
        self.side = .10 + .80 * smoothstep(.18, .82, x)

    def apply(self, foreground, alpha):
        im = foreground if isinstance(foreground, Image.Image) else Image.fromarray(foreground)
        if im.size != self.size or alpha.shape != (im.height, im.width):
            raise ValueError("studio light matcher requires frame-sized foreground and alpha")
        left = im.filter(self.left)
        if self.right is None:
            return left

        # Moving silhouettes can turn into a light without introducing a hard
        # rim. All feathering happens on a tiny lighting mask, never on skin.
        small = Image.fromarray(np.asarray(alpha, dtype=np.float32)).resize(
            self.field_size, Image.Resampling.BOX)
        coverage = Image.fromarray(np.uint8(np.clip(np.asarray(small), 0, 1) * 255))
        radius = max(.5, .022 * self.field_size[0])
        blurred = np.asarray(coverage.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255
        shift = max(1, round(.046 * self.field_size[0]))
        padded = np.pad(blurred, ((0, 0), (shift, shift)), mode="edge")
        facing = padded[:, :-2 * shift] - padded[:, 2 * shift:]
        mix = np.clip(self.side + .24 * facing, 0, 1)
        mask = Image.fromarray(np.uint8(mix * 255 + .5)).resize(self.size, Image.Resampling.BILINEAR)
        return Image.composite(im.filter(self.right), left, mask)
