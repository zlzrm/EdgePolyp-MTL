"""Shared RGB interpretation for NeoPolyp-Small auditing and training."""
import numpy as np

RULE = (
    "RGB: dominant channel >=128 and >=32 above both other channels. "
    "Require at least one core pixel per color per image (dominant >160, others <96). "
    "Red = neoplastic, green = non-neoplastic. Foreground = red OR green. "
    "Mixed images are positive for neoplastic_present."
)


def decode_bkai(rgb, *, stats=None):
    # Signed arithmetic avoids uint8 underflow near JPEG boundaries.
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    neo = (red >= 128) & (red - np.maximum(green, blue) >= 32)
    non_neo = (green >= 128) & (green - np.maximum(red, blue) >= 32)
    for candidate, dominant, other in ((neo, red, green), (non_neo, green, red)):
        if candidate.any() and not ((dominant > 160) & (other < 96) & (blue < 96)).any():
            if stats is not None:
                stats["unsupported_color_pixels_removed"] += int(candidate.sum())
                stats["color_candidates_without_core"] += 1
            candidate.fill(False)
    return neo, non_neo
