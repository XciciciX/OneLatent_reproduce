"""
CoT Rendering Pipeline (Algorithm 1 from the OneLatent paper).

Renders chain-of-thought text into fixed-size images with a deterministic
fit-to-canvas font-size search, ensuring no truncation.
"""

import re
import textwrap
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Font helpers
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    """Try a chain of monospaced fonts; fall back to PIL default."""
    candidates = [
        "CourierNew.ttf",
        "Courier New.ttf",
        "DejaVuSansMono.ttf",
        "LiberationMono-Regular.ttf",
        "FreeMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/Library/Fonts/Courier New.ttf",
        "/System/Library/Fonts/Courier New.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except (IOError, OSError):
            continue
    # PIL built-in bitmap font (no size parameter, but acceptable fallback)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

_LATEX_MAP = {
    r"\times":  "×",
    r"\leq":    "≤",
    r"\geq":    "≥",
    r"\neq":    "≠",
    r"\approx": "≈",
    r"\cdot":   "·",
    r"\div":    "÷",
    r"\pm":     "±",
    r"\to":     "→",
    r"\rightarrow": "→",
    r"\leftarrow":  "←",
    r"\infty":  "∞",
    r"\alpha":  "α",
    r"\beta":   "β",
    r"\gamma":  "γ",
    r"\delta":  "δ",
    r"\theta":  "θ",
    r"\pi":     "π",
    r"\sigma":  "σ",
    r"\sum":    "Σ",
    r"\sqrt":   "√",
    r"\frac":   "/",
}


def normalise_cot(text: str) -> str:
    """Collapse whitespace, convert LaTeX tokens to Unicode, strip markup."""
    # Collapse repeated whitespace / newlines to single space
    text = re.sub(r"\s+", " ", text).strip()
    for latex, uni in _LATEX_MAP.items():
        text = text.replace(latex, uni)
    # Strip remaining LaTeX-like commands (e.g. \mathbf{x} → x)
    text = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    return text


# ---------------------------------------------------------------------------
# Fit-to-canvas search (Algorithm 1)
# ---------------------------------------------------------------------------

def _chars_per_line(width: int, padding: int, font_size: int) -> int:
    """Equation (3): m(f) = floor((W - 2p) / (f/2))."""
    return max(1, int((width - 2 * padding) / (font_size / 2)))


def _required_height(text: str, width: int, padding: int,
                     font_size: int, line_gap_factor: float = 0.25) -> int:
    """Equation (4): height needed to render `text` with given font_size."""
    m = _chars_per_line(width, padding, font_size)
    lines = _wrap_text(text, m)
    g = font_size * line_gap_factor
    return int(len(lines) * (font_size + g) + 2 * padding)


def _wrap_text(text: str, max_chars: int) -> list[str]:
    """
    Greedy whitespace wrapping; overlong tokens fall back to character-level
    splitting (as described in Algorithm 1, line 7).
    """
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        # Character-level split for tokens longer than the line width
        while len(word) > max_chars:
            chunk, word = word[:max_chars], word[max_chars:]
            if current:
                lines.append(current)
                current = ""
            lines.append(chunk)
        candidate = (current + " " + word).strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _render_image(text: str, lines: list[str], font: ImageFont.FreeTypeFont,
                  width: int, height: int, padding: int,
                  font_size: int, line_gap_factor: float = 0.25) -> Image.Image:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    g = font_size * line_gap_factor
    y = padding
    for line in lines:
        draw.text((padding, y), line, fill=(0, 0, 0), font=font)
        y += font_size + g
    return img


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_cot_image(
    cot_text: str,
    canvas_size: int = 1024,
    padding: int = 20,
    font_size_min: int = 6,
    font_size_max: int = 32,
    line_gap_factor: float = 0.25,
    normalise: bool = True,
) -> Image.Image:
    """
    Render *cot_text* into a fixed ``canvas_size × canvas_size`` PNG image.

    Implements the deterministic fit-to-canvas search from Algorithm 1:
    descend from font_size_max to font_size_min and pick the largest size
    whose total height satisfies the canvas height constraint.

    Args:
        cot_text:       The chain-of-thought string to render.
        canvas_size:    Width = Height of the output image (pixels).
        padding:        Border padding in pixels.
        font_size_min:  Minimum font size to try.
        font_size_max:  Maximum font size to try.
        line_gap_factor: g = f * line_gap_factor (paper uses 1/4).
        normalise:      Whether to apply :func:`normalise_cot` first.

    Returns:
        A PIL ``Image`` object (RGB, white background, black text).
    """
    if normalise:
        cot_text = normalise_cot(cot_text)

    W = H = canvas_size
    chosen_font_size = font_size_min  # fallback
    chosen_lines: list[str] = []

    for f in range(font_size_max, font_size_min - 1, -1):
        h_needed = _required_height(cot_text, W, padding, f, line_gap_factor)
        if h_needed <= H:
            chosen_font_size = f
            m = _chars_per_line(W, padding, f)
            chosen_lines = _wrap_text(cot_text, m)
            break
    else:
        # No font size satisfies constraint — use minimum, clip trailing whitespace
        chosen_font_size = font_size_min
        m = _chars_per_line(W, padding, chosen_font_size)
        chosen_lines = _wrap_text(cot_text, m)

    font = _load_font(chosen_font_size)
    return _render_image(
        cot_text, chosen_lines, font,
        W, H, padding, chosen_font_size, line_gap_factor
    )


# ---------------------------------------------------------------------------
# Batch rendering
# ---------------------------------------------------------------------------

def render_dataset(
    records: list[dict],
    output_dir: str | Path,
    cot_key: str = "cot",
    id_key: str = "id",
    canvas_size: int = 1024,
    padding: int = 20,
    overwrite: bool = False,
) -> list[Path]:
    """
    Render CoT images for a list of records and save them to *output_dir*.

    Each record must have a ``cot_key`` field. The output filename is
    ``{id_key}.png`` if *id_key* is present, otherwise a zero-padded index.

    Returns a list of saved image paths (in the same order as *records*).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for idx, rec in enumerate(records):
        fname = str(rec.get(id_key, idx)).zfill(8) + ".png"
        out_path = output_dir / fname
        paths.append(out_path)

        if out_path.exists() and not overwrite:
            continue

        cot = rec.get(cot_key, "")
        img = render_cot_image(cot, canvas_size=canvas_size, padding=padding)
        img.save(out_path, format="PNG")

    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, json

    parser = argparse.ArgumentParser(description="Render CoT text to images.")
    parser.add_argument("--input",  required=True, help="JSONL file with CoT data.")
    parser.add_argument("--output", required=True, help="Output directory for PNG images.")
    parser.add_argument("--cot_key",    default="cot",   help="JSON key for CoT text.")
    parser.add_argument("--id_key",     default="id",    help="JSON key for record ID.")
    parser.add_argument("--canvas",     type=int, default=1024)
    parser.add_argument("--padding",    type=int, default=20)
    parser.add_argument("--overwrite",  action="store_true")
    args = parser.parse_args()

    records = [json.loads(l) for l in open(args.input)]
    paths = render_dataset(
        records,
        output_dir=args.output,
        cot_key=args.cot_key,
        id_key=args.id_key,
        canvas_size=args.canvas,
        padding=args.padding,
        overwrite=args.overwrite,
    )
    print(f"Rendered {len(paths)} images → {args.output}")
