"""Thumbnail grid of every photo (EXIF-rotated) to inspect tray borders."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, image_index

idx = image_index()
out = ROOT / "notebooks" / "eda"
for split in ["train", "test"]:
    rows = idx[idx.split == split].reset_index(drop=True)
    px, ncol = 150, 12
    nrow = (len(rows) + ncol - 1) // ncol
    S = Image.new("RGB", (ncol * px, nrow * (px + 12)), "white")
    for i, r in rows.iterrows():
        im = ImageOps.exif_transpose(Image.open(r.path))
        w, h = im.size
        im = im.convert("RGB"); im.thumbnail((px, px))
        x, y = (i % ncol) * px, (i // ncol) * (px + 12)
        S.paste(im, (x, y + 12))
        ImageDraw.Draw(S).text((x + 2, y), f"{r.sample_id[:10]} {w}x{h}", fill="black")
    S.save(out / f"thumbs_{split}.jpg", quality=85)
    print(split, len(rows))
