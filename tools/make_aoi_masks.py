"""
make_aoi_masks.py  -  turn Fresco layer exports into clean AOI masks.

Usage (from Command Prompt / Terminal):
    pip install pillow numpy opencv-python
    python make_aoi_masks.py  aois/  cookie_theft.png

    aois/              folder with one PNG per CIU, named after the CIU (Boy.png, Jar.png, ...)
    cookie_theft.png   the original picture (used to check sizes and draw the preview)

Writes to aois/output/:
    masks/<CIU>.png    clean binary mask per CIU (white = AOI, black = not), same size as the picture
    aois.json          polygon(s) + centroid + area for every CIU, in image pixels
    centroids.csv      one row per CIU: name, x, y   (use as the graph node points)
    preview.png        the picture with all AOI outlines and names drawn on top - check this!

Skips files called all_aois.png / overview.png and anything in output/.
"""
import sys, json, csv
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

SKIP = {"all_aois", "overview", "picture"}


def load_mask(path, size):
    """Painted pixels -> True. Works with transparent or white backgrounds."""
    im = Image.open(path).convert("RGBA")
    if im.size != size:
        raise SystemExit(f"{path.name} is {im.size[0]}x{im.size[1]} but the picture is "
                         f"{size[0]}x{size[1]}. Re-export at full size.")
    a = np.asarray(im).astype(int)
    rgb, alpha = a[..., :3], a[..., 3]
    # 'painted' = visible (alpha) AND not white/near-white background
    not_white = (255 - rgb).max(axis=2) > 40
    mask = (alpha > 40) & not_white
    # tidy soft edges and specks
    mask = mask.astype(np.uint8) * 255
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def main(folder, picture):
    folder, picture = Path(folder), Path(picture)
    pic = Image.open(picture).convert("RGB")
    W, H = pic.size
    out = folder / "output"
    (out / "masks").mkdir(parents=True, exist_ok=True)

    aois, preview = {}, cv2.cvtColor(np.asarray(pic), cv2.COLOR_RGB2BGR)
    files = sorted(p for p in folder.glob("*.png") if p.stem.lower() not in SKIP)
    if not files:
        raise SystemExit(f"No AOI PNGs found in {folder}")

    for i, f in enumerate(files):
        name = f.stem
        mask = load_mask(f, (W, H))
        area = int((mask > 0).sum())
        if area == 0:
            print(f"  ! {name}: nothing painted - skipped")
            continue
        cv2.imwrite(str(out / "masks" / f"{name}.png"), mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            if cv2.contourArea(c) < 20:          # ignore stray specks
                continue
            c = cv2.approxPolyDP(c, 1.5, True)   # keeps straight edges, drops jitter
            polys.append(c.reshape(-1, 2).tolist())

        m = cv2.moments(mask, binaryImage=True)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        aois[name] = {"polygons": polys, "centroid": [round(cx, 1), round(cy, 1)],
                      "area_px": area, "n_parts": len(polys)}

        colour = tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[[int(180 * i / max(len(files), 1)), 255, 220]]]), cv2.COLOR_HSV2BGR)[0, 0])
        for p in polys:
            cv2.polylines(preview, [np.array(p, np.int32)], True, colour, 2)
        cv2.circle(preview, (int(cx), int(cy)), 4, colour, -1)
        cv2.putText(preview, name, (int(cx) + 6, int(cy) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(preview, name, (int(cx) + 6, int(cy) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, colour, 1, cv2.LINE_AA)
        print(f"  {name:<12} area {area:>8} px   parts {len(polys)}   centre ({cx:.0f}, {cy:.0f})")

    meta = {"image": picture.name, "width": W, "height": H, "aois": aois}
    (out / "aois.json").write_text(json.dumps(meta, indent=2))
    with open(out / "centroids.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["ciu", "x", "y"])
        for n, a in aois.items():
            w.writerow([n, *a["centroid"]])
    cv2.imwrite(str(out / "preview.png"), preview)
    print(f"\nSaved {len(aois)} AOIs to {out}. Open preview.png to check them.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(1)
    main(sys.argv[1], sys.argv[2])
