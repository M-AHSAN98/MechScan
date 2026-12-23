"""
MechScan - Automated Mechanical Part Inspector

Phase 1: find the part (dark object on a plain white background).
Phase 2: check it for surface rust and shape defects.
Phase 3: draw a green PASS or red DEFECT result and save it to results/.
"""

from pathlib import Path

import cv2
import numpy as np

# ===========================================================================
# CALIBRATION CONSTANTS
# ===========================================================================
MIN_AREA = 500                # Smaller contours (pixels) are treated as noise
BLUR_KERNEL = (5, 5)          # Odd numbers only; bigger = smoother

# OpenCV HSV ranges: Hue 0-179, Saturation 0-255, Value 0-255.
# Red sits at BOTH ends of the hue circle, so we need two ranges.
RUST_LOWER_1 = (0, 70, 30)    # reddish-brown to orange
RUST_UPPER_1 = (22, 255, 230)
RUST_LOWER_2 = (170, 70, 30)  # deep red (wrap-around)
RUST_UPPER_2 = (179, 255, 230)
MIN_SPOT_AREA = 20            # Don't outline rust specks smaller than this

MAX_RUST_PERCENT = 5.0        # More rust than this is a defect
MIN_CIRCULARITY = 0.70        # Suits round parts; long bolts score much lower

# ===========================================================================
# PATHS AND COLOURS
# ===========================================================================
BASE_DIR = Path(__file__).resolve().parent  # Works from any terminal folder
INPUT_DIR = BASE_DIR / "images"
OUTPUT_DIR = BASE_DIR / "results"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# OpenCV uses BGR order, not RGB
GREEN = (0, 170, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ===========================================================================
# PHASE 1: PART DETECTION
# ===========================================================================
def detect_part(image):
    """Return the largest contour with area >= MIN_AREA, or None."""
    # Grayscale: the part is separated by brightness, so colour isn't needed
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Blur: removes camera noise and paper texture that would create false blobs
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

    # Otsu picks the threshold automatically. INV makes the dark part white,
    # because findContours looks for white objects on a black background.
    _, binary = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # EXTERNAL keeps outer outlines only; SIMPLE stores fewer points
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    candidates = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
    # We assume one part per photo, so the largest object is the part
    return max(candidates, key=cv2.contourArea) if candidates else None


# ===========================================================================
# PHASE 2: DEFECT INSPECTION
# ===========================================================================
def inspect_part(image, contour):
    """Return (defects, rust_percent, circularity, rust_mask)."""
    defects = []

    # --- Rust check ---------------------------------------------------------
    # Part mask: white inside the outline, so the background is never counted.
    # Note that FILLED also includes holes, such as the centre of a washer.
    part_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(part_mask, [contour], -1, 255, cv2.FILLED)

    # HSV separates colour (Hue) from strength (Saturation) and brightness
    # (Value), which makes colour selection easier than in BGR
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    rust_mask = cv2.bitwise_or(
        cv2.inRange(hsv, RUST_LOWER_1, RUST_UPPER_1),
        cv2.inRange(hsv, RUST_LOWER_2, RUST_UPPER_2),
    )
    # Keep pixels that are rust-coloured AND inside the part
    rust_mask = cv2.bitwise_and(rust_mask, part_mask)

    # A percentage does not depend on part size or camera resolution
    total_pixels = cv2.countNonZero(part_mask)
    rust_pixels = cv2.countNonZero(rust_mask)
    rust_percent = 100.0 * rust_pixels / total_pixels if total_pixels else 0.0
    if rust_percent > MAX_RUST_PERCENT:
        defects.append("Rusty Object Found")

    # --- Shape check --------------------------------------------------------
    # A perfect circle scores 1.0. Extra perimeter (ragged or long, thin
    # outlines) compared with the area lowers the score.
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)  # True = closed outline
    circularity = (4 * np.pi * area) / perimeter ** 2 if perimeter > 0 else 0.0
    if circularity < MIN_CIRCULARITY:
        defects.append("Broken / Deformed Part")

    return defects, float(rust_percent), float(circularity), rust_mask


# ===========================================================================
# PHASE 3: ANNOTATION AND SAVING
# ===========================================================================
def draw_label(image, lines, x, y, scale, background, alpha=1.0):
    """Draw text lines on a box whose top-left corner is near (x, y)."""
    img_h, img_w = image.shape[:2]
    thickness = max(1, round(scale * 2))
    pad = max(4, round(scale * 10))

    # Shrink the text if it would be wider than the image
    widest = max(cv2.getTextSize(t, FONT, scale, thickness)[0][0] for t in lines)
    if widest + 2 * pad > img_w:
        scale *= max(img_w - 2 * pad, 1) / widest

    sizes = [cv2.getTextSize(t, FONT, scale, thickness)[0] for t in lines]
    line_h = max(s[1] for s in sizes) + 2 * pad
    box_w = max(s[0] for s in sizes) + 2 * pad
    box_h = line_h * len(lines)

    # Keep the whole box inside the picture
    x = max(0, min(x, img_w - box_w))
    y = max(0, min(y, img_h - box_h))

    # Semi-transparency: blend a filled copy with the original
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), background, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, dst=image)

    for i, text in enumerate(lines):
        baseline = y + i * line_h + pad + sizes[i][1]
        cv2.putText(image, text, (x + pad, baseline), FONT, scale,
                    WHITE, thickness, cv2.LINE_AA)
    return box_h


def annotate_and_save(image, contour, defects, rust_percent, circularity,
                      rust_mask, output_path):
    """Draw the verdict on a copy of the image and save it. True on success."""
    output = image.copy()
    x, y, w, h = cv2.boundingRect(contour)

    # Scale drawing sizes so small and large photos both look readable
    size = max(image.shape[:2]) / 1000
    thickness = max(2, round(3 * size))
    font_scale = max(0.5, 0.7 * size)

    colour = RED if defects else GREEN
    messages = [f"DEFECT: {d}" for d in defects] or ["PASS"]

    # Outline the exact rusty patches
    if defects:
        spots, _ = cv2.findContours(rust_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        spots = [s for s in spots if cv2.contourArea(s) >= MIN_SPOT_AREA]
        cv2.drawContours(output, spots, -1, RED, max(1, thickness // 2))

    cv2.rectangle(output, (x, y), (x + w - 1, y + h - 1), colour, thickness)

    # Measurements: top-left, semi-transparent
    stats = f"Rust: {rust_percent:.1f}% | Circularity: {circularity:.2f}"
    panel_h = draw_label(output, [stats], 0, 0, font_scale, BLACK, alpha=0.6)

    # Verdict: above the part if there is room, otherwise below it
    label_h = len(messages) * round(45 * max(size, 0.7))
    label_y = y - label_h if y - label_h > panel_h else y + h + thickness
    draw_label(output, messages, x, max(label_y, panel_h), font_scale, colour)

    # imwrite can fail silently, so check what it returns
    return cv2.imwrite(str(output_path), output)


# ===========================================================================
# MAIN WORKFLOW
# ===========================================================================
def process_image(path):
    """Run all three phases on one image. Returns 'PASS', 'DEFECT' or 'ERROR'."""
    # imread returns None (no exception) for a corrupt or unreadable file
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"{path.name} | ERROR | Message: Could not read image")
        return "ERROR"

    contour = detect_part(image)
    if contour is None:
        print(f"{path.name} | ERROR | Message: No part found")
        return "ERROR"

    defects, rust_percent, circularity, rust_mask = inspect_part(image, contour)

    # The extension stays in the name so bolt.jpg and bolt.png don't collide
    output_path = OUTPUT_DIR / f"{path.stem}_{path.suffix[1:].lower()}_result.png"
    if not annotate_and_save(image, contour, defects, rust_percent,
                             circularity, rust_mask, output_path):
        print(f"{path.name} | ERROR | Message: Could not save result")
        return "ERROR"

    status = "DEFECT" if defects else "PASS"
    message = ", ".join(defects) if defects else "Part is OK"
    print(f"{path.name} | {status} | Rust: {rust_percent:.1f}% | "
          f"Circularity: {circularity:.2f} | Message: {message}")
    return status


def main():
    if not INPUT_DIR.is_dir():
        INPUT_DIR.mkdir(parents=True)
        print(f"Created '{INPUT_DIR}'. Add photos there and run again.")
        return

    paths = sorted(p for p in INPUT_DIR.iterdir()
                   if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
    if not paths:
        print(f"No .jpg, .jpeg or .png images found in '{INPUT_DIR}'.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    totals = {"PASS": 0, "DEFECT": 0, "ERROR": 0}
    for path in paths:
        try:
            totals[process_image(path)] += 1
        except cv2.error as exc:  # One bad image must not stop the batch
            print(f"{path.name} | ERROR | Message: {exc}")
            totals["ERROR"] += 1

    print(f"\nPASS: {totals['PASS']} | DEFECT: {totals['DEFECT']} | "
          f"ERROR: {totals['ERROR']}")


if __name__ == "__main__":
    main()
