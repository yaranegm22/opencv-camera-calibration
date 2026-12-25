"""Capture chessboard images from the webcam for calibration.

SPACE = save frame   Q = quit

FIXES vs the old version:
- Paths are relative to this file, not to the terminal's current folder.
- Only calib_*.jpg files are counted, and the next free index is used, so
  nothing gets overwritten.
- The chessboard is detected live: the border turns green when the board
  is found. Saving is only allowed when the board is detected, which avoids
  blurred or partially visible frames (like the old calib_012).
"""
import cv2
import numpy as np
from pathlib import Path

BOARD_SIZE = (8, 5)          # inner corners, must match calibrate.py
TARGET_IMAGES = 20

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
IMAGE_DIR.mkdir(exist_ok=True)

existing = sorted(IMAGE_DIR.glob("calib_*.jpg"))
count = len(existing)
next_index = max((int(p.stem.split("_")[1]) for p in existing), default=-1) + 1

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

print(f"Existing images: {count}. SPACE = save | Q = quit")
print("Tip: tilt the board 30-45 deg and move it to the image corners.")

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to capture frame")
        break

    # Detect on a half-size grey image so the preview stays smooth.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=0.5, fy=0.5)
    found, corners = cv2.findChessboardCorners(
        small, BOARD_SIZE, cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_ADAPTIVE_THRESH
    )

    preview = frame.copy()
    if found:
        cv2.drawChessboardCorners(preview, BOARD_SIZE, corners * 2, True)
    color = (0, 255, 0) if found else (0, 0, 255)
    cv2.rectangle(preview, (0, 0), (preview.shape[1] - 1, preview.shape[0] - 1), color, 6)
    status = "BOARD FOUND - press SPACE" if found else "board not found"
    cv2.putText(preview, f"Saved: {count}/{TARGET_IMAGES} | {status} | Q = quit",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Chessboard Calibration Capture", preview)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == 32:
        if not found:
            print("Board not detected, frame not saved.")
            continue
        filename = IMAGE_DIR / f"calib_{next_index:03d}.jpg"
        if cv2.imwrite(str(filename), frame):
            count += 1
            next_index += 1
            print(f"Saved {filename.name} ({count} images)")

cap.release()
cv2.destroyAllWindows()
print(f"Total images in {IMAGE_DIR.name}: {count}")
