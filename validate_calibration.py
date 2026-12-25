import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
IMAGE_DIR = BASE / "images"
RESULTS_DIR = BASE / "results_final"

data = np.load(RESULTS_DIR / "calibration.npz")
K = data["camera_matrix"]
dist = data["distortion_coefficients"]
rvecs = data["rvecs"]
tvecs = data["tvecs"]
board_size = tuple(data["board_size"].astype(int))
square_size = float(data["square_size_mm"])

# FIX: match each image to its saved pose by NAME, not by position in the
# loop. The old code used index = len(errors), which goes out of sync as soon
# as one image is detected here but was skipped during calibration (or vice
# versa), and then every later image is compared to the wrong pose.
image_names = [str(n) for n in data["image_names"]]
pose_by_name = {n: i for i, n in enumerate(image_names)}

objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
objp *= square_size

paths = sorted(IMAGE_DIR.glob("calib_*.jpg"))
errors = []
evaluated = []
coverage = []

print(f"Images found: {len(paths)}")
print("Checking reprojection error for each image...\n")

for path in paths:
    if path.name not in pose_by_name:
        print(f"{path.name}: was not used in calibration, skipped")
        continue

    image = cv2.imread(str(path))
    if image is None:
        print(f"{path.name}: could not read")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, board_size,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, board_size)
    if not found:
        print(f"{path.name}: corners not detected")
        continue

    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    corners = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    )

    index = pose_by_name[path.name]
    projected, _ = cv2.projectPoints(objp, rvecs[index], tvecs[index], K, dist)

    observed = corners.reshape(-1, 2)
    predicted = projected.reshape(-1, 2)
    distances = np.linalg.norm(observed - predicted, axis=1)

    rmse = float(np.sqrt(np.mean(distances ** 2)))
    errors.append(rmse)
    evaluated.append(path)

    h, w = gray.shape
    coverage.append((
        observed[:, 0].min() / w, observed[:, 0].max() / w,
        observed[:, 1].min() / h, observed[:, 1].max() / h,
    ))
    print(f"{path.name}: RMSE={rmse:.3f} px, mean distance={distances.mean():.3f} px")

if errors:
    values = np.array(errors)
    print("\n--- Validation summary ---")
    print(f"Images evaluated: {len(errors)}")
    print(f"Mean per-image RMSE: {values.mean():.3f} px")
    print(f"Median per-image RMSE: {np.median(values):.3f} px")
    print(f"Best image RMSE: {values.min():.3f} px")
    print(f"Worst image RMSE: {values.max():.3f} px")
    print(f"Worst image: {evaluated[int(np.argmax(values))].name}")

    cov = np.array(coverage)
    print("\nCorner coverage (fraction of image):")
    print(f"Horizontal range: {cov[:, 0].min():.2f} to {cov[:, 1].max():.2f}")
    print(f"Vertical range: {cov[:, 2].min():.2f} to {cov[:, 3].max():.2f}")
else:
    print("No images could be evaluated.")
