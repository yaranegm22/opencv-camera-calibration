import cv2
import numpy as np
from pathlib import Path

# Chessboard settings: INNER corners, not squares
BOARD_SIZE = (8, 5)
SQUARE_SIZE_MM = 28.0

# --- FIX 1: restrict the distortion model ---
# With a webcam and a board that is always held nearly parallel to the
# camera, k2 / k3 / p1 / p2 are not constrained by the data. Letting
# calibrateCamera fit them gives huge values (k3 = -1.6) that explode at the
# image borders and produce the "bubble" undistorted image.
# Fit k1 and k2 (plus K). k3 and tangential terms stay at zero.
# If your images have almost no tilt (< 20 deg), add cv2.CALIB_FIX_K2 too.
CALIB_FLAGS = (
    cv2.CALIB_FIX_K3
    + cv2.CALIB_ZERO_TANGENT_DIST
)

# Images whose reprojection RMSE is above this (px) are treated as bad
# (motion blur, wrong detection) and the calibration is re-run without them.
MAX_IMAGE_RMSE_PX = 2.5

# Minimum out-of-plane tilt (deg) we want to see in the dataset.
MIN_TILT_WARNING_DEG = 20.0

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
OUTPUT_DIR = BASE_DIR / "results_final"
CORNERS_DIR = OUTPUT_DIR / "detected_corners"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CORNERS_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(IMAGE_DIR.glob("calib_*.jpg"))
print(f"Found {len(image_paths)} images.")

if len(image_paths) < 10:
    raise RuntimeError(
        f"Only {len(image_paths)} images found. "
        "At least 10 images are recommended."
    )

objp = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:BOARD_SIZE[0], 0:BOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM

SUBPIX_CRITERIA = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001
)

object_points = []
image_points = []
used_names = []
image_size = None
first_valid_image = None

for image_path in image_paths:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read: {image_path.name}")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    current_size = (gray.shape[1], gray.shape[0])

    if image_size is None:
        image_size = current_size
    elif current_size != image_size:
        print(f"Skipping different image size: {image_path.name}")
        continue

    found, corners = cv2.findChessboardCorners(
        gray,
        BOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )

    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, BOARD_SIZE)

    if not found:
        print(f"Chessboard not detected: {image_path.name}")
        continue

    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    if corners.shape[0] != len(objp):
        print(f"Unexpected corner count: {image_path.name}")
        continue

    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)

    object_points.append(objp.copy())
    image_points.append(corners.copy())
    used_names.append(image_path.name)

    if first_valid_image is None:
        first_valid_image = image.copy()

    preview = image.copy()
    cv2.drawChessboardCorners(preview, BOARD_SIZE, corners, True)
    cv2.imwrite(str(CORNERS_DIR / image_path.name), preview)
    print(f"Detected corners: {image_path.name}")

print(f"\nUsable images: {len(object_points)} / {len(image_paths)}")

if len(object_points) < 10:
    raise RuntimeError(
        "Fewer than 10 usable images. Check the board pattern and image quality."
    )

# --- FIX 2: correct per-image error ---
# The old formula  cv2.norm(a, b, NORM_L2) / N  is sqrt(sum)/N, which is not
# an RMS and under-reports the error (0.18 px while OpenCV's RMS was 1.16 px).
def calibrate(obj_list, img_list):
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_list, img_list, image_size, None, None, flags=CALIB_FLAGS
    )
    rmse_list, tilt_list = [], []
    for i, obj_pts in enumerate(obj_list):
        projected, _ = cv2.projectPoints(obj_pts, rvecs[i], tvecs[i], K, dist)
        diff = projected.reshape(-1, 2) - img_list[i].reshape(-1, 2)
        rmse_list.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
        # Angle between the board normal and the camera optical axis.
        R, _ = cv2.Rodrigues(rvecs[i])
        tilt_list.append(float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), -1, 1)))))
    return rms, K, dist, rvecs, tvecs, rmse_list, tilt_list


rms, K, dist, rvecs, tvecs, per_image_rmse, per_image_tilt = calibrate(
    object_points, image_points
)

# Drop blurred / badly detected images and calibrate again.
bad = [n for n, e in zip(used_names, per_image_rmse) if e > MAX_IMAGE_RMSE_PX]
if bad and len(object_points) - len(bad) >= 10:
    print(f"\nExcluding images with RMSE > {MAX_IMAGE_RMSE_PX} px: {bad}")
    keep = [i for i, n in enumerate(used_names) if n not in bad]
    object_points = [object_points[i] for i in keep]
    image_points = [image_points[i] for i in keep]
    used_names = [used_names[i] for i in keep]
    rms, K, dist, rvecs, tvecs, per_image_rmse, per_image_tilt = calibrate(
        object_points, image_points
    )

mean_rmse = float(np.mean(per_image_rmse))

# --- FIX 3: alpha=0 keeps only valid pixels; alpha=1 shows the black border ---
h, w = first_valid_image.shape[:2]
new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0, (w, h))
undistorted = cv2.undistort(first_valid_image, K, dist, None, new_K)

np.savez(
    OUTPUT_DIR / "calibration.npz",
    camera_matrix=K,
    distortion_coefficients=dist,
    rms=rms,
    mean_reprojection_error=mean_rmse,
    per_image_rmse=np.array(per_image_rmse),
    image_names=np.array(used_names),
    image_size=np.array(image_size),
    board_size=np.array(BOARD_SIZE),
    square_size_mm=SQUARE_SIZE_MM,
    rvecs=np.array(rvecs),
    tvecs=np.array(tvecs),
)

cv2.imwrite(str(OUTPUT_DIR / "original.jpg"), first_valid_image)
cv2.imwrite(str(OUTPUT_DIR / "undistorted.jpg"), undistorted)

print("\n" + "=" * 55)
print("CAMERA CALIBRATION RESULTS")
print("=" * 55)
print(f"\nImages used: {len(object_points)} / {len(image_paths)}")
print(f"Image resolution (width, height): {image_size}")
print(f"Chessboard inner corners: {BOARD_SIZE}")
print(f"Square size: {SQUARE_SIZE_MM} mm")
print("\nCamera Matrix K:")
print(K)
print("\nDistortion Coefficients [k1, k2, p1, p2, k3]:")
print(dist.ravel())
print(f"\nRMS Reprojection Error (OpenCV): {rms:.4f} px")
print(f"Mean per-image RMSE: {mean_rmse:.4f} px")
print("\nPer image  RMSE (px)   tilt (deg)")
for name, e, t in zip(used_names, per_image_rmse, per_image_tilt):
    flag = "  <-- high error" if e > 1.5 else ""
    print(f"  {name}  {e:6.3f}  {t:6.1f}{flag}")

max_tilt = max(per_image_tilt)
print(f"\nMax board tilt in dataset: {max_tilt:.1f} deg")
if max_tilt < MIN_TILT_WARNING_DEG:
    print(
        "WARNING: every image shows the board almost parallel to the camera.\n"
        "Focal length and distortion are poorly constrained. Re-capture with\n"
        "the board tilted 30-45 deg left/right/up/down and placed near the\n"
        "image corners and edges."
    )

print(f"\nResults saved in: {OUTPUT_DIR}")
print("Calibration completed.")
