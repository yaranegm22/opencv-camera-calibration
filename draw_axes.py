"""Draw the detected corners, the board coordinate axes (X red, Y green,
Z blue) and the board pose angles on every calibration image, using the
saved camera matrix and solvePnP.

Angles (degrees) are the rotation of the board relative to the camera:
  pitch = tilt up/down (about the camera X axis)
  yaw   = tilt left/right (about the camera Y axis)
  roll  = in-plane rotation (about the camera Z axis)

Outputs:
  results_final/axes/calib_XXX.jpg     one image per input
  results_final/axes_on_chessboard.jpg first image (for the report)
  results_final/axes_montage.jpg       all images in one grid
  results_final/board_poses.csv        angles and distance per image
"""
import csv
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
RESULTS_DIR = BASE_DIR / "results_final"
AXES_DIR = RESULTS_DIR / "axes"
AXES_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(RESULTS_DIR / "calibration.npz")
K = data["camera_matrix"]
dist = data["distortion_coefficients"]
BOARD_SIZE = tuple(data["board_size"].astype(int))
SQUARE_SIZE_MM = float(data["square_size_mm"])

# Board coordinate system in millimetres, origin at the first inner corner.
# Z is negative so the blue axis points out of the board towards the camera.
axis_length = 3 * SQUARE_SIZE_MM
axis_points = np.array([
    [0.0, 0.0, 0.0],
    [axis_length, 0.0, 0.0],   # X
    [0.0, axis_length, 0.0],   # Y
    [0.0, 0.0, -axis_length],  # Z
], dtype=np.float32)

objp = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:BOARD_SIZE[0], 0:BOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM

SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def rotation_to_euler_deg(rvec):
    """Rotation vector -> (pitch, yaw, roll) in degrees, camera frame."""
    R, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(-R[2, 0], sy)
        roll = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        pitch = np.arctan2(-R[1, 2], R[1, 1])
        yaw = np.arctan2(-R[2, 0], sy)
        roll = 0.0
    return tuple(float(np.degrees(a)) for a in (pitch, yaw, roll))


def put_label(img, text, org, color):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)


def draw_axes(image, corners):
    """Estimate the board pose, draw corners + axes + angles on a copy.

    Returns (annotated image, pose dict) or (None, None) on failure."""
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
    if not ok:
        return None, None
    projected, _ = cv2.projectPoints(axis_points, rvec, tvec, K, dist)
    pts = [tuple(int(v) for v in p) for p in np.round(projected.reshape(-1, 2))]

    out = image.copy()
    # Detected corners (coloured per row, like the old corner previews).
    cv2.drawChessboardCorners(out, BOARD_SIZE, corners.reshape(-1, 1, 2), True)

    for end, color, label in ((pts[1], (0, 0, 255), "X"),
                              (pts[2], (0, 255, 0), "Y"),
                              (pts[3], (255, 0, 0), "Z")):
        cv2.line(out, pts[0], end, color, 5)
        cv2.putText(out, label, end, cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    cv2.circle(out, pts[0], 6, (255, 255, 255), -1)

    pitch, yaw, roll = rotation_to_euler_deg(rvec)
    tx, ty, tz = (float(v) for v in tvec.ravel())
    distance_cm = float(np.linalg.norm(tvec)) / 10.0

    put_label(out, f"pitch {pitch:+6.1f} deg", (15, 35), (0, 255, 255))
    put_label(out, f"yaw   {yaw:+6.1f} deg", (15, 65), (0, 255, 255))
    put_label(out, f"roll  {roll:+6.1f} deg", (15, 95), (0, 255, 255))
    put_label(out, f"distance {distance_cm:5.1f} cm", (15, 125), (0, 255, 255))

    pose = dict(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll,
                tx_mm=tx, ty_mm=ty, tz_mm=tz, distance_cm=distance_cm)
    return out, pose


images = sorted(IMAGE_DIR.glob("calib_*.jpg"))
if not images:
    raise RuntimeError("No calibration images found.")

done = []
poses = []
for path in images:
    image = cv2.imread(str(path))
    if image is None:
        print(f"{path.name}: could not read")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, BOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, BOARD_SIZE)
    if not found:
        print(f"{path.name}: chessboard not detected, skipped")
        continue

    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX)

    result, pose = draw_axes(image, corners.reshape(-1, 2))
    if result is None:
        print(f"{path.name}: pose estimation failed, skipped")
        continue

    cv2.imwrite(str(AXES_DIR / path.name), result)
    done.append(result)
    poses.append(dict(image=path.name, **pose))
    print(f"{path.name}: pitch {pose['pitch_deg']:+6.1f}  yaw {pose['yaw_deg']:+6.1f}  "
          f"roll {pose['roll_deg']:+7.1f}  distance {pose['distance_cm']:5.1f} cm")

if not done:
    raise RuntimeError("Could not draw axes on any image.")

# Single image for the report + a montage of all of them.
cv2.imwrite(str(RESULTS_DIR / "axes_on_chessboard.jpg"), done[0])

thumbs = [cv2.resize(im, (320, 180)) for im in done]
cols = 5
while len(thumbs) % cols:
    thumbs.append(np.zeros_like(thumbs[0]))
rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
cv2.imwrite(str(RESULTS_DIR / "axes_montage.jpg"), np.vstack(rows))

csv_path = RESULTS_DIR / "board_poses.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(poses[0].keys()))
    writer.writeheader()
    writer.writerows(poses)

print(f"\nAxes drawn on {len(done)} / {len(images)} images.")
print(f"Pose table:        {csv_path}")
print(f"Per-image results: {AXES_DIR}")
print(f"Report image:      {RESULTS_DIR / 'axes_on_chessboard.jpg'}")
print(f"Montage:           {RESULTS_DIR / 'axes_montage.jpg'}")
