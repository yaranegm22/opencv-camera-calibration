"""Live extrinsics demo: estimate the chessboard pose from the webcam with
cv2.solvePnP and draw its 3D axes with cv2.drawFrameAxes.

Keys:
  S = save a screenshot to results_final/live_axes_screenshot.jpg
  U = toggle undistorted view
  Q = quit

The text in the corner shows the extrinsics of the current frame:
distance from the camera to the board origin (|t|, bonus task),
and the board rotation (pitch / yaw / roll) in degrees.
"""
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results_final"

data = np.load(RESULTS_DIR / "calibration.npz")
K = data["camera_matrix"]
dist = data["distortion_coefficients"]
BOARD_SIZE = tuple(data["board_size"].astype(int))
SQUARE_SIZE_MM = float(data["square_size_mm"])
IMAGE_W, IMAGE_H = (int(v) for v in data["image_size"])

objp = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:BOARD_SIZE[0], 0:BOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM

AXIS_LENGTH_MM = 3 * SQUARE_SIZE_MM
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
NEW_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (IMAGE_W, IMAGE_H), 0, (IMAGE_W, IMAGE_H))


def euler_deg(rvec):
    """Rotation vector -> (pitch, yaw, roll) in degrees."""
    R, _ = cv2.Rodrigues(rvec)
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        angles = (np.arctan2(R[2, 1], R[2, 2]), np.arctan2(-R[2, 0], sy), np.arctan2(R[1, 0], R[0, 0]))
    else:
        angles = (np.arctan2(-R[1, 2], R[1, 1]), np.arctan2(-R[2, 0], sy), 0.0)
    return tuple(float(np.degrees(a)) for a in angles)


def label(img, text, y, color=(0, 255, 255)):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)


def annotate(frame):
    """Detect the board, solve its pose and draw axes + extrinsics.

    Returns (annotated frame, pose dict or None)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, BOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK,
    )
    out = frame.copy()
    if not found:
        label(out, "board not found", 35, (0, 0, 255))
        return out, None

    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX)
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
    if not ok:
        label(out, "pose failed", 35, (0, 0, 255))
        return out, None

    cv2.drawChessboardCorners(out, BOARD_SIZE, corners, True)
    cv2.drawFrameAxes(out, K, dist, rvec, tvec, AXIS_LENGTH_MM, 4)

    pitch, yaw, roll = euler_deg(rvec)
    distance_cm = float(np.linalg.norm(tvec)) / 10.0
    tx, ty, tz = (float(v) / 10.0 for v in tvec.ravel())

    label(out, f"distance |t| = {distance_cm:5.1f} cm   (tz = {tz:5.1f} cm)", 35)
    label(out, f"t = [{tx:+6.1f}, {ty:+6.1f}, {tz:+6.1f}] cm", 65)
    label(out, f"pitch {pitch:+6.1f}  yaw {yaw:+6.1f}  roll {roll:+6.1f} deg", 95)
    pose = dict(rvec=rvec, tvec=tvec, distance_cm=distance_cm,
                pitch=pitch, yaw=yaw, roll=roll)
    return out, pose


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMAGE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMAGE_H)

    undistort_view = False
    print("S = screenshot | U = toggle undistort | Q = quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to capture frame")
            break
        if frame.shape[1] != IMAGE_W or frame.shape[0] != IMAGE_H:
            frame = cv2.resize(frame, (IMAGE_W, IMAGE_H))

        shown, pose = annotate(frame)
        if undistort_view:
            shown = cv2.undistort(shown, K, dist, None, NEW_K)
            label(shown, "UNDISTORTED", IMAGE_H - 20, (255, 255, 0))
        label(shown, "S screenshot | U undistort | Q quit", IMAGE_H - 50, (200, 200, 200))

        cv2.imshow("Live board pose (extrinsics)", shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("u"):
            undistort_view = not undistort_view
        elif key == ord("s"):
            path = RESULTS_DIR / "live_axes_screenshot.jpg"
            cv2.imwrite(str(path), shown)
            print(f"Saved {path}")
            if pose is not None:
                print(f"  distance {pose['distance_cm']:.1f} cm, "
                      f"pitch {pose['pitch']:+.1f} yaw {pose['yaw']:+.1f} roll {pose['roll']:+.1f}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
