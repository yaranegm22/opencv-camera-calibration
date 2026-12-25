# Camera Calibration with OpenCV

Calibrates a webcam from a printed chessboard, checks the result properly, and shows live board pose (distance, pitch, yaw, roll) with `solvePnP`.

## Results

| Item | Value |
|---|---|
| Images used | 19 of 20 (one dropped for motion blur) |
| Resolution | 1280 x 720 |
| fx, fy | 965.0, 963.7 px |
| cx, cy | 643.1, 359.1 px |
| RMS reprojection error | 0.889 px |
| Distance check | 68 cm from `solvePnP` vs 70 cm by tape |

## What went wrong first, and the fixes

**An over-fitted distortion model.** The first photos were nearly frontal, so they could not constrain the higher-order terms. Fitting all five coefficients gave k3 = -1.6 and a badly warped image. Adding tilted views and fitting only k1 and k2 gave a stable result.

**An error metric that looked too good.** A common formula, `cv2.norm(a, b) / N`, is not an RMS. It reported 0.18 px when the real error was 1.16 px, about 6 times too low. The scripts compute the true RMSE per image.

**Poses matched to the wrong images.** Validation paired images and poses by position, which breaks when an image is skipped. It now matches by file name.

## Run it

You need a chessboard with 8 x 5 inner corners and 28 mm squares, or change the values at the top of `capture.py` and `calibrate.py`.

```bash
pip install -r requirements.txt
python test_camera.py            # check the webcam
python capture.py                # SPACE saves an image when the board is detected
python calibrate.py              # intrinsics and distortion
python validate_calibration.py   # per-image error and coverage
python draw_axes.py              # axes, angles and distance on every image
python live_axes.py              # live pose from the webcam
```

Tips: keep the board flat, tilt it 30-45 degrees in different directions, and cover the image corners as well as the centre.

My calibration photos are not included, so running it will produce values for your own camera.

## Author

Yara Negm, Computer Vision Engineer: [LinkedIn](https://www.linkedin.com/in/yaranegm)
