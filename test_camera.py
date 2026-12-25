"""Quick webcam check. Press Q to close the window."""
import sys
import cv2

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    sys.exit("Camera not found")

width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera is working! Resolution: {width}x{height}")
print("Press Q to close the camera window.")

while True:
    success, frame = camera.read()
    if not success:
        print("Failed to capture frame")
        break
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
