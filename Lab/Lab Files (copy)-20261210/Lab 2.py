import cv2
from datetime import datetime

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot access webcam.")

print("Press S to save a photo; press Q to quit.")

try:
    while True:
        success, frame = cap.read()
        if not success:
            print("Frame capture failed.")
            break

        cv2.putText(frame, "S: Save photo | Q: Quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        cv2.imshow("Lab 2 - Capture Photo", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            filename = datetime.now().strftime("webcam_%Y%m%d_%H%M%S.jpg")
            saved = cv2.imwrite(filename, frame)
            print("Saved:", filename if saved else "Save failed")
        elif key == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()