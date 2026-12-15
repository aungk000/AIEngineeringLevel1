import cv2

# 1. Open the default webcam (try 1 if you have multiple cameras).
cap = cv2.VideoCapture(0)

# 2. Check whether the camera opened successfully.
if not cap.isOpened():
    raise RuntimeError("Cannot access webcam. Check permissions or camera index.")

print("Webcam started. Press Q to quit.")

try:
    while True:
        # 3. Read one frame from the webcam.
        success, frame = cap.read()

        # 4. Stop if a frame could not be captured.
        if not success:
            print("Could not read a frame.")
            break

        # 5. Display the live frame in a window.
        cv2.imshow("Lab 1 - Webcam", frame)

        # 6. Wait 1 ms and check whether Q was pressed.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    # 7. Always release camera and close OpenCV windows.
    cap.release()
    cv2.destroyAllWindows()





