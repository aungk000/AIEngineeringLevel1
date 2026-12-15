import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot access webcam.")

previous_gray = None

try:
    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if previous_gray is None:
            previous_gray = gray
            continue

        # Absolute pixel-wise difference between current and previous frames.
        difference = cv2.absdiff(previous_gray, gray)

        # Convert small intensity changes to black and larger changes to white.
        _, motion_mask = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)
        motion_mask = cv2.dilate(motion_mask, None, iterations=2)

        contours, _ = cv2.findContours(
            motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion_count = 0
        for contour in contours:
            if cv2.contourArea(contour) < 800:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            motion_count += 1

        cv2.putText(frame, f"Moving regions: {motion_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Lab 7 - Motion Detection", frame)
        cv2.imshow("Motion Mask", motion_mask)

        previous_gray = gray

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()