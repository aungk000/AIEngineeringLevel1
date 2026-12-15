import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot access webcam.")

try:
    while True:
        success, frame = cap.read()
        if not success:
            break

        # Convert the BGR webcam frame to grayscale.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Smooth the grayscale image to reduce small noise.
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Detect edges using lower and upper threshold values.
        edges = cv2.Canny(blurred, 60, 150)

        cv2.imshow("Original", frame)
        cv2.imshow("Grayscale", gray)
        cv2.imshow("Blurred", blurred)
        cv2.imshow("Edges", edges)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()