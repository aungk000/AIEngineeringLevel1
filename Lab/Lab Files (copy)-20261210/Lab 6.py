import cv2

# face_cascade = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# )
# smile_cascade = cv2.CascadeClassifier(
#     cv2.data.haarcascades + "haarcascade_smile.xml"
# )

# Load the cascade files locally from your project directory
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
smile_cascade = cv2.CascadeClassifier("haarcascade_smile.xml")

if face_cascade.empty() or smile_cascade.empty():
    raise RuntimeError("Could not load required cascade files.")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot access webcam.")

try:
    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(70, 70))

        for (x, y, w, h) in faces:
            face_gray = gray[y:y+h, x:x+w]
            smiles = smile_cascade.detectMultiScale(
                face_gray, scaleFactor=1.7, minNeighbors=20,
                minSize=(25, 15)
            )

            label = "Smile pattern detected" if len(smiles) > 0 else "No smile pattern"
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, max(25, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        cv2.imshow("Lab 6 - Smile Pattern Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()