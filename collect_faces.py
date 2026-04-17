import cv2
import os
import time

# -------- Camera setup (Windows fix) --------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not opening")
    exit()

# -------- Haar Cascade for face detection --------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------- Input name --------
name = input("Enter student name: ").strip()

# -------- Create dataset folder --------
dataset_dir = "dataset"
person_dir = os.path.join(dataset_dir, name)
os.makedirs(person_dir, exist_ok=True)

count = 0
MAX_IMAGES = 30
FRAME_GAP = 0.2   # seconds between captures
last_saved = time.time()

print("📸 Look at the camera. Press Q to stop.")

# -------- Capture loop --------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame not captured")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    # Capture ONLY if exactly one face is detected
    if len(faces) == 1 and count < MAX_IMAGES:
        (x, y, w, h) = faces[0]

        # Save COLOR face (better for ML)
        face_img = frame[y:y+h, x:x+w]

        if time.time() - last_saved > FRAME_GAP:
            count += 1
            img_path = os.path.join(person_dir, f"{count}.jpg")
            cv2.imwrite(img_path, face_img)
            last_saved = time.time()
            print(f"Saved image {count}")

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # -------- Display count --------
    cv2.putText(
        frame,
        f"Images captured: {count}/{MAX_IMAGES}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.imshow("Collecting Faces", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or count >= MAX_IMAGES:
        break

cap.release()
cv2.destroyAllWindows()

print("✅ Dataset collection completed")

