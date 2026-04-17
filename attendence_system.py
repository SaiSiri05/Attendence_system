import cv2
import os
import numpy as np
import pandas as pd
import datetime

# ---------------- SETTINGS ----------------
TIME_GAP_SECONDS = 10   # change to 20+ for real use

# ---------------- LOAD DATA ----------------
data_path = "dataset"

labels = []
faces = []

label_map = {}
current_id = 0

print("🔄 Loading dataset...")

for person in os.listdir(data_path):
    label_map[current_id] = person
    person_path = os.path.join(data_path, person)

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is not None:
            faces.append(img)
            labels.append(current_id)

    current_id += 1

labels = np.array(labels)

# ---------------- TRAIN MODEL ----------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, labels)

print("✅ Model trained")

# ---------------- ATTENDANCE FILE ----------------
os.makedirs("attendance", exist_ok=True)

today = datetime.date.today()
filename = f"attendance/{today}.xlsx"

if not os.path.exists(filename):
    df = pd.DataFrame(columns=["Name", "Date", "Entry", "Exit"])
    df.to_excel(filename, index=False)

# ---------------- FACE DETECTOR ----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

active_faces = {}
last_seen = {}

print("📸 Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)

    current_time = datetime.datetime.now()
    detected_names = set()

    for (x, y, w, h) in faces_detected:
        face = gray[y:y+h, x:x+w]

        label, confidence = recognizer.predict(face)

        name = "Unknown"

        # 🔥 Confidence check (lower = better match)
        if confidence < 70:
            name = label_map[label]

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if name != "Unknown":
            detected_names.add(name)

            df = pd.read_excel(filename)

            if name not in active_faces:
                # ENTRY
                entry_time = current_time.strftime("%H:%M:%S")

                new_row = {
                    "Name": name,
                    "Date": str(today),
                    "Entry": entry_time,
                    "Exit": ""
                }

                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                df.to_excel(filename, index=False)

                print(f"✅ Entry: {name}")

                active_faces[name] = True
                last_seen[name] = current_time

            else:
                last_seen[name] = current_time

    # ---------------- EXIT ----------------
    for name in list(active_faces.keys()):
        if name not in detected_names:

            if (current_time - last_seen[name]).total_seconds() > TIME_GAP_SECONDS:

                df = pd.read_excel(filename)

                rows = df[df["Name"] == name]

                if not rows.empty:
                    last_idx = rows.index[-1]

                    if pd.isna(df.loc[last_idx, "Exit"]) or df.loc[last_idx, "Exit"] == "":
                        exit_time = current_time.strftime("%H:%M:%S")
                        df.loc[last_idx, "Exit"] = exit_time

                        df.to_excel(filename, index=False)

                        print(f"🚪 Exit: {name}")

                del active_faces[name]

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("✅ Done")