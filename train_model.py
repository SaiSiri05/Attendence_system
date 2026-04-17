import cv2
import face_recognition
import os
import numpy as np
import pandas as pd
import datetime

# ---------------- DATASET ----------------
dataset_dir = "dataset"

known_encodings = []
known_names = []

print("🔄 Loading dataset...")

for person in os.listdir(dataset_dir):
    person_path = os.path.join(dataset_dir, person)

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        image = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_encodings.append(encodings[0])
            known_names.append(person)

print("✅ Dataset loaded")

# ---------------- ATTENDANCE FILE ----------------
os.makedirs("attendance", exist_ok=True)

today = datetime.date.today()
filename = f"attendance/{today}.csv"

# Load existing data (IMPORTANT FIX)
if os.path.exists(filename):
    df = pd.read_csv(filename)
    marked_people = set(df["Name"].values)
else:
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    marked_people = set()

# 🔥 Stability counter
face_counter = {}

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

print("📸 Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for performance
    small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    current_names = []

    for encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):

        name = "Unknown"

        if len(known_encodings) > 0:
            distances = face_recognition.face_distance(known_encodings, encoding)

            best_index = np.argmin(distances)
            best_distance = distances[best_index]

            # SECOND BEST CHECK
            sorted_distances = np.sort(distances)
            second_best = sorted_distances[1] if len(sorted_distances) > 1 else 1.0

            print("Best:", best_distance, "Second:", second_best)

            # 🔥 STRICT MATCHING
            if best_distance < 0.35 and (second_best - best_distance) > 0.1:
                name = known_names[best_index]

        current_names.append(name)

        # Scale back coordinates
        top *= 2
        right *= 2
        bottom *= 2
        left *= 2

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # ---------------- STABILITY CHECK ----------------
    for name in current_names:

        if name == "Unknown":
            continue

        if name not in face_counter:
            face_counter[name] = 0

        face_counter[name] += 1

        # 🔥 Confirm only after 5 frames
        if face_counter[name] == 5 and name not in marked_people:

            current_time = datetime.datetime.now().strftime("%H:%M:%S")

            new_row = {
                "Name": name,
                "Date": str(today),
                "Time": current_time
            }

            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

            # SAVE WITHOUT DELETING OLD DATA
            df.to_csv(filename, index=False)

            marked_people.add(name)

            print(f"✅ Confirmed & Marked: {name}")

    cv2.imshow("Smart Attendance AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("✅ Done")