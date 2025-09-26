import cv2
import mediapipe as mp
import face_recognition
import numpy as np
import os
from datetime import datetime

# Directory paths for known and unknown visitors
KNOWN_FOLDER = "known_faces"
UNKNOWN_FOLDER = "captured_visitors"
os.makedirs(UNKNOWN_FOLDER, exist_ok=True)

# Load and encode known faces for identification
known_encodings = []
known_names = []

for file in os.listdir(KNOWN_FOLDER):
    if file.lower().endswith(('.jpg', '.png')):
        path = os.path.join(KNOWN_FOLDER, file)
        img = face_recognition.load_image_file(path)
        encs = face_recognition.face_encodings(img)
        if len(encs) > 0:
            known_encodings.append(encs[0])
            known_names.append(os.path.splitext(file)[0])  # use filename as the person's name

# Initialize MediaPipe modules for face detection and landmarks
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
THRESHOLD = 0.6
saved_unknown_encodings = []

# Use MediaPipe for real-time face detection and mesh tracking
with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3) as face_detection, \
     mp_face_mesh.FaceMesh(static_image_mode=False,
                           max_num_faces=10,
                           refine_landmarks=True,
                           min_detection_confidence=0.3,
                           min_tracking_confidence=0.3) as face_mesh:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        ih, iw, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces in the current frame
        results_detection = face_detection.process(frame_rgb)
        results_mesh = face_mesh.process(frame_rgb)

        if results_detection.detections:
            for detection in results_detection.detections:
                bboxC = detection.location_data.relative_bounding_box
                x1 = max(int(bboxC.xmin * iw), 0)
                y1 = max(int(bboxC.ymin * ih), 0)
                w = int(bboxC.width * iw)
                h = int(bboxC.height * ih)
                x2 = min(x1 + w, iw)
                y2 = min(y1 + h, ih)

                if w < 30 or h < 30:
                    continue

                face_img = frame[y1:y2, x1:x2].copy()
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                encs = face_recognition.face_encodings(rgb_face)

                # Compare the detected face with known faces
                if len(encs) > 0:
                    face_enc = encs[0]
                    distances = face_recognition.face_distance(known_encodings, face_enc)
                    if len(distances) > 0 and np.min(distances) < THRESHOLD:
                        idx = np.argmin(distances)
                        name = known_names[idx]  # Assign the actual name
                        color = (0, 255, 0)      # Green for known faces
                    else:
                        name = "Unknown"
                        color = (0, 0, 255)      # Red for unknown faces
                        # Save unknown faces only once
                        if len(saved_unknown_encodings) == 0 or np.min(face_recognition.face_distance(saved_unknown_encodings, face_enc)) > 0.6:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            cv2.imwrite(f"{UNKNOWN_FOLDER}/Unknown_{timestamp}.jpg", face_img)
                            saved_unknown_encodings.append(face_enc)
                else:
                    name = "Unknown"
                    color = (0, 0, 255)
                    if len(saved_unknown_encodings) == 0:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        cv2.imwrite(f"{UNKNOWN_FOLDER}/Unknown_{timestamp}.jpg", face_img)

                # Draw bounding box around detected face
                mp_drawing.draw_detection(frame, detection)

                # Overlay the person's name or "Unknown" above the face
                label_size, _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                label_x = x1
                label_y = max(y1 - 10, label_size[1] + 5)
                cv2.rectangle(frame, (label_x, label_y - label_size[1] - 5),
                              (label_x + label_size[0], label_y + 5), (0,0,0), -1)
                cv2.putText(frame, name, (label_x, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Draw face mesh and eye landmarks for visualization
        if results_mesh.multi_face_landmarks:
            for face_landmarks in results_mesh.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    frame, face_landmarks,
                    mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1)
                )
                left_eye = [33, 133]
                right_eye = [362, 263]
                for idx in left_eye + right_eye:
                    x = int(face_landmarks.landmark[idx].x * iw)
                    y = int(face_landmarks.landmark[idx].y * ih)
                    cv2.circle(frame, (x, y), 2, (0,0,255), -1)

        # Show the processed frame
        cv2.imshow("Visitor Recognition", frame)

        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
