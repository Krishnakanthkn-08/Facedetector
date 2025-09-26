# Face Tracker & Visitor Recognition

This project detects and tracks faces in real-time using **MediaPipe** and **Face Recognition**. Known visitors are labeled, and unknown visitors are saved for review automatically.

## Setup Instructions

1. Clone the repo:
bash
git clone https://github.com/<your-username>/<your-repo>.git
cd face_tracker
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
python program.py

---

### **3️⃣ Assumptions Made**
markdown
## Assumptions Made
- Each known person has only one image in `known_faces/`
- Unknown visitors saved only once per session
- Frontal camera feed required
- Good lighting recommended
## Sample config.json
json
{
    "camera_index": 0,
    "min_detection_confidence": 0.3,
    "min_tracking_confidence": 0.3,
    "threshold_face_match": 0.6,
    "max_faces": 10,
    "folders": {
        "known_faces": "known_faces",
        "unknown_faces": "captured_visitors"
    }
}
               +----------------------+
               |     Webcam Input     |
               +----------+-----------+
                          |
                          v
               +----------------------+
               | MediaPipe FaceDetection |
               +----------+-----------+
                          |
                          v
               +----------------------+
               | Face Encodings (Face |
               | Recognition Library)|
               +----------+-----------+
             +------------+------------+
             |                         |
     +-------v-------+         +-------v-------+
     | Known Faces   |         | Unknown Faces |
     +---------------+         +---------------+
                          |
                          v
               +----------------------+
               |    Display & Save    |
               +----------------------+





Video description ##
https://drive.google.com/file/d/1v7vZswD1a7KsBSUxk_8uwg3WWNfq6WqX/view?usp=sharing
              
This project is a part of a hackathon run by https://katomaran.com
