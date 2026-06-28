from flask import Flask, render_template, Response, jsonify, request
import cv2, numpy as np, os, json, time, threading
from datetime import datetime

app = Flask(__name__)

# ---------------- CONFIG ----------------
KNOWN_FACES_DIR = "known_faces"
UNKNOWN_DIR     = "unknown_faces"
DATABASE_FILE   = "authorized_db.json"
LOG_FILE        = "logs/access_log.txt"
CAMERA_INDEX    = 0

HIGH_CONF = 85
MID_CONF  = 60

# ---------------- GLOBALS ----------------
known_names  = []
recognizer   = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

db_loaded = False
last_seen = {}
COOLDOWN  = 5

latest_result = {
    "status":"SCANNING",
    "name":"",
    "confidence":0,
    "timestamp":"",
    "faces":0,
    "faces_data":[]
}

# ---------------- CAMERA THREAD ----------------
class Camera:
    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,480)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,360)
        self.frame = None
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while True:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def get(self):
        return self.frame

camera = Camera()

# ---------------- DB ----------------
def load_database():
    global known_names, db_loaded
    if os.path.exists(DATABASE_FILE) and os.path.exists("recognizer.yml"):
        with open(DATABASE_FILE) as f:
            known_names[:] = json.load(f)["names"]
        recognizer.read("recognizer.yml")
        db_loaded = True

def save_database():
    with open(DATABASE_FILE,"w") as f:
        json.dump({"names":known_names},f)

# ---------------- LOG ----------------
def log_event(name, status, confidence=None):
    os.makedirs("logs",exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c  = f" | {confidence}%" if confidence else ""
    with open(LOG_FILE,"a") as f:
        f.write(f"[{ts}] {status} | {name}{c}\n")

# ---------------- FACE ----------------
def preprocess(gray,x,y,w,h):
    return cv2.resize(gray[y:y+h,x:x+w],(200,200))

def process_frame(frame):
    global latest_result

    gray  = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.1,5)

    latest_result["faces"] = len(faces)
    faces_info = []

    for (x,y,w,h) in faces:
        name = "Unknown"
        status = "DENIED"
        confidence = 0

        if db_loaded and known_names:
            try:
                lbl, dist = recognizer.predict(preprocess(gray,x,y,w,h))
                confidence = int(max(0, min(100, 100*(1 - dist/100))))

                if confidence >= HIGH_CONF:
                    name = known_names[lbl]
                    status = "GRANTED"
                elif confidence >= MID_CONF:
                    name = known_names[lbl]
                    status = "VERIFY"
                else:
                    status = "DENIED"

                now = time.time()
                key = name if status=="GRANTED" else "unknown"

                if key not in last_seen or now - last_seen[key] > COOLDOWN:
                    if status == "GRANTED":
                        log_event(name,"GATE OPEN",confidence)
                    elif status == "VERIFY":
                        log_event(name,"VERIFY REQUIRED",confidence)
                    else:
                        log_event("Unknown","ACCESS DENIED")

                        os.makedirs(UNKNOWN_DIR,exist_ok=True)
                        cv2.imwrite(f"{UNKNOWN_DIR}/unknown_{int(time.time())}.jpg", frame)

                        print("[ALERT] Unauthorized access detected!")

                    last_seen[key] = now

            except:
                pass

        faces_info.append({
            "name": name,
            "confidence": confidence,
            "status": status,
            "box": [int(x),int(y),int(w),int(h)]
        })

    if faces_info:
        top = faces_info[0]
        latest_result.update({
            "status": top["status"],
            "name": top["name"],
            "confidence": top["confidence"]
        })
    else:
        latest_result["status"] = "SCANNING"

    latest_result["faces_data"] = faces_info
    latest_result["timestamp"]  = datetime.now().strftime("%H:%M:%S")

    return frame

# ---------------- STREAM ----------------
def gen_frames():
    while True:
        frame = camera.get()
        if frame is None: continue

        frame = process_frame(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret: continue

        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+buffer.tobytes()+b'\r\n')

# ---------------- ROUTES ----------------
@app.route('/')
def index(): return render_template('index.html')

@app.route('/scan')
def scan(): return render_template('scan.html')

@app.route('/register')
def register(): return render_template('register.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status(): return jsonify(latest_result)

# ---------------- RUN ----------------
if __name__ == '__main__':
    os.makedirs(KNOWN_FACES_DIR,exist_ok=True)
    os.makedirs(UNKNOWN_DIR,exist_ok=True)
    os.makedirs("logs",exist_ok=True)

    load_database()

    print("Open: http://localhost:5000")

    app.run(debug=False, threaded=True)