from flask import Flask, render_template, Response, request, redirect, session, jsonify, send_from_directory
import cv2
from deepface import DeepFace
import numpy as np
import time
import uuid
import os
from datetime import datetime
import sqlite3


app = Flask(__name__)
app.secret_key = "emotionproject"

# ---------- DB INIT ----------
def init_db():
    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        message TEXT,
        room TEXT
    )
    """)

    c.execute("""
CREATE TABLE IF NOT EXISTS test_control (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT
)
""")

    c.execute("""
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT,
    optionA TEXT,
    optionB TEXT,
    optionC TEXT,
    optionD TEXT,
    answer TEXT
)
""")
    
    c.execute("""
CREATE TABLE IF NOT EXISTS test_submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    room TEXT,
    submitted INTEGER
)
""")

    conn.commit()
    conn.close()

init_db()

# ---------- CAMERA ----------
camera = cv2.VideoCapture(0)
camera_active = False
recording = False
video_writer = None

video_folder = "static/videos"
os.makedirs(video_folder, exist_ok=True)

# ---------- EMOTION ----------
emotion_stats = {
    "happy":0,"sad":0,"angry":0,
    "surprise":0,"fear":0,"neutral":0
}

last_time = 0
current_emotion = "neutral"

print("Loading Model...")
dummy = 255*np.ones((224,224,3), dtype=np.uint8)
DeepFace.analyze(dummy, actions=['emotion'], enforce_detection=False)
print("Model Ready")

# ---------- VIDEO STREAM ----------
def generate_frames():
    global last_time, current_emotion, recording, video_writer, camera_active

    while True:
        success, frame = camera.read()
        if not success:
            continue

        # Meeting stopped
        if not camera_active:
            frame = np.zeros((480,640,3), dtype=np.uint8)
            cv2.putText(frame, "MEETING ENDED", (150,240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(1)
            continue

        # Emotion detect
        now = time.time()
        if now - last_time > 1:
            try:
                result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                current_emotion = result[0]['dominant_emotion']
                emotion_stats[current_emotion] += 1
                last_time = now
            except:
                pass

        cv2.putText(frame, current_emotion.upper(), (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        if recording and video_writer:
            video_writer.write(frame)

        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# ---------- ROUTES ----------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == "admin" and password == "admin123":
            session["admin"] = True
            session["username"] = "Admin"
            return redirect("/dashboard")

        return render_template("login.html", error="Invalid Login")

    return render_template("login.html")


@app.route("/dashboard")
def dashboard():
    if "admin" not in session:
        return redirect("/login")

    room = session.get("room", "")

    return render_template("dashboard.html",
                           room=room,
                           username=session.get("username", "Admin"))  # ✅ FIX

@app.route("/create_meeting")
def create_meeting():
    meeting_id = str(uuid.uuid4())[:8]

    session["room"] = meeting_id   # ✅ ADD THIS

    return jsonify({"id": meeting_id})

@app.route("/meeting/<id>")
def meeting(id):
    global camera_active
    camera_active = True

    session["room"] = id

    if "admin" in session:
        session["username"] = "Admin"
    else:
        session["username"] = "Student"

    return render_template("meeting.html",
                           meeting_id=id,
                           username=session.get("username", "Student"))  # ✅ FIX

@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/stats")
def stats():
    return jsonify(emotion_stats)


# ---------- RECORD ----------
@app.route("/start_record")
def start_record():
    global recording, video_writer

    filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".mp4"
    filepath = os.path.join(video_folder, filename)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(filepath, fourcc, 20, (640,480))

    recording = True
    return jsonify({"status":"recording"})


@app.route("/stop_record")
def stop_record():
    global recording, video_writer

    recording = False
    if video_writer:
        video_writer.release()
        video_writer = None

    return jsonify({"status":"stopped"})


@app.route("/record_status")
def record_status():
    print("RECORD STATUS:", recording)   # 🔥 DEBUG
    return jsonify({"recording": recording})


# ---------- RECORDINGS ----------
@app.route("/recordings")
def recordings():
    if "admin" not in session:
        return redirect("/login")

    videos = os.listdir(video_folder)
    return render_template("recordings.html", videos=videos)


@app.route("/delete/<name>")
def delete(name):
    path = os.path.join(video_folder, name)
    if os.path.exists(path):
        os.remove(path)
    return redirect("/recordings")


@app.route("/download/<name>")
def download(name):
    return send_from_directory(video_folder, name, as_attachment=True)


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


# ---------- STOP MEETING ----------
@app.route("/stop_meeting")
def stop_meeting():
    global camera_active, recording, video_writer, emotion_stats

    if "admin" not in session:
        return jsonify({"error":"unauthorized"}), 403

    camera_active = False

    if recording and video_writer:
        recording = False
        video_writer.release()
        video_writer = None

    emotion_stats = {
        "happy":0,"sad":0,"angry":0,
        "surprise":0,"fear":0,"neutral":0
    }

    return jsonify({"message":"meeting stopped"})


# ---------- CHAT ----------
@app.route("/send_message", methods=["POST"])
def send_message():
    data = request.get_json()

    username = session.get("username","Unknown")
    message = data.get("message")
    room = data.get("room") or session.get("room")   # ✅ FIX

    print("SEND:", username, message, room)

    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    c.execute("INSERT INTO messages (username,message,room) VALUES (?,?,?)",
              (username,message,room))

    conn.commit()
    conn.close()

    return jsonify({"status":"ok"})


@app.route("/get_messages")
def get_messages():
    room = request.args.get("room")

    print("FETCH ROOM:", room)  # 🔥 DEBUG

    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    c.execute("SELECT username, message FROM messages WHERE room=? ORDER BY id ASC", (room,))
    rows = c.fetchall()

    conn.close()

    messages = [{"username":r[0], "message":r[1]} for r in rows]

    print("MESSAGES:", messages)  # 🔥 DEBUG

    return jsonify(messages)


# ---------- ADD QUESTION ----------
@app.route("/add_question", methods=["POST"])
def add_question():
    data = request.get_json()

    print("RECEIVED:", data)

     # ✅ CLEAN INPUT (ADD HERE)
    question = data.get("question", "").strip()
    A = data.get("A", "").strip()
    B = data.get("B", "").strip()
    C = data.get("C", "").strip()
    D = data.get("D", "").strip()
    answer = data.get("answer", "").strip()

    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    c.execute("""
    INSERT INTO questions (question, optionA, optionB, optionC, optionD, answer)
    VALUES (?, ?, ?, ?, ?, ?)
""", (
    question,   # ✅ cleaned value
    A,
    B,
    C,
    D,
    answer
))

    conn.commit()
    conn.close()

    print("QUESTION ADDED ✅")
    print("DATA:", data)
    print("INSERTING:", question, A, B, C, D, answer) 

    return jsonify({"status": "success"})


@app.route("/get_questions")
def get_questions():
    room = request.args.get("room")

    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    # ✅ check already submitted
    c.execute("SELECT * FROM test_submissions WHERE room=?", (room,))
    already = c.fetchone()

    if already and session.get("username") != "Admin":
     return jsonify([])

    c.execute("SELECT * FROM questions")
    data = c.fetchall()

    conn.close()

    return jsonify([
        {
            "id": row[0],
            "question": row[1],
            "A": row[2],
            "B": row[3],
            "C": row[4],
            "D": row[5]
        } for row in data
    ])


@app.route("/submit_test", methods=["POST"])
def submit_test():
    data = request.get_json()
    room = data.get("room")
    username = data.get("username")
    answers = data.get("answers")   # {question_id: selected_option}

    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    # ✅ Calculate Score
    score = 0
    for qid, ans in answers.items():
        c.execute("SELECT answer FROM questions WHERE id=?", (qid,))
        correct = c.fetchone()
        if correct and correct[0] == ans:
            score += 1

    # ✅ Mark submission
    c.execute("INSERT INTO test_submissions (room, submitted) VALUES (?, ?)", (room, 1))

    # ✅ Store result
    c.execute("""
        INSERT INTO results (username, room, score)
        VALUES (?, ?, ?)
    """, (username, room, score))

    conn.commit()
    conn.close()

    # ✅ Return real score
    return jsonify({"score": score})



# ---------- TEST PAGE ----------
@app.route("/test")
def test():
    room = request.args.get("room")
    return render_template("test.html", room=room)



@app.route("/start_test", methods=["POST"])
def start_test():
    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    conn.commit()
    conn.close()

    return "started"
@app.route("/stop_test", methods=["POST"])
def stop_test():
    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    c.execute("DELETE FROM test_control")
    c.execute("INSERT INTO test_control (status) VALUES ('stop')")

    conn.commit()
    conn.close()

    return "stopped"

@app.route("/delete_questions", methods=["POST"])
def delete_questions():
    conn = sqlite3.connect("chat.db")
    c = conn.cursor()

    c.execute("DELETE FROM questions")   # 🔥 ALL DELETE

    conn.commit()
    conn.close()

    return "deleted"

# 🔥 LAST LINE ONLY
if __name__ == "__main__":
    app.run(debug=True)
