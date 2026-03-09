import os
import cv2
import pickle
import threading
import uuid
import sqlite3
import time
import base64
import requests
import numpy as np
from datetime import datetime
from flask import Flask, render_template, Response, request, redirect, url_for, jsonify, session, flash, make_response
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import face_recognition
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
import smtplib
import json

app = Flask(__name__)
app.secret_key = 'women-safety-app-secret-key-2024'

# ----------------------------
# Configuration
# ----------------------------
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USERNAME'] = 'hariviki7895@gmail.com'
app.config['MAIL_PASSWORD'] = 'kmvwrwphnjsfamtu'      # Replace with your app password
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False

# Paths
KNOWN_FACES_DIR = "known_faces"  # Only for known persons
ENCODINGS_FILE = "encodings.pkl"
UPLOADS_DIR = "uploads"
DATABASE_FILE = "users.db"
SCREENSHOTS_DIR = "screenshots"

# Create directories
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# ----------------------------
# Global Variables
# ----------------------------
lock = threading.Lock()
capture_sessions = {}
camera_active = {}
last_unknown_detection = {}
unknown_email_cooldown = 15  # seconds
unknown_confirmation_time = 3  # seconds
current_user_id = None
current_user_email = None
unknown_detection_start = None  # Track when unknown person first detected
email_sent_count = {}  # Track number of emails sent
last_email_time = {}  # Track last email time per user - CHANGED TO DICT

# Emotion detection model
emotion_model = None
face_cascade = None

# ----------------------------
# Database Functions
# ----------------------------
def init_db():
    """Initialize SQLite database"""
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            mobile TEXT NOT NULL,
            guardian_mobile TEXT NOT NULL,
            trusted_email TEXT NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()

def add_user(name, age, mobile, guardian_mobile, trusted_email, password):
    """Add new user to database"""
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    
    hashed_password = generate_password_hash(password)
    
    cursor.execute('''
        INSERT INTO users (name, age, mobile, guardian_mobile, trusted_email, password)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (name, age, mobile, guardian_mobile, trusted_email, hashed_password))
    
    user_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return user_id

def get_user_by_name(name):
    """Get user by name"""
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM users WHERE name = ?', (name,))
    user = cursor.fetchone()
    
    conn.close()
    
    if user:
        return {
            'id': user[0],
            'name': user[1],
            'age': user[2],
            'mobile': user[3],
            'guardian_mobile': user[4],
            'trusted_email': user[5],
            'password': user[6]
        }
    return None

def get_user_by_id(user_id):
    """Get user by ID"""
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))
    user = cursor.fetchone()
    
    conn.close()
    
    if user:
        return {
            'id': user[0],
            'name': user[1],
            'age': user[2],
            'mobile': user[3],
            'guardian_mobile': user[4],
            'trusted_email': user[5],
            'password': user[6]
        }
    return None

# ----------------------------
# Face Recognition Class
# ----------------------------
class FaceRecognizer:
    def __init__(self):
        # Known persons only
        self.known_face_encodings = []
        self.known_face_names = []
        
        # Load known faces
        if os.path.exists(ENCODINGS_FILE) and os.path.getsize(ENCODINGS_FILE) > 0:
            self.load_known_faces()
        else:
            print("No existing encodings file found for known faces.")
    
    def load_known_faces(self):
        """Load known face encodings from pickle file"""
        try:
            with open(ENCODINGS_FILE, "rb") as f:
                data = pickle.load(f)
                self.known_face_encodings = data.get("encodings", [])
                self.known_face_names = data.get("names", [])
            print(f"Loaded {len(self.known_face_names)} known faces from encodings file")
            print(f"Known faces: {self.known_face_names}")
        except Exception as e:
            print(f"Error loading known encodings: {e}")
            self.known_face_encodings = []
            self.known_face_names = []
    
    def save_known_encodings(self):
        """Save known face encodings to pickle file"""
        try:
            with open(ENCODINGS_FILE, "wb") as f:
                pickle.dump({
                    "encodings": self.known_face_encodings,
                    "names": self.known_face_names
                }, f)
            print(f"Saved {len(self.known_face_names)} known faces to encodings file")
        except Exception as e:
            print(f"Error saving known encodings: {e}")
    
    def add_known_face_encoding(self, name, image_path):
        """Add new known face encoding from image"""
        try:
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            
            if not encodings:
                print(f"No face found in {image_path}")
                return False
            
            encoding = encodings[0]
            self.known_face_encodings.append(encoding)
            self.known_face_names.append(name)
            self.save_known_encodings()
            print(f"Added known encoding for {name}")
            return True
        except Exception as e:
            print(f"Error adding known face encoding: {e}")
            return False
    
    def recognize_faces(self, frame):
        """
        Recognize faces in frame
        Returns: (face_locations, face_names, is_known_list)
        - face_locations: list of (top, right, bottom, left)
        - face_names: list of names (or "Unknown" for unknown faces)
        - is_known_list: list of booleans (True for known, False for unknown)
        """
        try:
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Find face locations
            face_locations = face_recognition.face_locations(rgb_small_frame)
            
            if not face_locations:
                return [], [], []
            
            # Get face encodings
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            face_names = []
            is_known_list = []
            
            for face_encoding in face_encodings:
                name = "Unknown"
                is_known = False
                
                # Check against known faces
                if self.known_face_encodings:
                    known_matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
                    if True in known_matches:
                        matched_indices = [i for i, match in enumerate(known_matches) if match]
                        name_counts = {}
                        for idx in matched_indices:
                            known_name = self.known_face_names[idx]
                            name_counts[known_name] = name_counts.get(known_name, 0) + 1
                        name = max(name_counts, key=name_counts.get)
                        is_known = True
                
                face_names.append(name)
                is_known_list.append(is_known)
            
            # Scale back face locations
            face_locations = [(top*2, right*2, bottom*2, left*2) for (top, right, bottom, left) in face_locations]
            
            return face_locations, face_names, is_known_list
        except Exception as e:
            print(f"Error in face recognition: {e}")
            return [], [], []

# Initialize face recognizer
recognizer = FaceRecognizer()

# ----------------------------
# Emotion Detection
# ----------------------------
def load_emotion_model():
    """Load emotion detection model"""
    global emotion_model, face_cascade
    
    try:
        if os.path.exists("model.hdf5"):
            from tensorflow.keras.models import load_model
            emotion_model = load_model("model.hdf5")
            print("Emotion model loaded successfully")
        else:
            print("model.hdf5 not found")
        
        if os.path.exists("haarcascade_frontalface_default.xml"):
            face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
            print("Haar cascade loaded successfully")
        else:
            print("haarcascade_frontalface_default.xml not found")
    except Exception as e:
        print(f"Error loading emotion model: {e}")

def detect_emotion(face_roi):
    """Detect emotion from face ROI"""
    global emotion_model
    
    if emotion_model is None or face_roi.size == 0:
        return "Unknown"
    
    try:
        # Preprocess face for emotion detection
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (48, 48))
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, 48, 48, 1))
        
        # Predict emotion
        predictions = emotion_model.predict(reshaped, verbose=0)
        emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        return emotion_labels[np.argmax(predictions)]
    except Exception as e:
        print(f"Error detecting emotion: {e}")
        return "Unknown"

# ----------------------------
# Email Functions
# ----------------------------
def send_email(recipient, subject, body, image=None):
    """Send email with optional image attachment"""
    try:
        msg = MIMEMultipart()
        msg['From'] = app.config['MAIL_USERNAME']
        msg['To'] = recipient
        msg['Subject'] = subject
        
        msg.attach(MIMEText(body, 'plain'))
        
        if image:
            image_part = MIMEImage(image, name='unknown_person_capture.jpg')
            msg.attach(image_part)
        
        server = smtplib.SMTP(app.config['MAIL_SERVER'], app.config['MAIL_PORT'])
        server.starttls()
        server.login(app.config['MAIL_USERNAME'], app.config['MAIL_PASSWORD'])
        server.send_message(msg)
        server.quit()
        
        print(f"Email sent to {recipient}")
        return True
    except Exception as e:
        print(f"Error sending email: {e}")
        return False

def send_sos_alert(trusted_email):
    """Send SOS alert email"""
    subject = "🚨 EMERGENCY ALERT - Women Safety App"
    body = """
    EMERGENCY ALERT!
    
    The user has triggered the SOS button and may be in danger.
    
    Please contact them immediately or alert authorities.
    
    This is an automated message from Women Safety AI Application.
    """
    
    return send_email(trusted_email, subject, body)

def send_unknown_person_alert(trusted_email, location_info, screenshot_path=None):
    """Send unknown person detection alert"""
    
    subject = f"⚠️ UNKNOWN PERSON DETECTED - Women Safety App"
    
    body = f"""
    ALERT: An unknown person has been detected near the user!
    
    Detection Details:
    ------------------
    Date: {datetime.now().strftime('%Y-%m-%d')}
    Time: {datetime.now().strftime('%H:%M:%S')}
    
    Location Information:
    {location_info}
    
    This person has been detected for more than 3 seconds.
    
    Action Required:
    Please check on the user's safety immediately.
    
    This is an automated message from Women Safety AI Application.
    """
    
    # Read screenshot if available
    image_data = None
    if screenshot_path and os.path.exists(screenshot_path):
        with open(screenshot_path, 'rb') as f:
            image_data = f.read()
    
    return send_email(trusted_email, subject, body, image_data)

def get_location_from_cookies(request):
    """Get location from cookies set by JavaScript"""
    latitude = request.cookies.get('latitude')
    longitude = request.cookies.get('longitude')
    
    if latitude and longitude:
        return f"Latitude: {latitude}\nLongitude: {longitude}\n(Provided by browser GPS)"
    else:
        return "Location information unavailable - Please enable location services"

# ----------------------------
# Video Streaming Generators
# ----------------------------
def generate_capture_frames(session_id, name):
    """Generate frames for face capture - captures 20 images"""
    target_dir = KNOWN_FACES_DIR
    
    cap = cv2.VideoCapture(0)
    captured_count = 0
    max_images = 20
    capture_interval = 0.3  # Capture every 0.3 seconds
    last_capture_time = 0
    
    # Check existing images for this person
    existing = [f for f in os.listdir(target_dir) if f.startswith(f"{name}_")]
    if existing:
        captured_count = len(existing)
        print(f"Found {captured_count} existing images for {name}")
    
    # Ensure we don't exceed max
    if captured_count >= max_images:
        print(f"Already have {captured_count} images for {name}, maximum is {max_images}")
        cap.release()
        return
    
    print(f"Starting face capture for {name}. Target: {max_images} images")
    
    while cap.isOpened() and captured_count < max_images:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_time = time.time()
        
        # Detect face
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade_local = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        faces = face_cascade_local.detectMultiScale(gray, 1.1, 4)
        
        # Draw rectangle around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Capture image if face detected and interval has passed
        if len(faces) > 0 and (current_time - last_capture_time) >= capture_interval:
            if captured_count < max_images:
                # Save face image with timestamp
                timestamp = int(current_time * 1000)
                img_path = os.path.join(target_dir, f"{name}_{captured_count}_{timestamp}.jpg")
                cv2.imwrite(img_path, frame)
                
                # Add encoding
                recognizer.add_known_face_encoding(name, img_path)
                captured_count += 1
                last_capture_time = current_time
                
                print(f"Captured image {captured_count}/{max_images} for {name}")
        
        # Add text overlay
        cv2.putText(frame, f"Person: {name}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Images: {captured_count}/{max_images}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Add face detection status
        if len(faces) > 0:
            cv2.putText(frame, "Face Detected ✓", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No Face Detected - Please look at camera", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Show progress bar
        progress_width = int((captured_count / max_images) * 400)
        cv2.rectangle(frame, (10, 120), (10 + progress_width, 140), (0, 255, 0), -1)
        cv2.rectangle(frame, (10, 120), (410, 140), (255, 255, 255), 2)
        
        if captured_count >= max_images:
            cv2.putText(frame, "✓ CAPTURE COMPLETE! ✓", (10, 170),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        ret, jpeg = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
        
        # Small delay to control frame rate
        time.sleep(0.05)
    
    cap.release()
    print(f"Face capture completed for {name} with {captured_count} images")
    
    # Update session
    with lock:
        if session_id in capture_sessions:
            capture_sessions[session_id]['complete'] = True

def generate_detection_frames():
    """Generate frames for live face detection"""
    cap = cv2.VideoCapture(0)
    global current_user_id, current_user_email, last_unknown_detection
    global unknown_detection_start
    
    # Unknown detection tracking
    unknown_start_time = None
    
    while cap.isOpened():
        # Check if camera should be active
        if not camera_active.get('detection', True):
            break
            
        ret, frame = cap.read()
        if not ret:
            break
        
        # Recognize faces
        face_locations, face_names, is_known_list = recognizer.recognize_faces(frame)
        
        current_time = time.time()
        unknown_detected = False
        
        # Process each detected face
        for i, (top, right, bottom, left) in enumerate(face_locations):
            name = face_names[i]
            is_known = is_known_list[i] if i < len(is_known_list) else False
            
            # Set color based on face type
            if is_known:
                color = (0, 255, 0)  # Green for known
                
                # Get emotion for known faces
                face_roi = frame[top:bottom, left:right]
                emotion = detect_emotion(face_roi)
                display_text = f"{name} - {emotion}"
                
            else:
                color = (0, 0, 255)  # Red for unknown
                display_text = "UNKNOWN PERSON"
                unknown_detected = True
            
            # Draw rectangle
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Put text with background
            text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (left, top-30), (left + text_size[0], top-10), color, -1)
            cv2.putText(frame, display_text, (left, top-15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Handle unknown person detection - VISUAL ONLY
        if unknown_detected:
            if unknown_start_time is None:
                # First time unknown detected
                unknown_start_time = current_time
                cv2.putText(frame, f"Unknown detected - confirming for 3s...", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            else:
                # Check elapsed time
                elapsed_time = current_time - unknown_start_time
                
                if elapsed_time >= unknown_confirmation_time:
                    # Show confirmation (email is sent via JavaScript)
                    cv2.putText(frame, f"⚠️ UNKNOWN CONFIRMED ({int(elapsed_time)}s)", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    # Show countdown
                    remaining = unknown_confirmation_time - elapsed_time
                    cv2.putText(frame, f"Confirming unknown... {remaining:.1f}s", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        else:
            # Reset timer if no unknown person
            unknown_start_time = None
        
        # Add status text
        cv2.putText(frame, f"Detection Active", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show count of unknown persons detected
        unknown_count = sum(1 for is_known in is_known_list if not is_known)
        if unknown_count > 0:
            cv2.putText(frame, f"Unknown Persons: {unknown_count}", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        ret, jpeg = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
        
        time.sleep(0.03)  # ~30 FPS
    
    cap.release()
    print("Detection camera stopped")

# Add this near the top after configuration to test email
def test_email_credentials():
    """Test if email credentials work"""
    try:
        server = smtplib.SMTP(app.config['MAIL_SERVER'], app.config['MAIL_PORT'])
        server.starttls()
        server.login(app.config['MAIL_USERNAME'], app.config['MAIL_PASSWORD'])
        server.quit()
        print("✅ Email credentials verified successfully")
        return True
    except Exception as e:
        print(f"❌ Email credentials error: {e}")
        print("Please check your Gmail app password")
        return False

# Call this after configuration
test_email_credentials()

# ----------------------------
# Decorators
# ----------------------------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login first', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ----------------------------
# Routes
# ----------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        age = request.form.get('age')
        mobile = request.form.get('mobile')
        guardian_mobile = request.form.get('guardian_mobile')
        trusted_email = request.form.get('trusted_email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return render_template('register.html')
        
        # Check if user exists
        existing = get_user_by_name(name)
        if existing:
            flash('Username already exists', 'error')
            return render_template('register.html')
        
        # Add to database
        user_id = add_user(name, age, mobile, guardian_mobile, trusted_email, password)
        
        if user_id:
            session['user_id'] = user_id
            session['username'] = name
            session['trusted_email'] = trusted_email
            session['capture_person_name'] = name
            
            # Redirect to face capture
            return redirect(url_for('capture_faces_page'))
        else:
            flash('Registration failed', 'error')
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        name = request.form.get('name')
        password = request.form.get('password')
        
        user = get_user_by_name(name)
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['name']
            session['trusted_email'] = user['trusted_email']
            
            global current_user_id, current_user_email
            current_user_id = user['id']
            current_user_email = user['trusted_email']
            
            flash('Login successful', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully', 'success')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', username=session.get('username'))

@app.route('/profile')
@login_required
def profile():
    user = get_user_by_id(session['user_id'])
    return render_template('profile.html', user=user)

@app.route('/sos')
@login_required
def sos():
    # Send SOS email
    trusted_email = session.get('trusted_email')
    if trusted_email:
        send_sos_alert(trusted_email)
        flash('SOS alert sent to trusted contact!', 'success')
    else:
        flash('No trusted email found', 'error')
    
    return render_template('sos.html')

@app.route('/video-feed-capture/<session_id>')
def video_feed_capture(session_id):
    session_data = capture_sessions.get(session_id)
    if not session_data:
        return "Session not found", 404
    
    return Response(generate_capture_frames(session_id, session_data['name']),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/check-frame', methods=['POST'])
@login_required
def check_frame():
    """Check if frame contains unknown persons"""
    try:
        # Get the frame from request
        frame_file = request.files['frame']
        
        # Read image
        img_bytes = frame_file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'has_unknown': False, 'unknown_count': 0})
        
        # Recognize faces
        face_locations, face_names, is_known_list = recognizer.recognize_faces(frame)
        
        # Count unknown persons (where is_known is False)
        unknown_count = sum(1 for is_known in is_known_list if not is_known)
        
        return jsonify({
            'has_unknown': unknown_count > 0,
            'unknown_count': unknown_count,
            'face_count': len(face_locations)
        })
        
    except Exception as e:
        print(f"Error checking frame: {e}")
        return jsonify({'has_unknown': False, 'unknown_count': 0, 'error': str(e)})

@app.route('/check-capture-status')
@login_required
def check_capture_status():
    """Check status of face capture"""
    person_name = session.get('capture_person_name')
    
    if not person_name:
        return jsonify({'count': 0, 'complete': False})
    
    try:
        # Count images
        target_dir = KNOWN_FACES_DIR
        images = [f for f in os.listdir(target_dir) if f.startswith(f"{person_name}_")]
        count = len(images)
        complete = count >= 20
        
        # If complete, clear session data
        if complete:
            session.pop('capture_person_name', None)
        
        return jsonify({
            'count': count, 
            'complete': complete,
            'person_name': person_name
        })
    except Exception as e:
        print(f"Error checking capture status: {e}")
        return jsonify({'count': 0, 'complete': False, 'error': str(e)})

@app.route('/add-trusted', methods=['GET', 'POST'])
@login_required
def add_trusted():
    if request.method == 'POST':
        person_name = request.form.get('person_name')
        
        if person_name:
            # Store in session for capture
            session['capture_person_name'] = person_name
            flash(f'Starting face capture for {person_name}. Please look at the camera.', 'success')
            return redirect(url_for('capture_faces_page'))
        else:
            flash('Please enter a person name', 'error')
            return redirect(url_for('add_trusted'))
    
    return render_template('add_trusted.html')

@app.route('/capture-faces-page')
@login_required
def capture_faces_page():
    """Page for capturing faces"""
    person_name = session.get('capture_person_name')
    
    if not person_name:
        flash('No person selected for capture', 'error')
        return redirect(url_for('add_trusted'))
    
    # Generate unique session ID
    session_id = str(uuid.uuid4())
    
    with lock:
        capture_sessions[session_id] = {
            'name': person_name,
            'complete': False,
            'start_time': time.time()
        }
    
    return render_template('capture_faces.html', session_id=session_id, name=person_name)

@app.route('/live-detection')
@login_required
def live_detection():
    global camera_active
    camera_active['detection'] = False  # Start with camera off
    return render_template('live_detection.html')

@app.route('/start-detection')
@login_required
def start_detection():
    global camera_active, current_user_email, unknown_detection_start
    camera_active['detection'] = True
    current_user_email = session.get('trusted_email')
    # Reset detection timers
    unknown_detection_start = None
    
    # Reset last email time for this user
    user_id = session.get('user_id')
    if user_id:
        last_email_time[user_id] = 0
    
    return jsonify({'status': 'started'})

@app.route('/stop-detection')
@login_required
def stop_detection():
    global camera_active
    camera_active['detection'] = False
    return jsonify({'status': 'stopped'})

@app.route('/video-feed-detection')
@login_required
def video_feed_detection():
    global camera_active
    camera_active['detection'] = True
    return Response(generate_detection_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/check-camera-status')
def check_camera_status():
    return jsonify({'active': camera_active.get('detection', False)})

@app.route('/get-email-stats')
@login_required
def get_email_stats():
    """Get email statistics for the current user"""
    global email_sent_count
    user_id = session.get('user_id')
    count = email_sent_count.get(user_id, 0)
    return jsonify({'emails_sent': count})

# Add this new route to handle unknown alerts from JavaScript
@app.route('/send-unknown-alert', methods=['POST'])
@login_required
def send_unknown_alert():
    """Send unknown person alert with location from JavaScript"""
    try:
        data = request.get_json()
        latitude = data.get('lat')
        longitude = data.get('lon')
        screenshot_data = data.get('screenshot')
        
        trusted_email = session.get('trusted_email')
        user_id = session.get('user_id')
        
        if not trusted_email:
            return jsonify({'success': False, 'message': 'No trusted email found'})
        
        # Check cooldown for this specific user
        current_time = time.time()
        if user_id in last_email_time:
            time_since_last = current_time - last_email_time[user_id]
            if time_since_last < unknown_email_cooldown:
                remaining = unknown_email_cooldown - time_since_last
                return jsonify({
                    'success': False, 
                    'message': f'Cooldown active. Please wait {remaining:.0f} seconds.',
                    'cooldown': True
                })
        
        # Create location string
        if latitude and longitude:
            location = f"Latitude: {latitude}\nLongitude: {longitude}\n(Provided by browser GPS)"
            # Also store in cookies for backup
            response = make_response(jsonify({'success': True}))
            response.set_cookie('latitude', str(latitude), path='/')
            response.set_cookie('longitude', str(longitude), path='/')
        else:
            # Try to get from cookies as fallback
            latitude = request.cookies.get('latitude')
            longitude = request.cookies.get('longitude')
            if latitude and longitude:
                location = f"Latitude: {latitude}\nLongitude: {longitude}\n(From cookies)"
            else:
                location = "Location information unavailable - Please enable location services"
        
        # Handle screenshot
        image_data = None
        screenshot_path = None
        
        if screenshot_data:
            # Remove data URL prefix (e.g., "data:image/jpeg;base64,")
            if ',' in screenshot_data:
                screenshot_data = screenshot_data.split(',')[1]
            
            # Decode base64
            image_bytes = base64.b64decode(screenshot_data)
            
            # Save screenshot temporarily
            timestamp = int(current_time)
            screenshot_filename = f"unknown_{timestamp}.jpg"
            screenshot_path = os.path.join(SCREENSHOTS_DIR, screenshot_filename)
            
            with open(screenshot_path, 'wb') as f:
                f.write(image_bytes)
            
            image_data = image_bytes
        
        # Send email
        subject = f"⚠️ UNKNOWN PERSON DETECTED - Women Safety App"
        
        body = f"""
        ALERT: An unknown person has been detected near the user!
        
        Detection Details:
        ------------------
        Date: {datetime.now().strftime('%Y-%m-%d')}
        Time: {datetime.now().strftime('%H:%M:%S')}
        
        Location Information:
        {location}
        
        This person has been detected for more than 3 seconds.
        
        Action Required:
        Please check on the user's safety immediately.
        
        This is an automated message from Women Safety AI Application.
        """
        
        # Send email
        success = send_email(trusted_email, subject, body, image_data)
        
        if success:
            # Update tracking for this specific user
            if user_id:
                email_sent_count[user_id] = email_sent_count.get(user_id, 0) + 1
                last_email_time[user_id] = current_time
            
            print(f"✅ Alert sent to {trusted_email} (User: {user_id})")
            return jsonify({'success': True, 'message': 'Alert sent successfully'})
        else:
            print(f"❌ Failed to send email to {trusted_email}")
            return jsonify({'success': False, 'message': 'Failed to send email'})
            
    except Exception as e:
        print(f"Error sending unknown alert: {e}")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/send-test-alert', methods=['POST'])
@login_required
def send_test_alert():
    """Send a test alert with location from cookies"""
    data = request.get_json()
    latitude = data.get('latitude')
    longitude = data.get('longitude')
    
    trusted_email = session.get('trusted_email')
    
    if not trusted_email:
        return jsonify({'success': False, 'message': 'No trusted email found'})
    
    # Create location string
    if latitude and longitude:
        location = f"Latitude: {latitude}\nLongitude: {longitude}\n(Provided by browser GPS)"
    else:
        location = "Location information unavailable - Please enable location services"
    
    # Take a screenshot (in a real app, you'd capture from the video feed)
    # For this test, we'll just send the alert without an image
    subject = "⚠️ TEST ALERT - Unknown Person Detection"
    body = f"""
    TEST ALERT: This is a test of the unknown person detection system.
    
    Detection Details:
    ------------------
    Date: {datetime.now().strftime('%Y-%m-%d')}
    Time: {datetime.now().strftime('%H:%M:%S')}
    
    Location Information:
    {location}
    
    This is a TEST message to verify the alert system.
    
    Women Safety AI Application
    """
    
    success = send_email(trusted_email, subject, body)
    
    if success:
        return jsonify({'success': True, 'message': 'Test alert sent successfully'})
    else:
        return jsonify({'success': False, 'message': 'Failed to send test alert'})

# ----------------------------
# Initialize
# ----------------------------
if __name__ == "__main__":
    init_db()
    load_emotion_model()
    
    print("=" * 60)
    print("Women Safety AI Application Started!")
    print("=" * 60)
    print(f"Known faces directory: {KNOWN_FACES_DIR}")
    print(f"Screenshots directory: {SCREENSHOTS_DIR}")
    print(f"Encodings file: {ENCODINGS_FILE}")
    print("=" * 60)
    print("\nFeatures:")
    print("✅ Face recognition for known persons only")
    print("✅ 3-second confirmation for unknown persons")
    print("✅ Automatic email alerts for unknown persons")
    print("✅ 15-second cooldown between emails (per user)")
    print("✅ Browser GPS location tracking")
    print("✅ Emotion detection for known faces")
    print("=" * 60)
    print("\nColor Coding in Detection:")
    print("🟢 Green - Known Person (with emotion)")
    print("🔴 Red - Unknown Person")
    print("=" * 60)
    
    app.run(host="0.0.0.0", port=5000, debug=False)