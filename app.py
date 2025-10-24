from flask import Flask, request, render_template, jsonify, session, redirect, url_for
import torch
from torchvision import transforms
from PIL import Image
from timm import create_model
import os
import mysql.connector
from werkzeug.utils import secure_filename
import bcrypt
import hashlib
import io

app = Flask(__name__)
app.secret_key = 'your-secret-key'  # Change for production

# Configure upload folder and limits
UPLOAD_FOLDER = 'Uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
FREE_UPLOAD_LIMIT = 5 * 1024 * 1024  # 5MB
SUBSCRIBED_UPLOAD_LIMIT = 10 * 1024 * 1024  # 10MB
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Database config (XAMPP MySQL)
db_config = {
    'user': 'root',
    'password': '',
    'host': '127.0.0.1',
    'database': 'ai_detector_db'
}

# Define device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
MODEL_PATH = 'ai_detector.pth'
try:
    model = create_model('resnet50', pretrained=False, num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print("Model loaded successfully")
except FileNotFoundError:
    print(f"Error: {MODEL_PATH} not found. Available files:")
    os.system('dir' if os.name == 'nt' else 'ls -l')
    exit(1)
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Image transform
test_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def compute_image_hash(filepath):
    """Compute SHA-256 hash of an image file."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()

def check_feedback_cache(image_hash, user_id):
    """Check if image has a corrected label in feedback table."""
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        cursor.execute("SELECT corrected_label FROM feedback WHERE image_hash = %s AND user_id = %s", (image_hash, user_id))
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        return result[0] if result else None
    except mysql.connector.Error as e:
        print(f"DB Error: {e}")
        return None

def predict_image(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
        image = test_transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image)
            prob_ai = torch.softmax(output, dim=1)[0][0].item()
        label = "AI-Generated" if prob_ai > 0.5 else "Real"
        confidence = max(prob_ai, 1 - prob_ai)
        return label, confidence, prob_ai
    except Exception as e:
        return "Error", 0.0, 0.0, str(e)

def log_to_db(user_id, filename, label, confidence, prob_ai):
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO predictions (user_id, filename, prediction, confidence, ai_prob) VALUES (%s, %s, %s, %s, %s)",
                      (user_id, filename, label, confidence, prob_ai))
        conn.commit()
        cursor.close()
        conn.close()
        print(f"Logged to DB: {filename}")
    except mysql.connector.Error as e:
        print(f"DB Error: {e}")

def log_feedback(user_id, filename, image_hash, corrected_label):
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO feedback (user_id, filename, image_hash, corrected_label) VALUES (%s, %s, %s, %s)",
                      (user_id, filename, image_hash, corrected_label))
        conn.commit()
        cursor.close()
        conn.close()
        print(f"Feedback logged: {filename}, {corrected_label}")
    except mysql.connector.Error as e:
        print(f"DB Error: {e}")

def get_prediction_history(user_id):
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        cursor.execute("SELECT filename, prediction, confidence, ai_prob, timestamp FROM predictions WHERE user_id = %s ORDER BY timestamp DESC LIMIT 5", (user_id,))
        history = cursor.fetchall()
        cursor.close()
        conn.close()
        return [{'filename': row[0], 'prediction': row[1], 'confidence': row[2], 'ai_prob': row[3], 'timestamp': row[4]} for row in history]
    except mysql.connector.Error as e:
        print(f"DB Error: {e}")
        return []

@app.route('/', methods=['GET'])
def index():
    history = []
    if 'user_id' in session:
        history = get_prediction_history(session['user_id'])
    return render_template('index.html', history=history, user_id=session.get('user_id'), is_subscribed=session.get('is_subscribed', False))

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file:
        upload_limit = SUBSCRIBED_UPLOAD_LIMIT if session.get('is_subscribed', False) else FREE_UPLOAD_LIMIT
        if len(file.read()) > upload_limit:
            return jsonify({'error': f'File exceeds {upload_limit/(1024*1024)}MB limit'})
        file.seek(0)
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        # Check feedback cache
        user_id = session.get('user_id', None)
        image_hash = compute_image_hash(filepath)
        cached_label = check_feedback_cache(image_hash, user_id)
        if cached_label:
            return jsonify({'prediction': cached_label, 'confidence': 1.0, 'ai_prob': 1.0 if cached_label == "AI-Generated" else 0.0, 'from_cache': True})
        # Run model prediction
        label, confidence, prob_ai, *error = predict_image(filepath)
        if label == "Error":
            return jsonify({'error': f'Prediction failed: {error[0]}'})
        log_to_db(user_id, filename, label, confidence, prob_ai)
        return jsonify({'prediction': label, 'confidence': round(confidence, 2), 'ai_prob': round(prob_ai, 2), 'from_cache': False})

@app.route('/feedback', methods=['POST'])
def feedback():
    if 'user_id' not in session:
        return jsonify({'error': 'Please sign in to provide feedback'})
    data = request.form
    filename = data.get('filename')
    corrected_label = data.get('corrected_label')
    if not filename or not corrected_label:
        return jsonify({'error': 'Missing filename or corrected label'})
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'Image not found'})
    image_hash = compute_image_hash(filepath)
    log_feedback(session['user_id'], filename, image_hash, corrected_label)
    return jsonify({'message': f'Feedback recorded: {corrected_label}'})

@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password'].encode('utf-8')
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        cursor.execute("SELECT id, password, is_subscribed FROM users WHERE username = %s", (username,))
        user = cursor.fetchone()
        cursor.close()
        conn.close()
        if user and bcrypt.checkpw(password, user[1].encode('utf-8')):
            session['user_id'] = user[0]
            session['is_subscribed'] = user[2]
            return redirect(url_for('index'))
        return render_template('signin.html', error="Invalid credentials")
    return render_template('signin.html', error=None)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password'].encode('utf-8')
        hashed = bcrypt.hashpw(password, bcrypt.gensalt())
        try:
            conn = mysql.connector.connect(**db_config)
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (username, password, is_subscribed) VALUES (%s, %s, %s)", (username, hashed, False))
            conn.commit()
            cursor.execute("SELECT id FROM users WHERE username = %s", (username,))
            user_id = cursor.fetchone()[0]
            session['user_id'] = user_id
            session['is_subscribed'] = False
            cursor.close()
            conn.close()
            return redirect(url_for('index'))
        except mysql.connector.Error as e:
            return render_template('signup.html', error=f"Signup failed: {e}")
    return render_template('signup.html', error=None)

@app.route('/subscribe', methods=['GET', 'POST'])
def subscribe():
    if 'user_id' not in session:
        return redirect(url_for('signin'))
    if request.method == 'POST':
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET is_subscribed = %s WHERE id = %s", (True, session['user_id']))
        conn.commit()
        cursor.close()
        conn.close()
        session['is_subscribed'] = True
        return redirect(url_for('index'))
    return render_template('subscribe.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('is_subscribed', None)
    return redirect(url_for('index'))

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, port=5000)