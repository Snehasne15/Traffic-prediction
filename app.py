from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import os
import re
import pandas as pd
import numpy as np
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import sqlite3
from functools import wraps
from datetime import datetime

# -----------------------------
# Flask Setup
# -----------------------------
app = Flask(__name__, template_folder="templates")
CORS(app)
app.secret_key = "your-secret-key-change-this-in-production"  # Change this!

# -----------------------------
# Paths
# -----------------------------
MODELS_DIR = "saved_models"
DATASET_PATH = "Banglore_traffic_Dataset.xlsx"
DB_PATH = "traffic_app.db"

# ========== SMTP CONFIGURATION ==========
SMTP_CONFIG = {
    "smtp_server": "smtp.gmail.com",
    "smtp_port": 587,
    "sender_email": "sravanisravani69221@gmail.com",
    "app_password": "mosr dtst doaf zowd"
}
# ========================================

# ========== DATABASE SETUP ==========
def init_db():
    """Initialize SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Users table
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # Alerts table
    c.execute('''CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        from_area TEXT NOT NULL,
        to_area TEXT NOT NULL,
        traffic_volume REAL,
        congestion_level TEXT,
        alert_level TEXT,
        email_sent BOOLEAN DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )''')
    
    conn.commit()
    conn.close()

init_db()

# Database helper
def get_db_connection():
    """Get database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def login_required(f):
    """Decorator to check if user is logged in."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# =====================================

# -----------------------------
# Load Models & Scalers
# -----------------------------
try:
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    reg_model = joblib.load(os.path.join(MODELS_DIR, "modelA_traffic_volume.pkl"))
    clf_model = joblib.load(os.path.join(MODELS_DIR, "modelB_congestion.pkl"))
except Exception as e:
    raise RuntimeError(f"Model loading error: {e}")

# Load encoders
encoder_cols = [
    "Area Name", "Road/Intersection Name", "Weather Conditions",
    "Roadwork and Construction Activity", "Congestion Level"
]
encoders = {}
for col in encoder_cols:
    enc_path = os.path.join(MODELS_DIR, f"encoder_{re.sub(r'[^A-Za-z0-9_]+', '_', col.strip()).lower()}.pkl")
    if os.path.exists(enc_path):
        encoders[col] = joblib.load(enc_path)

FEATURES = [
    "Area Name", "Road/Intersection Name", "Average Speed", "Travel Time Index",
    "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
    "Public Transport Usage", "Traffic Signal Compliance", "Parking Usage",
    "Pedestrian and Cyclist Count", "Weather Conditions", "Roadwork and Construction Activity"
]

# ========== HELPER FUNCTIONS ==========
def safe_encode(col_name, value):
    """Encode categorical values safely."""
    if col_name not in encoders:
        return 0
    encoder = encoders[col_name]
    try:
        if value in encoder.classes_:
            return int(encoder.transform([value])[0])
        else:
            return 0
    except Exception:
        return 0

def decode_congestion(pred_value):
    """Decode numeric congestion label to text."""
    if "Congestion Level" in encoders:
        try:
            return encoders["Congestion Level"].inverse_transform([int(pred_value)])[0]
        except Exception:
            return str(pred_value)
    return str(pred_value)

def alert_from_prediction(volume, congestion_label):
    """Assign alert level based on prediction."""
    if isinstance(congestion_label, str) and congestion_label.lower() == "high":
        return "High"
    elif volume > 20000:
        return "High"
    elif volume > 10000:
        return "Medium"
    else:
        return "Low"

def send_email_alert(recipient_email, from_area, to_area, traffic_volume, congestion_level, alert_level):
    """Send email alert for high traffic."""
    try:
        if not SMTP_CONFIG["sender_email"] or not SMTP_CONFIG["app_password"]:
            return False, "SMTP not configured"
        
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"🚨 High Traffic Alert: {from_area} → {to_area}"
        msg["From"] = SMTP_CONFIG["sender_email"]
        msg["To"] = recipient_email
        
        html = f"""\
        <html>
          <body style="font-family: 'Segoe UI', Arial, sans-serif; line-height: 1.6; color: #333;">
            <div style="max-width: 600px; margin: 0 auto; border: none; border-radius: 12px; overflow: hidden;">
              <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 40px 30px; text-align: center;">
                <h1 style="margin: 0; font-size: 32px; font-weight: bold;">🚨 High Traffic Alert</h1>
                <p style="margin: 10px 0 0 0; font-size: 16px; opacity: 0.95;">Real-time Traffic Update from Bangalore Predictor</p>
              </div>
              
              <div style="background: #f8f9fa; padding: 40px 30px;">
                <h2 style="color: #667eea; margin-top: 0; font-size: 22px;">Route Information</h2>
                
                <div style="background: white; border-radius: 8px; padding: 20px; margin: 20px 0; border-left: 4px solid #667eea;">
                  <table style="width: 100%;">
                    <tr>
                      <td style="padding: 12px 0; border-bottom: 1px solid #eee;"><span style="font-weight: bold; color: #667eea;">📍 From:</span></td>
                      <td style="padding: 12px 0; border-bottom: 1px solid #eee; text-align: right;"><span style="font-size: 16px; font-weight: 600;">{from_area}</span></td>
                    </tr>
                    <tr>
                      <td style="padding: 12px 0; border-bottom: 1px solid #eee;"><span style="font-weight: bold; color: #667eea;">🎯 To:</span></td>
                      <td style="padding: 12px 0; border-bottom: 1px solid #eee; text-align: right;"><span style="font-size: 16px; font-weight: 600;">{to_area}</span></td>
                    </tr>
                    <tr>
                      <td style="padding: 12px 0; border-bottom: 1px solid #eee;"><span style="font-weight: bold; color: #667eea;">🚗 Traffic Volume:</span></td>
                      <td style="padding: 12px 0; border-bottom: 1px solid #eee; text-align: right;"><span style="font-size: 18px; font-weight: bold; color: #d63031;">{int(traffic_volume):,}</span> <span style="color: #666;">vehicles/hr</span></td>
                    </tr>
                    <tr>
                      <td style="padding: 12px 0;"><span style="font-weight: bold; color: #667eea;">🛑 Congestion Level:</span></td>
                      <td style="padding: 12px 0; text-align: right;"><span style="font-size: 16px; font-weight: bold; color: #d63031;">{congestion_level}</span></td>
                    </tr>
                  </table>
                </div>
                
                <div style="background: #fff3cd; border-left: 5px solid #ffc107; padding: 20px; margin: 20px 0; border-radius: 4px;">
                  <p style="margin: 0; font-weight: bold; color: #856404;">💡 Recommendation:</p>
                  <p style="margin: 8px 0 0 0; color: #856404;">Consider taking an alternate route or delaying your travel to avoid congestion.</p>
                </div>

                <p style="color: #666; font-size: 13px; margin-top: 30px; border-top: 1px solid #ddd; padding-top: 20px;">
                  ⏰ Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br>
                  This is an automated alert from <strong>Bangalore Traffic Prediction System</strong>.<br>
                  Please do not reply to this email.
                </p>
              </div>
              
              <div style="background: #2c3e50; color: white; padding: 20px; text-align: center; font-size: 12px;">
                <p style="margin: 0;">🚦 Bangalore Traffic Predictor | Real-time Analysis System</p>
              </div>
            </div>
          </body>
        </html>
        """
        
        msg.attach(MIMEText(html, "html"))
        
        with smtplib.SMTP(SMTP_CONFIG["smtp_server"], SMTP_CONFIG["smtp_port"]) as server:
            server.starttls()
            server.login(SMTP_CONFIG["sender_email"], SMTP_CONFIG["app_password"])
            server.send_message(msg)
        
        return True, "Alert email sent successfully"
    
    except smtplib.SMTPAuthenticationError:
        return False, "SMTP Authentication failed"
    except smtplib.SMTPException as e:
        return False, f"SMTP error: {str(e)}"
    except Exception as e:
        return False, str(e)

# ========================================

# ========== AUTH ROUTES ==========
@app.route("/signup", methods=["GET", "POST"])
def signup():
    """User signup."""
    if request.method == "POST":
        data = request.get_json()
        username = data.get("username", "").strip()
        email = data.get("email", "").strip()
        password = data.get("password", "")
        confirm_password = data.get("confirm_password", "")
        
        if not all([username, email, password, confirm_password]):
            return jsonify({"success": False, "error": "All fields required"}), 400
        
        if password != confirm_password:
            return jsonify({"success": False, "error": "Passwords don't match"}), 400
        
        if len(password) < 6:
            return jsonify({"success": False, "error": "Password must be at least 6 characters"}), 400
        
        conn = get_db_connection()
        c = conn.cursor()
        
        try:
            hashed_password = generate_password_hash(password)
            c.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                     (username, email, hashed_password))
            conn.commit()
            return jsonify({"success": True, "message": "Signup successful! Please login."}), 201
        except sqlite3.IntegrityError:
            return jsonify({"success": False, "error": "Username or email already exists"}), 400
        finally:
            conn.close()
    
    return render_template("signup.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    """User login."""
    if request.method == "POST":
        data = request.get_json()
        username = data.get("username", "").strip()
        password = data.get("password", "")
        
        if not username or not password:
            return jsonify({"success": False, "error": "Username and password required"}), 400
        
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT id, password, email FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user["password"], password):
            session["user_id"] = user["id"]
            session["username"] = username
            session["email"] = user["email"]
            return jsonify({"success": True, "message": "Login successful!"}), 200
        else:
            return jsonify({"success": False, "error": "Invalid credentials"}), 401
    
    return render_template("login.html")

@app.route("/logout")
def logout():
    """User logout."""
    session.clear()
    return redirect(url_for("login"))

@app.route("/api/user", methods=["GET"])
def get_user():
    """Get current logged-in user info."""
    if "user_id" not in session:
        return jsonify({"authenticated": False}), 401
    
    return jsonify({
        "authenticated": True,
        "user_id": session["user_id"],
        "username": session.get("username"),
        "email": session.get("email")
    }), 200

# ================================

# ========== DASHBOARD ROUTES ==========
@app.route("/dashboard")
@login_required
def dashboard():
    """Dashboard page for logged-in users."""
    return render_template("dashboard.html")

@app.route("/api/alerts", methods=["GET"])
def get_user_alerts():
    """Get all alerts for logged-in user."""
    if "user_id" not in session:
        return jsonify({"error": "Not authenticated"}), 401
    
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""SELECT id, from_area, to_area, traffic_volume, congestion_level, 
                 alert_level, email_sent, created_at FROM alerts 
                 WHERE user_id = ? ORDER BY created_at DESC LIMIT 50""",
             (session["user_id"],))
    alerts = [dict(row) for row in c.fetchall()]
    conn.close()
    
    return jsonify({"alerts": alerts}), 200

@app.route("/api/alerts/clear", methods=["POST"])
def clear_alerts():
    """Clear all alerts for logged-in user."""
    if "user_id" not in session:
        return jsonify({"error": "Not authenticated"}), 401
    
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("DELETE FROM alerts WHERE user_id = ?", (session["user_id"],))
    conn.commit()
    conn.close()
    
    return jsonify({"success": True, "message": "Alerts cleared"}), 200

# ====================================

# ========== PREDICTION ROUTES ==========
@app.route("/predict_route", methods=["POST"])
def predict_route():
    """Predict traffic and save alert."""
    if "user_id" not in session:
        return jsonify({"error": "Not authenticated"}), 401
    
    body = request.get_json(force=True)
    from_area = body.get("from", "").strip()
    to_area = body.get("to", "").strip()
    
    if not from_area or not to_area:
        return jsonify({"error": "Provide both 'from' and 'to' areas"}), 400
    
    if not os.path.exists(DATASET_PATH):
        return jsonify({"error": f"Dataset not found"}), 500
    
    df = pd.read_excel(DATASET_PATH)
    
    subset = df[
        df["Area Name"].astype(str).str.contains(from_area, case=False, na=False) |
        df["Area Name"].astype(str).str.contains(to_area, case=False, na=False)
    ]
    
    if subset.empty:
        subset = df.copy()
    
    numeric_avg = subset.mean(numeric_only=True)
    common_weather = subset["Weather Conditions"].mode()[0] if "Weather Conditions" in subset.columns else "Clear"
    common_roadwork = subset["Roadwork and Construction Activity"].mode()[0] if "Roadwork and Construction Activity" in subset.columns else "No"
    common_road = subset["Road/Intersection Name"].mode()[0] if "Road/Intersection Name" in subset.columns else ""
    
    example = {
        "Area Name": f"{from_area}-{to_area}",
        "Road/Intersection Name": common_road,
        "Average Speed": numeric_avg.get("Average Speed", 0.0),
        "Travel Time Index": numeric_avg.get("Travel Time Index", 0.0),
        "Road Capacity Utilization": numeric_avg.get("Road Capacity Utilization", 0.0),
        "Incident Reports": numeric_avg.get("Incident Reports", 0.0),
        "Environmental Impact": numeric_avg.get("Environmental Impact", 0.0),
        "Public Transport Usage": numeric_avg.get("Public Transport Usage", 0.0),
        "Traffic Signal Compliance": numeric_avg.get("Traffic Signal Compliance", 0.0),
        "Parking Usage": numeric_avg.get("Parking Usage", 0.0),
        "Pedestrian and Cyclist Count": numeric_avg.get("Pedestrian and Cyclist Count", 0.0),
        "Weather Conditions": common_weather,
        "Roadwork and Construction Activity": common_roadwork
    }
    
    x = {}
    for f in FEATURES:
        if f in ["Area Name", "Road/Intersection Name", "Weather Conditions", "Roadwork and Construction Activity"]:
            x[f] = safe_encode(f, example.get(f, ""))
        else:
            x[f] = float(example.get(f, 0.0))
    
    X_df = pd.DataFrame([x], columns=FEATURES).fillna(0)
    X_scaled = scaler.transform(X_df)
    
    pred_vol = float(reg_model.predict(X_scaled)[0])
    pred_cong_raw = clf_model.predict(X_scaled)[0]
    pred_cong_label = decode_congestion(pred_cong_raw)
    alert = alert_from_prediction(pred_vol, pred_cong_label)
    
    generated_input = {k: round(v, 2) if isinstance(v, (int, float)) else v for k, v in example.items()}
    
    # Save alert to database
    email_sent = False
    if alert == "High":
        success, msg = send_email_alert(
            session.get("email"),
            from_area,
            to_area,
            pred_vol,
            pred_cong_label,
            alert
        )
        email_sent = success
    
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""INSERT INTO alerts (user_id, from_area, to_area, traffic_volume, 
                 congestion_level, alert_level, email_sent) 
                 VALUES (?, ?, ?, ?, ?, ?, ?)""",
             (session["user_id"], from_area, to_area, pred_vol, pred_cong_label, alert, email_sent))
    conn.commit()
    conn.close()
    
    return jsonify({
        "from": from_area,
        "to": to_area,
        "generated_input": generated_input,
        "predicted_traffic_volume": round(pred_vol, 2),
        "predicted_congestion": pred_cong_label,
        "alert": alert,
        "email_sent": email_sent
    }), 200

# ======================================

@app.route("/")
def index():
    """Redirect to dashboard or login."""
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))

@app.route("/health", methods=["GET"])
def health():
    """Health check."""
    return jsonify({"status": "ok"}), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)