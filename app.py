from flask import Flask, redirect, url_for, render_template, Response, request, jsonify, session
from captcha import generate_numeric_captcha
import cv2
import os

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', os.urandom(24))

from VirtualPainter import generate_frames, save_drawing, clear_canvas, get_current_label, initialize_camera

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/save_drawing', methods=['POST'])
def save_drawing_route():
    return save_drawing(request)

@app.route('/clear_canvas', methods=['GET', 'POST'])
def clear_canvas_route():
    clear_canvas()
    if request.is_json or request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return jsonify({"success": True, "message": "Canvas cleared"})
    return redirect(url_for('home'))

@app.route('/refresh_camera', methods=['POST'])
def refresh_camera():
    initialize_camera()
    return redirect(url_for('home'))

@app.route("/")
def home():
    current_char = get_current_label()
    
    # Generate new captcha on load if one doesn't exist
    captcha_text, captcha_img = generate_numeric_captcha()
    session['expected_captcha'] = captcha_text
    
    return render_template("feature.html", 
                           recognized_char=current_char,
                           captcha_img=captcha_img)

@app.route("/verify_captcha", methods=["POST"])
def verify_captcha():
    data = request.get_json()
    user_input = data.get("captcha_input", "")
    expected = session.get("expected_captcha", "")
    
    if user_input and user_input == expected:
        return jsonify({"success": True, "message": "CAPTCHA Verified Successfully!"})
    else:
        return jsonify({"success": False, "message": "Incorrect CAPTCHA. Please try again."})

@app.route("/refresh_captcha", methods=["POST", "GET"])
def refresh_captcha():
    captcha_text, captcha_img = generate_numeric_captcha()
    session['expected_captcha'] = captcha_text
    return jsonify({"success": True, "captcha_img": captcha_img})

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route('/get_recognized_char')
def get_recognized_char():
    current_char = get_current_label()
    return jsonify({
        'recognized_char': current_char or 'None'
    })

if __name__ == "__main__":
    print("Starting Flask app...")
    app.run(debug=True)
