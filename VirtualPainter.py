import cv2
import numpy as np
import os
import HandTrackingModule as htm
from flask import Blueprint, render_template, request, session, flash, redirect, url_for, Response
import random
import pygame
import time
import threading
import tensorflow as tf
from tensorflow.keras.models import load_model

# Global variables
camera = None
detector = None
drawing_points = []
current_drawing = []
xp, yp = 0, 0
imgCanvas = None
is_drawing = False

try:
    EnsembleModels = []
    for i in range(10):
        model_path = os.path.join("models", f"ensemble_model_{i}.h5")
        if os.path.exists(model_path):
            EnsembleModels.append(load_model(model_path))
    
    if len(EnsembleModels) == 10:
        print(f"Digit CNN ensemble of {len(EnsembleModels)} models loaded successfully")
        NumMODEL = EnsembleModels[0] # Fallback reference
        MODELS_AVAILABLE = True
    else:
        NumMODEL = load_model("hardcore_model.h5")
        EnsembleModels = [NumMODEL]
        print("Digit CNN loaded successfully (Fallback to single model)")
        MODELS_AVAILABLE = True
except Exception as e:
    print(f"Error loading models: {e}")
    NumMODEL = None
    EnsembleModels = []
    MODELS_AVAILABLE = False

try:
    from digit_classifier_utils import (is_potentially_digit_eight, enhance_8_vs_3_features,
                                       distinguish_6_vs_9, distinguish_0_vs_6, 
                                       distinguish_1_vs_7, enhance_digit_features, distinguish_1_vs_2)
    DIGIT_CLASSIFIER_AVAILABLE = True
except ImportError:
    DIGIT_CLASSIFIER_AVAILABLE = False

NumLABELS = {0:'0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9'}

PREDICT = "num"  # Always num
label = ""
rect_min_x, rect_max_x = 0, 0
rect_min_y, rect_max_y = 0, 0
number_xcord = []
number_ycord = []

DRAWING_MODE = "draw"
ICON_ACTIVATION_DISTANCE = 40
icon_hover_counter = 0
ICON_HOVER_THRESHOLD = 2

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
GREEN = (0, 255, 0)
BACKGROUND = (255, 255, 255)
FORGROUND = (0, 255, 0)
BORDER = (0, 255, 0)
BOUNDRYINC = 5

brushThickness = 5
eraserThickness = 15
drawColor = (0, 0, 255)
lastdrawColor = (0, 0, 1)
modeValue = "NUM"
modeColor = RED

smoothing_factor = 0.7
prev_x, prev_y = 0, 0

pygame.init()
DISPLAYSURF = None
ERASER_ICON = None
PENCIL_ICON = None
ICON_SIZE = (60, 60)

VirtualPainter = Blueprint("HandTrackingModule", __name__, static_folder="static", template_folder="templates")
def initialize_camera():
    global camera, detector, imgCanvas, DISPLAYSURF, ERASER_ICON, PENCIL_ICON
    try:
        # Clean up existing camera first
        if camera is not None:
            try:
                camera.release()
            except:
                pass
            camera = None
            
        # Try different camera indices and methods
        camera_indices = [0, 1]  # Try camera 0 and 1
        
        for camera_index in camera_indices:
            print(f"Trying camera {camera_index}...")
            
            # Try with DirectShow first (better for forcing 1080p on Windows)
            camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if camera.isOpened():
                ret, test_frame = camera.read()
                if ret and test_frame is not None:
                    print(f"Camera {camera_index} working with DirectShow")
                    break
            
            # Release and try without DirectShow
            if camera:
                camera.release()
            
            camera = cv2.VideoCapture(camera_index)
            if camera.isOpened():
                ret, test_frame = camera.read()
                if ret and test_frame is not None:
                    print(f"Camera {camera_index} working without DirectShow")
                    break
            
            # Clean up if this attempt failed
            if camera:
                camera.release()
                camera = None
        
        if camera and camera.isOpened():
            # Set camera properties optimized for smooth drawing
            width, height = 1920, 1080  # Good balance of resolution and performance
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            camera.set(cv2.CAP_PROP_FPS, 30)  # Higher FPS for smoother tracking
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
            camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus for stability
            
            # Test if camera actually works after setting properties
            ret, test_frame = camera.read()
            if ret and test_frame is not None:
                h, w, c = test_frame.shape
                imgCanvas = np.zeros((h, w, 3), np.uint8)
                # Optimized detector settings for smooth finger tracking
                detector = htm.handDetector(mode=False, maxHands=1, modelComplexity=0, detectionCon=0.7, trackCon=0.5)
                
                # Initialize pygame surface for recognition (if needed)
                try:
                    DISPLAYSURF = pygame.display.set_mode((width, height), flags=pygame.HIDDEN)
                    pygame.display.set_caption("Digit Board")
                except:
                    print("Pygame display initialization failed, continuing without it")
                # Try to load optional icon images from static/img
                try:
                    eraser_path = os.path.join('static', 'img', 'eraser.png')
                    # we expect the marker icon to be named marker.png in static/img
                    marker_path = os.path.join('static', 'img', 'marker.png')
                    if os.path.exists(eraser_path):
                        ERASER_ICON = cv2.imread(eraser_path, cv2.IMREAD_UNCHANGED)
                    if os.path.exists(marker_path):
                        PENCIL_ICON = cv2.imread(marker_path, cv2.IMREAD_UNCHANGED)
                except Exception:
                    ERASER_ICON = None
                    PENCIL_ICON = None

                print(f"Camera initialized successfully with dimensions {w}x{h}")
                return True
            else:
                print("Camera opened but cannot read frames after property setting")
                camera.release()
                camera = None
        else:
            print("No camera could be opened")
            
        return False
                    
    except Exception as e:
        print(f"Camera initialization error: {e}")
        if camera:
            try:
                camera.release()
            except:
                pass
        camera = None
        return False

def cleanup_camera():
    global camera
    try:
        if camera and camera.isOpened():
            camera.release()
        camera = None
        cv2.destroyAllWindows()  # Clean up any OpenCV windows
        print("Camera cleaned up successfully")
    except Exception as e:
        print(f"Camera cleanup error: {e}")
        camera = None

def check_icon_activation(x, y, img_height, img_width):
    """Check if finger is pointing at eraser or pencil icon - Optimized for responsiveness"""
    global DRAWING_MODE, icon_hover_counter
    
    # Define icon regions (top-left for eraser, top-right for pencil)
    eraser_center_x = 50  # 20px from left + 30px icon radius
    eraser_center_y = 50  # 20px from top + 30px icon radius
    
    pencil_center_x = img_width - 50  # 20px from right + 30px icon radius  
    pencil_center_y = 50  # 20px from top + 30px icon radius
    
    # Calculate distances
    eraser_distance = np.sqrt((x - eraser_center_x)**2 + (y - eraser_center_y)**2)
    pencil_distance = np.sqrt((x - pencil_center_x)**2 + (y - pencil_center_y)**2)
    
    # Check if finger is pointing at icons - More responsive activation
    if eraser_distance < ICON_ACTIVATION_DISTANCE:
        icon_hover_counter += 1
        if icon_hover_counter >= ICON_HOVER_THRESHOLD:  # Faster activation
            DRAWING_MODE = "erase"
            icon_hover_counter = 0
            return "eraser"
    elif pencil_distance < ICON_ACTIVATION_DISTANCE:
        icon_hover_counter += 1
        if icon_hover_counter >= ICON_HOVER_THRESHOLD:  # Faster activation
            DRAWING_MODE = "draw"
            icon_hover_counter = 0
            return "pencil"
    else:
        icon_hover_counter = 0
    
    return None

def draw_overlay_icons(img):
    """Draw eraser and pencil icons on the image"""
    global DRAWING_MODE
    img_height, img_width = img.shape[:2]
    
    # Try to use PNG icons (with alpha) if available. Otherwise fall back to drawn shapes.
    eraser_center = (50, 50)
    pencil_center = (img_width - 50, 50)

    def overlay_png(bg, fg, top_left_x, top_left_y, size):
        """Overlay an RGBA PNG (fg) onto BGR image (bg) at top-left coords."""
        try:
            fg_resized = cv2.resize(fg, size, interpolation=cv2.INTER_AREA)
            h_fg, w_fg = fg_resized.shape[:2]
            if fg_resized.shape[2] == 4:
                alpha = fg_resized[:, :, 3] / 255.0
                for c in range(3):
                    bg[top_left_y:top_left_y+h_fg, top_left_x:top_left_x+w_fg, c] = (
                        alpha * fg_resized[:, :, c] + (1 - alpha) * bg[top_left_y:top_left_y+h_fg, top_left_x:top_left_x+w_fg, c]
                    ).astype(bg.dtype)
            else:
                bg[top_left_y:top_left_y+h_fg, top_left_x:top_left_x+w_fg] = fg_resized[:, :, :3]
        except Exception:
            pass

    # Top-left coords for icons (clamp to frame bounds)
    ex = max(0, eraser_center[0] - ICON_SIZE[0]//2)
    ey = max(0, eraser_center[1] - ICON_SIZE[1]//2)
    px = max(0, pencil_center[0] - ICON_SIZE[0]//2)
    py = max(0, pencil_center[1] - ICON_SIZE[1]//2)

    try:
        if ERASER_ICON is not None:
            overlay_png(img, ERASER_ICON, ex, ey, ICON_SIZE)
        else:
            eraser_color = (0, 0, 255) if DRAWING_MODE == "erase" else (128, 128, 128)
            eraser_thickness = 3 if DRAWING_MODE == "erase" else 2
            cv2.circle(img, eraser_center, 30, (255, 255, 255), -1)
            cv2.circle(img, eraser_center, 30, eraser_color, eraser_thickness)
            cv2.rectangle(img, (35, 40), (65, 60), eraser_color, -1 if DRAWING_MODE == "erase" else 2)

        if PENCIL_ICON is not None:
            overlay_png(img, PENCIL_ICON, px, py, ICON_SIZE)
        else:
            pencil_color = (255, 0, 0) if DRAWING_MODE == "draw" else (128, 128, 128)
            pencil_thickness = 3 if DRAWING_MODE == "draw" else 2
            cv2.circle(img, pencil_center, 30, (255, 255, 255), -1)
            cv2.circle(img, pencil_center, 30, pencil_color, pencil_thickness)
            pencil_x = pencil_center[0]
            pencil_y = pencil_center[1]
            cv2.line(img, (pencil_x-10, pencil_y-10), (pencil_x+10, pencil_y+10), pencil_color, 3)
            cv2.circle(img, (pencil_x+5, pencil_y+5), 3, pencil_color, -1)
    except Exception:
        # Safety fallback
        cv2.circle(img, eraser_center, 30, (255, 255, 255), -1)
        cv2.circle(img, eraser_center, 30, (128, 128, 128), 2)
        cv2.circle(img, pencil_center, 30, (255, 255, 255), -1)
        cv2.circle(img, pencil_center, 30, (128, 128, 128), 2)

def generate_frames():
    global camera, detector, drawing_points, current_drawing, xp, yp, imgCanvas, is_drawing
    global PREDICT, label, rect_min_x, rect_max_x, rect_min_y, rect_max_y, number_xcord, number_ycord
    global drawColor, lastdrawColor, modeValue, modeColor, DISPLAYSURF
    
    # Always try to initialize camera at the start of frame generation
    # This ensures camera works even after refresh
    print("Starting camera initialization...")
    camera_retry_count = 0
    max_retries = 3
    
    # Force re-initialization if camera is None or not opened
    if camera is None or not camera.isOpened():
        while camera_retry_count < max_retries:
            if initialize_camera():
                print("Camera initialized successfully!")
                break
            camera_retry_count += 1
            print(f"Camera initialization attempt {camera_retry_count} failed, retrying...")
            time.sleep(1)  # Wait a second before retry
    
    if camera is None or not camera.isOpened():
        print("Failed to initialize camera after all retries")
        # Create a more informative placeholder image
        placeholder = np.zeros((1080, 1920, 3), np.uint8)
        cv2.putText(placeholder, "Camera not available", (120, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(placeholder, "Please check camera settings", (80, 250), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
        cv2.putText(placeholder, "Try clicking refresh button", (110, 310), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
        
        # Continuously yield the placeholder until camera is available
        retry_count = 0
        while retry_count < 50:  # Limit placeholder frames to avoid infinite loop
            # Try to initialize camera every few frames
            if retry_count % 10 == 0:
                if initialize_camera():
                    print("Camera became available, breaking from placeholder loop")
                    break
            
            ret, buffer = cv2.imencode('.jpg', placeholder)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.1)  # Reduce CPU usage
            retry_count += 1
        
        # If camera is still not available after retries, start fresh
        if camera is None or not camera.isOpened():
            return
    
    # Load header images for drawing tools
    folderPath = "Header"
    if os.path.exists(folderPath):
        myList = os.listdir(folderPath)
        overlayList = []
        for imPath in myList:
            image = cv2.imread(f'{folderPath}/{imPath}')
            if image is not None:
                overlayList.append(image)
        header = overlayList[0] if overlayList else None
    else:
        header = None
        overlayList = []
    
    # Check MediaPipe availability from HandTrackingModule
    from HandTrackingModule import MEDIAPIPE_AVAILABLE
    
    frame_count = 0
    while camera and camera.isOpened():
        try:
            success, img = camera.read()
            if not success:
                print("Failed to read from camera")
                break
                
            # Flip for mirror effect
            img = cv2.flip(img, 1)
            
            # Ensure imgCanvas exists
            if imgCanvas is None:
                h, w = img.shape[:2]
                imgCanvas = np.zeros((h, w, 3), np.uint8)
            
            # MediaPipe status and hand tracking are handled but no on-camera text overlays are drawn
            # Find hand landmarks and process gestures
            if MEDIAPIPE_AVAILABLE:
                img = detector.findHands(img)
                lmList = detector.findPosition(img, draw=False)
                if len(lmList) > 0:
                    _process_hand_gestures(img, lmList, overlayList, header)
            else:
                # For non-MediaPipe mode, just provide the simple drawing rectangle without text
                cv2.rectangle(img, (50, 150), (600, 450), (255, 255, 255), 2)
            
            # Always try to get recognition mode from session
            try:
                recognition_mode = session.get('recognition_mode', 'off')
                if recognition_mode != PREDICT:
                    if recognition_mode == 'alpha':
                        PREDICT = "alpha"
                        modeValue, modeColor = "ALPHABETS", GREEN
                    elif recognition_mode == 'num':
                        PREDICT = "num"  
                        modeValue, modeColor = "NUMBERS", YELLOW
                    elif recognition_mode == 'alphanum':
                        PREDICT = "alphanum"
                        modeValue, modeColor = "ALPHANUMERIC", (0, 255, 255)  # Cyan color
                    elif recognition_mode == 'off':
                        PREDICT = "off"
                        modeValue, modeColor = "OFF", RED
            except:
                pass  # Session might not be available in streaming context
            
            # Merge canvas with webcam feed
            if imgCanvas is not None:
                imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
                _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
                imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
                img = cv2.bitwise_and(img, imgInv)
                img = cv2.bitwise_or(img, imgCanvas)
            
            # Header overlay has been disabled to avoid the large gray bar on the camera feed.
            # If you want to re-enable header overlays, ensure header images match frame width
            # and uncomment the block below.
            #
            # if header is not None:
            #     try:
            #         h_header = min(header.shape[0], img.shape[0])
            #         w_header = min(header.shape[1], img.shape[1])
            #         img[0:h_header, 0:w_header] = header[0:h_header, 0:w_header]
            #     except:
            #         pass  # Header might not fit
            
            # Recognition status is now presented in the web UI; removed bottom-left text overlay to declutter camera feed
            h, w, _ = img.shape
            
            # Update pygame display
            if DISPLAYSURF is not None:
                try:
                    pygame.display.update()
                except:
                    pass  # Pygame might not be available
            
            # Draw overlay icons for finger interaction
            draw_overlay_icons(img)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', img)
            if ret:
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            
            frame_count += 1
            
            # Minimal delay for smooth performance - optimized for responsiveness
            time.sleep(0.02)  # ~50 FPS for very smooth tracking
            
        except Exception as e:
            print(f"Frame processing error: {e}")
            # Create error frame
            error_img = np.zeros((1080, 1920, 3), np.uint8)
            cv2.putText(error_img, f"Error: {str(e)[:50]}", (10, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(error_img, "Check console for details", (10, 270), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            ret, buffer = cv2.imencode('.jpg', error_img)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            break
    
    # Cleanup when done
    cleanup_camera()

def _process_hand_gestures(img, lmList, overlayList, header):
    """Process hand gestures when MediaPipe is available - Optimized for smooth drawing"""
    global xp, yp, number_xcord, number_ycord, drawColor, lastdrawColor
    global rect_min_x, rect_max_x, rect_min_y, rect_max_y, label, PREDICT
    global imgCanvas, DISPLAYSURF, MODELS_AVAILABLE, DRAWING_MODE
    global smoothing_factor, prev_x, prev_y
    
    # Get raw finger positions
    raw_x1, raw_y1 = lmList[8][1:]  # Index finger tip
    raw_x2, raw_y2 = lmList[12][1:]  # Middle finger tip
    
    # Apply position smoothing for index finger (primary drawing finger)
    if prev_x == 0 and prev_y == 0:
        # First frame, no smoothing
        x1, y1 = raw_x1, raw_y1
        prev_x, prev_y = x1, y1
    else:
        # Smooth position using exponential moving average
        x1 = int(prev_x * smoothing_factor + raw_x1 * (1 - smoothing_factor))
        y1 = int(prev_y * smoothing_factor + raw_y1 * (1 - smoothing_factor))
        prev_x, prev_y = x1, y1
    
    # Middle finger doesn't need smoothing as it's used for selection gestures
    x2, y2 = raw_x2, raw_y2
    
    fingers = detector.fingersUp()
    
    # Check for icon activation (only with index finger up)
    if fingers[1] and not fingers[2]:
        img_height, img_width = img.shape[:2]
        activated_icon = check_icon_activation(x1, y1, img_height, img_width)
        # No on-camera textual feedback; icon state still toggles
    
    # Selection mode (both index and middle fingers up) - Optimized processing
    if fingers[1] and fingers[2]:
        # Only process if we have enough drawing data and recognition is enabled
        if len(number_xcord) > 30 and PREDICT != "off":  # Increased threshold for better recognition
            if drawColor != (0, 0, 0) and lastdrawColor != (0, 0, 0):
                # Sort coordinates once for efficiency
                number_xcord = sorted(number_xcord)
                number_ycord = sorted(number_ycord)
                
                h, w = img.shape[:2]
                rect_min_x = max(number_xcord[0] - BOUNDRYINC, 0)
                rect_max_x = min(w, number_xcord[-1] + BOUNDRYINC)
                rect_min_y = max(0, number_ycord[0] - BOUNDRYINC)
                rect_max_y = min(number_ycord[-1] + BOUNDRYINC, h)
                
                if DISPLAYSURF is not None and MODELS_AVAILABLE:
                    try:
                        # Get the drawing region
                        img_arr = np.array(pygame.PixelArray(DISPLAYSURF))[rect_min_x:rect_max_x, rect_min_y:rect_max_y].T.astype(np.float32)
                        
                        # Removed green recognition boundary to keep the interface clean
                        # cv2.rectangle(imgCanvas, (rect_min_x, rect_min_y), (rect_max_x, rect_max_y), BORDER, 3)
                        
                        # Preprocess for model
                        image = cv2.resize(img_arr, (28, 28))
                        image = np.pad(image, (10, 10), 'constant', constant_values=0)
                        image = cv2.resize(image, (28, 28)) / 255
                        
                        # Predict using appropriate model
                        if PREDICT == "alpha" and AlphaMODEL is not None:
                            predictions = AlphaMODEL.predict(image.reshape(1, 28, 28, 1), verbose=0)
                            label = str(AlphaLABELS[np.argmax(predictions)])
                        elif PREDICT == "num" and MODELS_AVAILABLE:
                            if len(EnsembleModels) > 1:
                                votes = []
                                for m in EnsembleModels:
                                    pred = m.predict(image.reshape(1, 28, 28, 1), verbose=0)
                                    votes.append(np.argmax(pred))
                                from collections import Counter
                                pred_class = Counter(votes).most_common(1)[0][0]
                                label = str(NumLABELS[pred_class])
                            else:
                                predictions = NumMODEL.predict(image.reshape(1, 28, 28, 1), verbose=0)
                                label = str(NumLABELS[np.argmax(predictions)])
                        elif PREDICT == "alphanum":
                            # Use the new trained alphanumeric model if available, otherwise fallback to dual model approach
                            if AlphanumericMODEL is not None:
                                try:
                                    # Convert the processed image back to uint8 format for the alphanumeric model
                                    alphanum_image = (image * 255).astype(np.uint8)
                                    
                                    # Use expanded model if available, otherwise use original
                                    if USE_EXPANDED_MODEL:
                                        char, confidence = predict_expanded_character(alphanum_image)
                                    else:
                                        char, confidence = predict_alphanumeric_character(alphanum_image)
                                        
                                    if char and confidence > 0.1:  # Minimum confidence threshold
                                        label = str(char)
                                    else:
                                        label = ""
                                except Exception as e:
                                    print(f"Alphanumeric prediction error: {e}")
                                    label = ""
                            elif AlphaMODEL is not None and NumMODEL is not None:
                                # Fallback: Try both models and select the one with higher confidence
                                alpha_predictions = AlphaMODEL.predict(image.reshape(1, 28, 28, 1), verbose=0)
                                num_predictions = NumMODEL.predict(image.reshape(1, 28, 28, 1), verbose=0)
                                
                                alpha_confidence = np.max(alpha_predictions)
                                num_confidence = np.max(num_predictions)
                                
                                if alpha_confidence > num_confidence:
                                    label = str(AlphaLABELS[np.argmax(alpha_predictions)])
                                else:
                                    label = str(NumLABELS[np.argmax(num_predictions)])
                            else:
                                label = ""
                        
                        # Clear pygame surface
                        pygame.draw.rect(DISPLAYSURF, BLACK, (0, 0, w, h))
                        
                        # We're removing the white rectangle background that was covering the recognized character
                        # No need to draw a white rectangle here anymore
                    except Exception as e:
                        print(f"Recognition error: {e}")
                        
                # Clear coordinate arrays efficiently
                number_xcord.clear()
                number_ycord.clear()

                xp, yp = 0, 0
                # Provide visual feedback for selection mode
                cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), drawColor, cv2.FILLED)
    
    # Drawing mode (only index finger up) - Optimized for smooth drawing
    elif fingers[1] and not fingers[2]:
        # Check if not pointing at icons (to avoid drawing while activating icons)
        img_height, img_width = img.shape[:2]
        activated_icon = check_icon_activation(x1, y1, img_height, img_width)
        
        if not activated_icon:  # Only draw if not pointing at icons
            # Add coordinates for recognition (use smoothed positions)
            number_xcord.append(x1)
            number_ycord.append(y1)
            
            # Set drawing parameters based on mode
            if DRAWING_MODE == "erase":
                current_color = (0, 0, 0)  # Black for eraser
                thickness = eraserThickness
            else:
                current_color = drawColor
                thickness = brushThickness
            
            # Draw a precise cursor circle for better visual feedback
            cv2.circle(img, (x1, y1), 8, current_color, 2)  # Thin outline circle
            cv2.circle(img, (x1, y1), 3, current_color, -1)  # Small filled center
            
            if xp == 0 and yp == 0:
                xp, yp = x1, y1
            
            # Calculate distance to avoid drawing when finger moves too fast (noise reduction)
            distance = np.sqrt((x1 - xp)**2 + (y1 - yp)**2)
            if distance < 100:  # Only draw if movement is reasonable (not a tracking glitch)
                # Draw smooth lines with anti-aliasing
                cv2.line(img, (xp, yp), (x1, y1), current_color, thickness, cv2.LINE_AA)
                cv2.line(imgCanvas, (xp, yp), (x1, y1), current_color, thickness, cv2.LINE_AA)
                
                if DISPLAYSURF is not None and DRAWING_MODE == "draw":
                    try:
                        pygame.draw.line(DISPLAYSURF, WHITE, (xp, yp), (x1, y1), thickness)
                    except:
                        pass
        
        xp, yp = x1, y1
    else:
        # No drawing fingers detected - reset drawing state
        if xp != 0 or yp != 0:  # We were just drawing
            # Only trigger recognition if there's substantial content
            if len(number_xcord) > 20 and PREDICT != "off":  # Increased threshold for more reliable recognition
                # Add small delay to prevent immediate re-recognition
                time.sleep(0.05)
                recognized = predict_character()
                if recognized:
                    label = recognized
        xp, yp = 0, 0

@VirtualPainter.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@VirtualPainter.route("/feature", methods=["GET", "POST"])
def strt():
    global drawing_points, imgCanvas
    
    print("Feature route accessed")  # Debug print
    
    # Initialize camera when page loads
    camera_ready = initialize_camera()
    print(f"Camera ready: {camera_ready}")  # Debug print
    
    # Handwritten CAPTCHA verification logic
    if request.method == "POST":
        action = request.form.get("action", "")
        
        if action == "set_mode":
            # Set recognition mode
            mode = request.form.get("mode", "off")
            session['recognition_mode'] = mode
            flash(f"Recognition mode set to: {mode.upper()}", "info")
            return redirect(url_for("HandTrackingModule.strt"))
        
        elif action == "verify_captcha":
            recognized_text = request.form.get("recognized_text", "")
            captcha_text = session.get("captcha_text", "")
            
            if recognized_text.upper() == captcha_text:
                flash("Handwritten CAPTCHA verified successfully!", "success")
                cleanup_camera()
                return redirect(url_for("home"))
            else:
                flash("Incorrect handwritten CAPTCHA. Please try again.", "danger")
                return redirect(url_for("HandTrackingModule.strt"))
    
    # For character recognition (handle case where model might not work)
    try:
        recognized_char = predict_character() if imgCanvas is not None else "?"
    except Exception as e:
        print(f"Recognition error: {e}")
        recognized_char = "?"
    
    # Get current recognition mode
    current_mode = session.get('recognition_mode', 'off')
    
    # Return the template for GET requests
    return render_template("feature.html", 
                          camera_ready=camera_ready,
                          recognized_char=recognized_char,
                          recognition_mode=current_mode)

@VirtualPainter.route("/clear_canvas")
def clear_canvas():
    global drawing_points, imgCanvas
    # Reset drawing data
    drawing_points = []
    if imgCanvas is not None: imgCanvas.fill(0)
    flash("Canvas cleared successfully!", "success")
    return redirect(url_for('HandTrackingModule.strt'))

@VirtualPainter.route("/reset_palm")  
def reset_palm():
    global detector
    if detector:
        detector.reset_palm_lock()
        flash("Palm detection reset. Please show your palm again.", "info")
    return redirect(url_for('HandTrackingModule.strt'))
    if imgCanvas is not None:
        imgCanvas[:] = 0
    drawing_points = []
    return redirect(url_for("HandTrackingModule.strt"))

@VirtualPainter.route("/save_drawing", methods=["POST"])
def save_drawing():
    global drawing_points
    # Process the saved drawing for recognition
    recognized_char = request.form.get("recognized_char", "")
    # In a real app, you would perform actual recognition here
    
    flash(f"Drawing saved and recognized as '{recognized_char}'", "success")
    return redirect(url_for("HandTrackingModule.strt"))

@VirtualPainter.route("/test_recognition", methods=["POST"])
def test_recognition():
    """Test route for recognition without hand tracking"""
    global PREDICT, imgCanvas, MODELS_AVAILABLE
    
    if not MODELS_AVAILABLE:
        flash("Models not available for recognition", "danger")
        return redirect(url_for("HandTrackingModule.strt"))
    
    action = request.form.get("action", "")
    
    if action == "test_letter":
        # Create a simple test canvas with letter 'A' pattern
        if imgCanvas is None:
            imgCanvas = np.zeros((720, 1280, 3), np.uint8)
        else:
            imgCanvas.fill(0)  # Clear canvas
            
        # Draw a simple 'A' pattern for testing
        cv2.line(imgCanvas, (200, 600), (400, 200), (255, 255, 255), 15)  # Left line
        cv2.line(imgCanvas, (400, 200), (600, 600), (255, 255, 255), 15)  # Right line  
        cv2.line(imgCanvas, (300, 400), (500, 400), (255, 255, 255), 15)  # Cross line
        
        # Set recognition mode and test
        PREDICT = "alpha"
        recognized_char = predict_character()
        
        flash(f"Test letter 'A' recognized as: '{recognized_char}'", "info")
        
    elif action == "test_digit":
        # Create a simple test canvas with digit '3' pattern
        if imgCanvas is None:
            imgCanvas = np.zeros((720, 1280, 3), np.uint8)
        else:
            imgCanvas.fill(0)  # Clear canvas
            
        # Draw a simple '3' pattern for testing
        cv2.arc(imgCanvas, (400, 300), 80, -90, 90, (255, 255, 255), 15)   # Top arc
        cv2.arc(imgCanvas, (400, 500), 80, -90, 90, (255, 255, 255), 15)   # Bottom arc
        
        # Set recognition mode and test
        PREDICT = "num"
        recognized_char = predict_character()
        
        flash(f"Test digit '3' recognized as: '{recognized_char}'", "info")
        
    elif action == "clear_test":
        if imgCanvas is not None:
            imgCanvas.fill(0)
        flash("Test canvas cleared", "info")
    
    return redirect(url_for("HandTrackingModule.strt"))


def predict_character():
    global label, PREDICT, imgCanvas, number_xcord, number_ycord, DISPLAYSURF
    global rect_min_x, rect_max_x, rect_min_y, rect_max_y

    if not MODELS_AVAILABLE or NumMODEL is None:
        print("Models not available for prediction")
        return

    if not number_xcord or not number_ycord:
        return

    try:
        rect_min_x, rect_max_x = max(min(number_xcord) - BOUNDRYINC, 0), min(max(number_xcord) + BOUNDRYINC, 1920)
        rect_min_y, rect_max_y = max(min(number_ycord) - BOUNDRYINC, 0), min(max(number_ycord) + BOUNDRYINC, 1080)

        if rect_max_x - rect_min_x > 0 and rect_max_y - rect_min_y > 0:
            crop_img = imgCanvas[rect_min_y:rect_max_y, rect_min_x:rect_max_x]
            
            # Pure OpenCV Preprocessing (Fixes Pygame Transposition Bug)
            image = cv2.resize(crop_img, (28, 28), interpolation=cv2.INTER_AREA)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            _, image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            image = image / 255.0
            
            input_img = image.reshape(1, 28, 28, 1)
            
            if len(EnsembleModels) > 1:
                votes = []
                for m in EnsembleModels:
                    pred = m.predict(input_img, verbose=0)
                    votes.append(np.argmax(pred))
                
                from collections import Counter
                vote_counts = Counter(votes)
                pred_class, vote_count = vote_counts.most_common(1)[0]
                max_prob = vote_count / len(EnsembleModels) # Confidence is agreement ratio
            else:
                predictions = NumMODEL.predict(input_img, verbose=0)
                max_prob = np.max(predictions)
                pred_class = np.argmax(predictions)
            
            if max_prob > 0.39: # Adjusted threshold for ensemble logic
                predicted_char = NumLABELS[pred_class]
                
                # Apply digit enhancements if available
                if DIGIT_CLASSIFIER_AVAILABLE:
                    if predicted_char in ['1', '7']:
                        predicted_char = distinguish_1_vs_7(crop_img, predicted_char)
                    elif predicted_char in ['6', '9']:
                        predicted_char = distinguish_6_vs_9(crop_img, predicted_char)
                    elif predicted_char in ['0', '6']:
                        predicted_char = distinguish_0_vs_6(crop_img, predicted_char)
                    elif predicted_char == '2':
                        predicted_char = distinguish_1_vs_2(crop_img, predicted_char)
                        
                    # Fix 8 vs 3 and false 8s
                    if predicted_char in ['3', '8']:
                        is_eight = is_potentially_digit_eight(crop_img)
                        if predicted_char == '8' and not is_eight:
                            # If it predicted 8 but lacks 8's features (two loops, symmetry), assume it's a 3
                            predicted_char = '3'
                        elif predicted_char == '3' and is_eight:
                            predicted_char = '8'
                
                label = predicted_char
                print(f"Predicted Digit: {label} (Conf: {max_prob:.2f})")
            else:
                label = ""

    except Exception as e:
        print(f"Prediction error: {e}")

def set_recognition_mode(mode):
    global PREDICT, modeValue, modeColor
    # Force 'num' always
    PREDICT = "num"
    modeValue = "NUM"
    modeColor = RED
    print(f"Mode hardcoded to: {PREDICT}")

def get_current_recognition():
    return {
        "mode": PREDICT,
        "actual_mode": PREDICT,
        "alphabet_mode": "auto"
    }

def trigger_recognition():
    predict_character()

def clear_canvas():
    global imgCanvas, number_xcord, number_ycord, label
    if imgCanvas is not None:
        if imgCanvas is not None: imgCanvas.fill(0)
    number_xcord = []
    number_ycord = []
    label = ""
    print("Canvas cleared")

def get_current_label():
    global label
    return label

def get_current_drawing_mode():
    global DRAWING_MODE
    return DRAWING_MODE

def set_drawing_mode(mode):
    global DRAWING_MODE
    if mode in ["draw", "erase"]:
        DRAWING_MODE = mode
        print(f"Drawing mode set to: {mode}")
