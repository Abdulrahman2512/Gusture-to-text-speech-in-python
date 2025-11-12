import cv2
import numpy as np
import tensorflow as tf
from gtts import gTTS
import pygame
import os
import time
import mediapipe as mp

# -------------------- MODEL LOAD --------------------
MODEL_PATH = "asl_model.h5"
if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found! Place 'asl_model.h5' in the same folder.")
    exit()

model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# -------------------- SETTINGS --------------------
CONF_THRESHOLD = 0.95
STABLE_FRAMES = 5
FRAME_SKIP = 3

current_gesture = ""
stable_count = 0
frame_count = 0
last_prediction = ""
last_time = time.time()
spoken_cache = set()
current_word = ""  # stores accumulated letters

# Map class index → Alphabet (ASL MNIST skips J and Z)
gesture_to_text = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E",
    5: "F", 6: "G", 7: "H", 8: "I", 9: "K",
    10: "L", 11: "M", 12: "N", 13: "O", 14: "P",
    15: "Q", 16: "R", 17: "S", 18: "T", 19: "U",
    20: "V", 21: "W", 22: "X", 23: "Y"
}

# -------------------- AUDIO SETUP --------------------
pygame.mixer.init()

def speak_text(text, filename="temp.mp3"):
    """Speak text using gTTS with caching to prevent repeats."""
    if not text.strip() or text in spoken_cache:
        return
    spoken_cache.add(text)
    tts = gTTS(text=text, lang="en")
    tts.save(filename)
    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        time.sleep(0.1)
    pygame.mixer.music.unload()
    if os.path.exists(filename):
        os.remove(filename)

# -------------------- MEDIAPIPE INIT --------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# -------------------- CAMERA START --------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot access camera. Please check your webcam.")
    exit()

print("🎥 Starting real-time ASL gesture recognition. Press 'q' to quit, 'c' to clear the word.")

# -------------------- MAIN LOOP --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    live_letter = ""  # current frame's detected letter

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            # Draw hand landmarks
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape
            x_min = int(min([lm.x for lm in handLms.landmark]) * w) - 20
            x_max = int(max([lm.x for lm in handLms.landmark]) * w) + 20
            y_min = int(min([lm.y for lm in handLms.landmark]) * h) - 20
            y_max = int(max([lm.y for lm in handLms.landmark]) * h) + 20
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(w, x_max), min(h, y_max)

            # Draw bounding box around hand
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            # Crop hand region for model
            hand_img = gray[y_min:y_max, x_min:x_max]
            if hand_img.size == 0:
                continue

            # Skip frames to reduce lag
            if frame_count % FRAME_SKIP != 0:
                continue

            # -------------------- MODEL INFERENCE --------------------
            resized = cv2.resize(hand_img, (28, 28)).reshape(1, 28, 28, 1) / 255.0
            prediction = model.predict(resized, verbose=0)
            label_index = np.argmax(prediction)
            confidence = np.max(prediction)

            if confidence > CONF_THRESHOLD and label_index in gesture_to_text:
                live_letter = gesture_to_text[label_index]

                # Stability check
                if live_letter == current_gesture:
                    stable_count += 1
                else:
                    current_gesture = live_letter
                    stable_count = 1

                if stable_count >= STABLE_FRAMES:
                    # Append to word if different from last prediction
                    if live_letter != last_prediction:
                        current_word += live_letter
                        last_prediction = live_letter
                        last_time = time.time()
                        speak_text(live_letter)
            else:
                current_gesture = ""
                stable_count = 0

    # -------------------- DISPLAY --------------------
    # Live letter (current gesture) bigger top-left
    if live_letter:
        cv2.putText(frame, f"Sign: {live_letter}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 5)

    # Accumulated word at top-center
    cv2.putText(frame, f"Word: {current_word}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow("ASL Gesture Recognition", frame)

    # -------------------- KEY CONTROLS --------------------
    key = cv2.waitKey(5) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        current_word = ""
        print("📝 Word cleared.")

# -------------------- CLEANUP --------------------
cap.release()
cv2.destroyAllWindows()
hands.close()
print("👋 Session ended successfully.")
