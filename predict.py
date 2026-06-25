import os
import cv2
import numpy as np
import tensorflow as tf
try:
    import mediapipe as mp
    has_mediapipe_solutions = hasattr(mp, "solutions")
except Exception:
    mp = None
    has_mediapipe_solutions = False

# Load trained model
MODEL_PATH = "gesture_model.h5"
if not os.path.exists(MODEL_PATH):
    print(f"Model file '{MODEL_PATH}' not found. Please run 'train.py' to create it or place the trained model in the project root.")
    raise SystemExit(1)

model = tf.keras.models.load_model(MODEL_PATH)

img_size = 64

# MediaPipe setup (optional)
if has_mediapipe_solutions:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1)
    mp_draw = mp.solutions.drawing_utils
else:
    hands = None
    mp_draw = None

cap = cv2.VideoCapture(0)

labels = [
    "palm", "l", "fist", "fist_moved", "thumb",
    "index", "ok", "palm_moved", "c", "down"
]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # If MediaPipe is available, try drawing landmarks for UX only.
    result = None
    if hands is not None:
        try:
            result = hands.process(rgb)
        except Exception:
            result = None

    if result and getattr(result, 'multi_hand_landmarks', None):
        for handLms in result.multi_hand_landmarks:
            try:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            except Exception:
                pass

    # SIMPLE APPROACH: crop whole frame (basic version)
    img = cv2.resize(frame, (img_size, img_size))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_id = np.argmax(prediction)
    gesture = labels[class_id]

    cv2.putText(frame, gesture, (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()