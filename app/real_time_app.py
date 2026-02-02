import cv2
import numpy as np
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model("../models/emotion_model.h5")

# Emotion labels (must match your training folders EXACTLY)
# Folder names should be: angry, disgust, fear, happy, neutral, sad, surprise
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

print("✅ Webcam started.")
print("👉 Press 'Q' in the video window to quit.")
print("👉 Watch the terminal to see emotion probabilities.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read from webcam.")
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # Crop face region
            face_img = gray[y:y + h, x:x + w]

            # Ignore tiny faces (can cause errors)
            if face_img.size == 0:
                continue

            # Preprocess face
            face_img = cv2.resize(face_img, (48, 48))
            face_img = face_img.reshape(1, 48, 48, 1) / 255.0

            # Predict emotion
            prediction = model.predict(face_img, verbose=0)[0]  # shape (7,)
            top_index = int(np.argmax(prediction))
            top_prob = float(prediction[top_index])
            emotion = emotion_labels[top_index]

            # Debug: print probabilities in terminal
            probs_dict = {label: float(f"{prob:.3f}") for label, prob in zip(emotion_labels, prediction)}
            print("Probabilities:", probs_dict)

            # Simple rule: if 'neutral' but not very confident, choose 2nd best
            if emotion == 'neutral' and top_prob < 0.60:
                sorted_indices = np.argsort(prediction)
                second_index = int(sorted_indices[-2])
                emotion = emotion_labels[second_index]

            # Draw bounding box & label on frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                emotion,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        # Show video
        cv2.imshow("Facial Emotion Recognition", frame)

        # Quit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("🛑 'Q' pressed. Exiting.")
            break

except KeyboardInterrupt:
    print("\n🛑 Program stopped by user with Ctrl + C.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Webcam released and windows closed.")
