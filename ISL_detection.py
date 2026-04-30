import cv2
import mediapipe as mp
import copy
import itertools
from tensorflow import keras
import numpy as np
import string
import time
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import pyttsx3  # Text-to-speech library

# Load the saved model from file
model = keras.models.load_model("model.h5")

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

alphabet = ['1', '2', '3', '4', '5', '6', '7', '8', '9'] + list(string.ascii_uppercase)
current_sentence = ""
last_detected_letter = None
last_detection_time = 0
debounce_time = 1.5  # seconds

# Initialize Text-to-Speech Engine
engine = pyttsx3.init()

# Functions
def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])
    return landmark_point

def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        temp_landmark_list[index][0] -= base_x
        temp_landmark_list[index][1] -= base_y
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
    max_value = max(map(abs, temp_landmark_list))
    temp_landmark_list = [n / max_value for n in temp_landmark_list]
    return temp_landmark_list

# For webcam input
cap = cv2.VideoCapture(0)

# Create Tkinter window
root = tk.Tk()
root.title("Indian Sign Language Detector")
root.configure(bg='#2E2E2E')

# Set up the style
style = ttk.Style()
style.theme_use('clam')

# Dark Theme Colors
bg_color = '#2E2E2E'
fg_color = '#FFFFFF'
highlight_color = '#4CAF50'
button_color = '#FF6347'
text_box_color = '#333333'

# Create a frame for the webcam feed and the image
main_frame = tk.Frame(root, bg=bg_color)
main_frame.pack(pady=(10, 0))

# Create a canvas for displaying webcam feed
video_canvas = tk.Canvas(main_frame, width=640, height=480, bg=bg_color)
video_canvas.pack(side=tk.LEFT)

# Load and resize the specified image
image_path = r"C:\Users\mukes\Downloads\Indian-Sign-Language-Detection-main\Indian-Sign-Language-Detection-main\images\allGestures.png"
gesture_image = Image.open(image_path).resize((640, 480))
gesture_imgTk = ImageTk.PhotoImage(gesture_image)

# Create a label to display the gesture image
image_label = tk.Label(main_frame, image=gesture_imgTk, bg=bg_color)
image_label.pack(side=tk.RIGHT)

# Create a frame for the controls
control_frame = tk.Frame(root, bg=bg_color)
control_frame.pack(pady=(10, 0))

# Labels
letter_label = tk.Label(control_frame, text="Detected Letter:", font=("Helvetica", 16), bg=bg_color, fg=fg_color)
letter_label.grid(row=0, column=0, padx=5, pady=5)

letter_box = tk.Text(control_frame, height=1, width=10, font=("Helvetica", 24), bg=text_box_color, fg=fg_color, bd=2, relief='groove', padx=5, pady=5)
letter_box.grid(row=0, column=1, padx=5, pady=5)

sentence_label = tk.Label(control_frame, text="Current Sentence:", font=("Helvetica", 16), bg=bg_color, fg=fg_color)
sentence_label.grid(row=1, column=0, padx=5, pady=5)

sentence_box = tk.Text(control_frame, height=1, width=30, font=("Helvetica", 24), bg=text_box_color, fg=fg_color, bd=2, relief='groove', padx=5, pady=5)
sentence_box.grid(row=1, column=1, padx=5, pady=5)

# Speak button
def speak_sentence():
    engine.say(current_sentence)
    engine.runAndWait()

speak_button = tk.Button(control_frame, text="Speak", command=speak_sentence, bg=highlight_color, fg=fg_color, font=("Helvetica", 14))
speak_button.grid(row=2, column=0, columnspan=2, pady=(10, 0))

# Clear sentence function
def clear_sentence(event=None):
    global current_sentence
    current_sentence = ""
    sentence_box.delete(1.0, tk.END)

clear_button = tk.Button(control_frame, text="Clear", command=clear_sentence, bg=button_color, fg=fg_color, font=("Helvetica", 14))
clear_button.grid(row=3, column=0, columnspan=2, pady=(10, 0))

# Initialize MediaPipe Hands
hands = mp_hands.Hands(
    model_complexity=0,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def update_frame():
    global last_detected_letter, current_sentence, last_detection_time
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        return

    image = cv2.flip(image, 1)  # Flip the image horizontally
    image.flags.writeable = False
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    debug_image = copy.deepcopy(image)

    box_color = (0, 255, 0) if last_detected_letter else (0, 0, 255)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmark_list = calc_landmark_list(debug_image, hand_landmarks)
            pre_processed_landmark_list = pre_process_landmark(landmark_list)

            # Draw bounding box around hand
            x_min = min([pt[0] for pt in landmark_list])
            x_max = max([pt[0] for pt in landmark_list])
            y_min = min([pt[1] for pt in landmark_list])
            y_max = max([pt[1] for pt in landmark_list])
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), box_color, 2)

            # Draw hand landmarks
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Prepare data for prediction
            df = np.array(pre_processed_landmark_list).reshape(1, -1)

            # Predict sign language gesture
            predictions = model.predict(df, verbose=0)
            confidence = np.max(predictions)
            if confidence > 0.7:  # Confidence threshold
                predicted_class = np.argmax(predictions, axis=1)[0]
                detected_letter = alphabet[predicted_class]

                current_time = time.time()
                if detected_letter != last_detected_letter and (current_time - last_detection_time) > debounce_time:
                    last_detected_letter = detected_letter
                    last_detection_time = current_time
                    print("Detected letter:", detected_letter)

                # Update letter box
                letter_box.delete(1.0, tk.END)
                letter_box.insert(tk.END, last_detected_letter if last_detected_letter else "")

    # Update sentence box
    sentence_box.delete(1.0, tk.END)
    sentence_box.insert(tk.END, current_sentence)

    # Convert the image to PhotoImage format and display it
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(image)
    imgTk = ImageTk.PhotoImage(image=img)
    video_canvas.create_image(0, 0, anchor=tk.NW, image=imgTk)
    video_canvas.imgTk = imgTk  # Keep a reference to avoid garbage collection

    root.after(10, update_frame)  # Call update_frame again after 10 ms

def append_to_sentence(event):
    global current_sentence, last_detected_letter
    if last_detected_letter:  # Only append if there's a detected letter
        current_sentence += last_detected_letter
        print("Current sentence:", current_sentence)
        last_detected_letter = None  # Clear the last detected letter to wait for the next detection
        # Update sentence box
        sentence_box.delete(1.0, tk.END)
        sentence_box.insert(tk.END, current_sentence)

# Bind the Enter key to the append function
root.bind('<Return>', append_to_sentence)
root.bind('<c>', clear_sentence)  # Bind the 'c' key to clear the sentence

# Start capturing the webcam
update_frame()
root.mainloop()

# Release resources
cap.release()
cv2.destroyAllWindows()
