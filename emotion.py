import re
import streamlit as st
import pyttsx3
import cv2
from deepface import DeepFace
print("✅ DeepFace imported successfully!")
import numpy as np
from PIL import Image
import speech_recognition as sr




# -------------------- Text to Speech --------------------
def text_to_speech(response):
    engine = pyttsx3.init()
    engine.say(response)
    engine.runAndWait()


# -------------------- Mood Analysis from Text --------------------
def analyze_mood(user_input):
    user_input = user_input.lower()
    tokens = re.findall(r'\b\w+\b', user_input)

    happy_words = ['happy', 'joy', 'love', 'grateful', 'cheerful', 'excited', 'blessed', 'content', 'elated']
    sad_words = ['sad', 'unhappy', 'mourn', 'cry', 'tears', 'disappointed', 'hurt', 'lonely', 'despair', 'down']
    anxious_words = ['anxious', 'worried', 'concerned', 'nervous', 'stressed', 'overwhelmed', 'uneasy', 'fearful']
    surprised_words = ['surprised', 'shocked', 'amazed', 'astounded', 'wow', 'unexpected', 'unbelievable']
    angry_words = ['angry', 'mad', 'furious', 'irritated', 'enraged', 'frustrated', 'rage']

    counts = {
        'Happy': sum(1 for token in tokens if token in happy_words),
        'Sad': sum(1 for token in tokens if token in sad_words),
        'Anxious': sum(1 for token in tokens if token in anxious_words),
        'Surprised': sum(1 for token in tokens if token in surprised_words),
        'Angry': sum(1 for token in tokens if token in angry_words)
    }

    mood = max(counts, key=counts.get)
    if counts[mood] == 0:
        mood = 'Neutral'
    return mood


# -------------------- Analyze Uploaded Image --------------------
def analyze_uploaded_image(image):
    try:
        result = DeepFace.analyze(img_path=image, actions=['emotion'], enforce_detection=False)
        dominant_emotion = result[0]['dominant_emotion']
        st.write(f"Detected emotion: {dominant_emotion}")
        text_to_speech(f"The detected emotion is {dominant_emotion}.")
        return dominant_emotion
    except Exception as e:
        st.error(f"Error analyzing image: {e}")
        return "Error"


# -------------------- Convert to Black & White --------------------
def convert_to_black_and_white(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# -------------------- Analyze Image from Camera --------------------
def analyze_image_from_camera():
    cap = cv2.VideoCapture(0)
    st.write("Capturing one frame...")
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to capture image from webcam.")
        cap.release()
        return

    gray = convert_to_black_and_white(frame)
    rgb_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    try:
        result = DeepFace.analyze(img_path=rgb_frame, actions=['emotion'], enforce_detection=False)
        dominant_emotion = result[0]['dominant_emotion']

        st.image(Image.fromarray(gray), caption="Captured Black & White Image", use_container_width=True)
        st.write(f"Detected emotion: {dominant_emotion}")
        text_to_speech(f"The detected emotion is {dominant_emotion}.")
    except Exception as e:
        st.error(f"Error analyzing webcam image: {e}")
    finally:
        cap.release()


# -------------------- Main Streamlit App --------------------
def main():
    st.title("🎭 Your Emotional Assistant AI")

    selected_option = st.radio(
        "Choose input method:",
        ["Analyze Mood from Text", "Analyze Mood from Webcam", "Analyze Mood from Image Upload"]
    )

    if selected_option == "Analyze Mood from Text":
        user_input = st.text_area("Enter your feelings:", key="user_input", height=150)
        if st.button("Analyze"):
            if user_input:
                mood = analyze_mood(user_input)
                st.success(f"Mood from Text: {mood}")
                text_to_speech(mood)
            else:
                st.error("Please enter text for analysis.")

    elif selected_option == "Analyze Mood from Webcam":
        if st.button("Capture & Analyze"):
            analyze_image_from_camera()

    elif selected_option == "Analyze Mood from Image Upload":
        uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
        if uploaded_image is not None:
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            analyze_uploaded_image(np.array(image))


if __name__ == "__main__":
    main()