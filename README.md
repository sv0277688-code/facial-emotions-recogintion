# Facial Emotion Recognition & Analytics

## Live Demo

Try the deployed application here:

https://facial-emotion-recognition-awadhdhzx7sathdappgskty.streamlit.app/



A deep-learning-based Facial Emotion Recognition web application that detects human facial expressions from uploaded images or camera captures and predicts the dominant emotion along with confidence scores.

The application uses a pretrained DeepFace emotion recognition model and provides an interactive Streamlit interface for emotion analysis, visualization, session tracking, and CSV export.

## Project Overview

Facial expressions are an important form of non-verbal communication. This project uses computer vision and deep learning techniques to analyze facial expressions and classify them into different emotional categories.

Users can either upload an image or capture a photo using their device camera. The system detects the face, analyzes the facial expression, and returns the predicted dominant emotion together with confidence scores for all supported emotion classes.

## Features

- Facial emotion recognition using DeepFace
- Image upload support
- Camera-based image capture
- Automatic face detection
- Dominant emotion prediction
- Confidence percentage for predicted emotions
- Analysis across seven emotion categories
- Interactive Plotly confidence visualization
- Session-based analysis history
- Timestamped prediction records
- CSV export of analysis history
- Interactive Streamlit web interface

## Emotion Classes

The model analyzes seven facial emotion categories:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

## Technology Stack

- Python 3.11
- Streamlit
- DeepFace
- TensorFlow
- OpenCV
- NumPy
- Pandas
- Plotly
- Pillow

## System Workflow

The application follows this processing pipeline:

1. The user uploads an image or captures a photo using the camera.
2. The image is loaded and converted into a format suitable for computer vision processing.
3. DeepFace detects and processes the facial region.
4. The pretrained emotion recognition model analyzes the facial expression.
5. Confidence scores are generated for seven emotion classes.
6. The emotion with the highest confidence is selected as the dominant emotion.
7. Results are displayed through metrics, progress indicators, and an interactive chart.
8. Successful analyses are stored in the current session history.
9. The session results can be exported as a CSV file.

## Project Structure

```text
facial-emotion-recognition/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore