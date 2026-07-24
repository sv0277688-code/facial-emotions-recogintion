import streamlit as st
from deepface import DeepFace
from PIL import Image
import numpy as np
import cv2
import plotly.express as px
from datetime import datetime
import pandas as pd

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Facial Emotion Analytics",
    page_icon="🧠",
    layout="wide"
)

# -------------------------------------------------
# Session History
# -------------------------------------------------

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

# -------------------------------------------------
# Title
# -------------------------------------------------

st.title("🧠 Facial Emotion Recognition")

st.write(
    "Upload a facial image and the AI model will analyze the "
    "facial expression and predict the dominant emotion."
)

st.divider()

# -------------------------------------------------
# Image Upload
# -------------------------------------------------

# Choose image input method
input_method = st.radio(
    "Choose how you want to provide an image:",
    ["Upload Image", "Use Camera"],
    horizontal=True
)

uploaded_file = None

if input_method == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )
else:
    uploaded_file = st.camera_input(
        "Take a photo"
    )

if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    # Display original image
    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Image selected for emotion analysis",
        width=450
    )

    # Convert PIL image to OpenCV format
    image_array = np.array(image)

    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    # Analyze Button
    if st.button(
        "🔍 Analyze Emotion",
        type="primary"
    ):

        with st.spinner(
            "Analyzing facial expression..."
        ):

            try:

                # DeepFace emotion analysis
                result = DeepFace.analyze(
                    img_path=image_bgr,
                    actions=["emotion"],
                    enforce_detection=True
                )

                # Get first detected face
                analysis = result[0]

                dominant_emotion = (
                    analysis["dominant_emotion"]
                )

                emotions = analysis["emotion"]

                confidence = emotions[
                    dominant_emotion
                ]

                                # Save analysis to session history
                st.session_state.analysis_history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Dominant Emotion": dominant_emotion.capitalize(),
                    "Confidence": round(confidence, 2)
                })

                # ---------------------------------
                # Results
                # ---------------------------------

                st.success(
                    "Emotion analysis completed."
                )

                st.subheader(
                    "Analysis Result"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Dominant Emotion",
                        dominant_emotion.capitalize()
                    )

                with col2:

                    st.metric(
                        "Confidence",
                        f"{confidence:.2f}%"
                    )

                # ---------------------------------
                # Emotion Scores
                # ---------------------------------

                st.subheader(
                    "Emotion Confidence Scores"
                )

                # Sort emotions highest to lowest
                sorted_emotions = sorted(
                    emotions.items(),
                    key=lambda item: item[1],
                    reverse=True
                )

                                # Interactive emotion confidence chart
                chart_data = {
                    "Emotion": [item[0].capitalize() for item in sorted_emotions],
                    "Confidence": [item[1] for item in sorted_emotions]
                }

                fig = px.bar(
                    chart_data,
                    x="Emotion",
                    y="Confidence",
                    title="Emotion Confidence Distribution",
                    labels={"Confidence": "Confidence (%)"}
                )

                fig.update_layout(
                    yaxis_range=[0, 100]
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                for emotion, score in sorted_emotions:

                    st.write(
                        f"**{emotion.capitalize()}** "
                        f"— {score:.2f}%"
                    )

                    st.progress(
                        min(
                            max(score / 100, 0.0),
                            1.0
                        )
                    )

            except Exception as error:

                st.error(
                    "No clear face could be detected "
                    "in this image."
                )

                with st.expander(
                    "Technical details"
                ):

                    st.write(str(error))

else:

    st.info(
        "Upload a JPG, JPEG, or PNG image "
        "to begin emotion analysis."
    )

    # -------------------------------------------------
# Analysis History
# -------------------------------------------------

if st.session_state.analysis_history:

    st.divider()

    st.subheader("📊 Session Analysis History")

    history_df = pd.DataFrame(
        st.session_state.analysis_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

        # Convert analysis history to CSV
    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Analysis History as CSV",
        data=csv_data,
        file_name="emotion_analysis_history.csv",
        mime="text/csv"
    )