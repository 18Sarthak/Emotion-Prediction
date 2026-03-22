import streamlit as st
import pandas as pd
import pickle

with open("emotion_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Emotion AI", layout="centered")

st.title(" Emotion Prediction AI")
st.markdown("Analyze your journal and detect emotional state")


journal_text = st.text_area(" Write your journal", height=150)

col1, col2 = st.columns(2)

with col1:
    ambience_type = st.selectbox(" Ambience", ["forest", "ocean", "rain", "mountain", "cafe"])
    duration_min = st.number_input(" Duration (minutes)", 1, 60, 10)
    sleep_hours = st.number_input(" Sleep hours", 0.0, 12.0, 7.0)

with col2:
    energy_level = st.slider("Energy Level", 1, 5, 3)
    stress_level = st.slider(" Stress Level", 1, 5, 3)
    time_of_day = st.selectbox(" Time of Day", ["morning", "afternoon", "evening", "night"])

previous_day_mood = st.selectbox(" Previous Mood", ["calm", "mixed", "overwhelmed", "neutral"])
reflection_quality = st.selectbox(" Reflection Quality", ["clear", "vague", "conflicted"])


if st.button(" Predict Emotion"):

    if journal_text.strip() == "":
        st.warning("Please enter your journal text")
    else:
        input_data = pd.DataFrame([{
            "journal_text": journal_text,
            "ambience_type": ambience_type,
            "duration_min": duration_min,
            "sleep_hours": sleep_hours,
            "energy_level": energy_level,
            "stress_level": stress_level,
            "time_of_day": time_of_day,
            "previous_day_mood": previous_day_mood,
            "reflection_quality": reflection_quality
        }])

        prediction = model.predict(input_data)[0]
        probs = model.predict_proba(input_data)[0]

        st.success(f"Predicted Emotion: **{prediction.upper()}**")

        st.subheader(" Confidence Scores")

        prob_df = pd.DataFrame({
            "Emotion": model.classes_,
            "Confidence": probs
        }).sort_values(by="Confidence", ascending=False)

        st.bar_chart(prob_df.set_index("Emotion"))

        if prediction == "overwhelmed":
            st.error(" You seem overwhelmed. Try taking a short break or breathing exercise.")
        elif prediction == "calm":
            st.info(" You are calm. Keep maintaining this balance!")
        elif prediction == "restless":
            st.warning(" You seem restless. Maybe take a walk or relax your mind.")
        elif prediction == "focused":
            st.success(" You are focused. Great productivity state!")
        else:
            st.write(" Mixed emotions detected. Try journaling more to clarify your thoughts.")