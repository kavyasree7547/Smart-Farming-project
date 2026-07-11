"""
app.py
-------
Streamlit frontend for the Smart Farming: Crop & Fertilizer Recommendation
System. Loads the trained model bundle (crop_model.pkl) and lets users
enter soil/climate readings to get a recommended crop AND fertilizer.

Run locally:
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "crop_model.pkl"

# ----------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Farming: Crop & Fertilizer Recommendation",
    page_icon="🌾",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model_bundle(path: str):
    """Securely load the trained model bundle from disk."""
    if not os.path.exists(path):
        return None, f"Model file '{path}' not found. Please run train_model.py first."

    try:
        bundle = joblib.load(path)
        required_keys = {"model", "crop_encoder", "fertilizer_encoder", "fertilizer_lookup", "feature_columns"}
        if not required_keys.issubset(bundle.keys()):
            return None, "Model file is corrupted or incompatible (missing expected keys)."
        return bundle, None
    except Exception as exc:  # noqa: BLE001 - surface any load error to the user
        return None, f"Failed to load model file: {exc}"


model_bundle, load_error = load_model_bundle(MODEL_PATH)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("🌾 Smart Farming: Crop & Fertilizer Recommendation")
st.markdown(
    "Enter your soil nutrient levels and local climate conditions below, "
    "and the model will recommend the most suitable crop **and** fertilizer."
)
st.divider()

if load_error:
    st.error(f"⚠️ {load_error}")
    st.info(
        "To fix this: run `python train_model.py` in this project folder to "
        "generate `crop_model.pkl`, then restart the app."
    )
    st.stop()

model = model_bundle["model"]
crop_encoder = model_bundle["crop_encoder"]
fertilizer_encoder = model_bundle["fertilizer_encoder"]
fertilizer_lookup = model_bundle["fertilizer_lookup"]
feature_columns = model_bundle["feature_columns"]
model_accuracy = model_bundle.get("accuracy")

# ----------------------------------------------------------------------
# Sidebar info
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This app uses a **Random Forest Classifier** trained on soil "
        "and climate data to recommend the best crop to grow, along with "
        "the fertilizer most commonly paired with it."
    )
    if model_accuracy is not None:
        st.metric("Model Test Accuracy", f"{model_accuracy * 100:.1f}%")
    st.markdown("**Supported crops:**")
    for crop in sorted(crop_encoder.classes_):
        st.markdown(f"- {crop}")
    st.divider()
    st.caption("Built with Streamlit + scikit-learn")

# ----------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------
st.subheader("🧪 Soil & Climate Inputs")

col1, col2 = st.columns(2)

with col1:
    nitrogen = st.number_input(
        "Nitrogen (N) — kg/ha", min_value=0.0, max_value=160.0, value=73.0, step=1.0,
        help="Typical range: 20–120 kg/ha",
    )
    phosphorus = st.number_input(
        "Phosphorus (P) — kg/ha", min_value=0.0, max_value=100.0, value=44.0, step=1.0,
        help="Typical range: 20–70 kg/ha",
    )
    potassium = st.number_input(
        "Potassium (K) — kg/ha", min_value=0.0, max_value=100.0, value=45.0, step=1.0,
        help="Typical range: 15–75 kg/ha",
    )
    ph = st.slider(
        "Soil pH", min_value=3.5, max_value=9.5, value=6.7, step=0.1,
        help="Neutral soil is around 6.5–7.0",
    )

with col2:
    temperature = st.slider(
        "Temperature (°C)", min_value=0.0, max_value=50.0, value=26.0, step=0.1,
    )
    humidity = st.slider(
        "Humidity (%)", min_value=0.0, max_value=100.0, value=60.0, step=0.5,
    )
    rainfall = st.number_input(
        "Rainfall (mm)", min_value=0.0, max_value=400.0, value=173.0, step=1.0,
        help="Typical range: 50–300 mm",
    )

st.divider()

# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
predict_clicked = st.button("🌱 Predict Recommended Crop & Fertilizer", type="primary", use_container_width=True)

if predict_clicked:
    try:
        input_dict = {
            "Nitrogen": nitrogen,
            "Phosphorus": phosphorus,
            "Potassium": potassium,
            "Temperature": temperature,
            "Humidity": humidity,
            "pH": ph,
            "Rainfall": rainfall,
        }

        missing_fields = [
            k for k, v in input_dict.items() if v is None or (isinstance(v, float) and np.isnan(v))
        ]
        if missing_fields:
            st.warning(f"⚠️ Please provide valid values for: {', '.join(missing_fields)}")
        else:
            input_df = pd.DataFrame([input_dict], columns=feature_columns)

            crop_pred_encoded = model.predict(input_df)[0]
            predicted_crop = crop_encoder.inverse_transform([crop_pred_encoded])[0]

            # Look up the fertilizer most commonly paired with this crop
            fertilizer_encoded = fertilizer_lookup.get(crop_pred_encoded)
            predicted_fertilizer = fertilizer_encoder.inverse_transform([fertilizer_encoded])[0]

            probabilities = model.predict_proba(input_df)[0]
            confidence = float(np.max(probabilities)) * 100

            st.success(f"✅ Recommended Crop: **{predicted_crop}**")
            st.info(f"🧴 Recommended Fertilizer: **{predicted_fertilizer}**")
            st.metric("Model Confidence", f"{confidence:.1f}%")

            with st.expander("See probability breakdown for all crops"):
                prob_df = pd.DataFrame(
                    {
                        "Crop": crop_encoder.classes_,
                        "Probability (%)": (probabilities * 100).round(2),
                    }
                ).sort_values("Probability (%)", ascending=False).reset_index(drop=True)
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

    except Exception as exc:  # noqa: BLE001 - show any unexpected error to the user gracefully
        st.error(f"❌ Something went wrong while making the prediction: {exc}")
        st.info("Please double-check your inputs and try again.")

st.divider()
st.caption(
    "Note: Recommendations are based on historical data patterns and should be "
    "combined with local agronomic expertise before making planting decisions."
)
