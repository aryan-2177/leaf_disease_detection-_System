

import os

import streamlit as st
import requests
from dotenv import load_dotenv
import html

from fusion_graph import build_fusion_graph

# Set Streamlit theme to light and wide mode
st.set_page_config(
    page_title="Leaf Disease Detection",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# Enhanced modern CSS
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #e3f2fd 0%, #f7f9fa 100%);
    }
    .result-card {
        background: rgba(255,255,255,0.95);
        border-radius: 18px;
        box-shadow: 0 4px 24px rgba(44,62,80,0.10);
        padding: 2.5em 2em;
        margin-top: 1.5em;
        margin-bottom: 1.5em;
        transition: box-shadow 0.3s;
    }
    .result-card:hover {
        box-shadow: 0 8px 32px rgba(44,62,80,0.18);
    }
    .disease-title {
        color: #1b5e20;
        font-size: 2.2em;
        font-weight: 700;
        margin-bottom: 0.5em;
        letter-spacing: 1px;
        text-shadow: 0 2px 8px #e0e0e0;
    }
    .section-title {
        color: #1976d2;
        font-size: 1.25em;
        margin-top: 1.2em;
        margin-bottom: 0.5em;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .timestamp {
        color: #616161;
        font-size: 0.95em;
        margin-top: 1.2em;
        text-align: right;
    }
    .info-badge {
        display: inline-block;
        background: #e3f2fd;
        color: #1976d2;
        border-radius: 8px;
        padding: 0.3em 0.8em;
        font-size: 1em;
        margin-right: 0.5em;
        margin-bottom: 0.3em;
    }
    .symptom-list, .cause-list, .treatment-list {
        margin-left: 1em;
        margin-bottom: 0.5em;
    }
    </style>
""", unsafe_allow_html=True)


st.markdown("""
    <div style='text-align: center; margin-top: 1em;'>
        <span style='font-size:2.5em;'>🌿</span>
        <h1 style='color: #1565c0; margin-bottom:0;'>Leaf Disease Detection</h1>
        <p style='color: #616161; font-size:1.15em;'>Upload a leaf image to detect diseases and get recommendations.</p>
    </div>
""", unsafe_allow_html=True)



load_dotenv()

# Default to the hosted API, but allow overriding for local development.
# Example: set API_URL=http://127.0.0.1:8000
api_url = os.environ.get("API_URL", "http://leaf-diseases-detect.vercel.app")

col1, col2 = st.columns([1, 2])
with col1:
    uploaded_file = st.file_uploader(
        "Upload Leaf Image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Preview")

with col2:
    if uploaded_file is not None:
        if st.button("🔍 Detect Disease", use_container_width=True):
            with st.spinner("Analyzing image and contacting API..."):
                try:
                    files = {
                        "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    response = requests.post(
                        f"{api_url}/disease-detection-file", files=files)
                    if response.status_code == 200:
                        result = response.json()

                        # Check if it's an invalid image
                        if result.get("disease_type") == "invalid_image":
                            symptoms = result.get("symptoms", []) or []
                            treatment = result.get("treatment", []) or []

                            issue_html = ""
                            if symptoms:
                                issue_items = "".join(
                                    f"<li>{html.escape(str(s))}</li>" for s in symptoms
                                )
                                issue_html = (
                                    "<div class='section-title'>Issue</div>"
                                    f"<ul class='symptom-list'>{issue_items}</ul>"
                                )

                            treatment_html = ""
                            if treatment:
                                treat_items = "".join(
                                    f"<li>{html.escape(str(t))}</li>" for t in treatment
                                )
                                treatment_html = (
                                    "<div class='section-title'>What to do</div>"
                                    f"<ul class='treatment-list'>{treat_items}</ul>"
                                )

                            card = f"""
                                <div class='result-card'>
                                    <div class='disease-title'>⚠️ Invalid Image</div>
                                    <div style='color: #ff5722; font-size: 1.1em; margin-bottom: 1em;'>
                                        Please upload a clear image of a plant leaf for accurate disease detection.
                                    </div>
                                    {issue_html}
                                    {treatment_html}
                                </div>
                            """
                            st.markdown(card, unsafe_allow_html=True)

                        elif result.get("disease_detected"):
                            disease_name = (result.get("disease_name") or "").strip()
                            if not disease_name:
                                dtype = (result.get("disease_type") or "").strip()
                                disease_name = dtype.title() if dtype else "Disease Detected"

                            dtype = html.escape(str(result.get("disease_type", "N/A")))
                            severity = html.escape(str(result.get("severity", "N/A")))
                            confidence = html.escape(str(result.get("confidence", "N/A")))
                            ts = html.escape(str(result.get("analysis_timestamp", "N/A")))

                            symptoms = result.get("symptoms", []) or []
                            causes = result.get("possible_causes", []) or []
                            treatment = result.get("treatment", []) or []

                            symptom_items = "".join(
                                f"<li>{html.escape(str(s))}</li>" for s in symptoms
                            ) or "<li>N/A</li>"
                            cause_items = "".join(
                                f"<li>{html.escape(str(c))}</li>" for c in causes
                            ) or "<li>N/A</li>"
                            treat_items = "".join(
                                f"<li>{html.escape(str(t))}</li>" for t in treatment
                            ) or "<li>N/A</li>"

                            card = f"""
                                <div class='result-card'>
                                    <div class='disease-title'>🦠 {html.escape(disease_name)}</div>
                                    <span class='info-badge'>Type: {dtype}</span>
                                    <span class='info-badge'>Severity: {severity}</span>
                                    <span class='info-badge'>Confidence: {confidence}%</span>
                                    <div class='section-title'>Symptoms</div>
                                    <ul class='symptom-list'>{symptom_items}</ul>
                                    <div class='section-title'>Possible Causes</div>
                                    <ul class='cause-list'>{cause_items}</ul>
                                    <div class='section-title'>Treatment</div>
                                    <ul class='treatment-list'>{treat_items}</ul>
                                    <div class='timestamp'>🕒 {ts}</div>
                                </div>
                            """
                            st.markdown(card, unsafe_allow_html=True)

                            # Fusion graph (presentation-friendly)
                            try:
                                st.markdown("### Fusion graph (disease → symptoms/causes/treatment)")
                                fig = build_fusion_graph(result)
                                st.pyplot(fig, clear_figure=True, use_container_width=True)
                            except Exception as e:
                                st.info(f"Fusion graph unavailable: {e}")
                        else:
                            # Healthy leaf case
                            status = html.escape(str(result.get("disease_type", "healthy")))
                            confidence = html.escape(str(result.get("confidence", "N/A")))
                            ts = html.escape(str(result.get("analysis_timestamp", "N/A")))
                            card = f"""
                                <div class='result-card'>
                                    <div class='disease-title'>✅ Healthy Leaf</div>
                                    <div style='color: #4caf50; font-size: 1.1em; margin-bottom: 1em;'>
                                        No disease detected in this leaf. The plant appears to be healthy!
                                    </div>
                                    <span class='info-badge'>Status: {status}</span>
                                    <span class='info-badge'>Confidence: {confidence}%</span>
                                    <div class='timestamp'>🕒 {ts}</div>
                                </div>
                            """
                            st.markdown(card, unsafe_allow_html=True)

                            try:
                                st.markdown("### Fusion graph (healthy output)")
                                fig = build_fusion_graph(result)
                                st.pyplot(fig, clear_figure=True, use_container_width=True)
                            except Exception:
                                pass
                    else:
                        st.error(f"API Error: {response.status_code}")
                        st.write(response.text)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
