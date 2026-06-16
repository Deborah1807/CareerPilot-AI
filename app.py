import streamlit as st
from pypdf import PdfReader
from google import genai
import re
import time

# --- Configuration ---
# Ensure .streamlit/secrets.toml exists with GEMINI_API_KEY = "..."
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    st.error("Please configure GEMINI_API_KEY in .streamlit/secrets.toml")
    st.stop()


# --- Caching Function ---
# Note: We do not cache the 'client' object directly,
# we pass the text and key to ensure unique results per JD.
@st.cache_data(show_spinner=False)
def get_analysis(jd_text, api_key):
    client = genai.Client(api_key=api_key)
    prompt = f"""
    You are a senior engineering manager at a top product company.
    Analyze the following Job Description and create a complete interview preparation report in markdown:

    # Role Summary
    Explain what the company is looking for.

    # Required Skills
    Categorize into: Programming Languages, DSA, OOP, Databases, Cloud, AI/ML.

    # Most Important Topics
    Rank top 10 topics (high to low priority).

    # Interview Questions
    5 Easy, 5 Medium, 3 Hard.

    # Project Recommendations
    3 projects buildable in one week.

    # 7-Day Study Plan
    Realistic roadmap.

    # Resume Improvements
    Stronger additions for this role.

    Job Description:
    {jd_text}
    """
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    return response.text


# --- UI Layout ---
st.title("AI Placement Assistant")
uploaded_file = st.file_uploader("Upload a Job Description PDF", type=["pdf"])

if uploaded_file:
    # Text Extraction
    reader = PdfReader(uploaded_file)
    text = " ".join([page.extract_text() for page in reader.pages if page.extract_text()])
    text = re.sub(r'\s+', ' ', text).strip()

    st.subheader("Extracted JD Preview")
    st.text_area("JD Content", text, height=200)

    if st.button("Analyze JD"):
        with st.spinner("Analyzing JD..."):
            try:
                # Get result (cached if this exact text was processed before)
                report = get_analysis(text, api_key)
                st.markdown(report)
            except Exception as e:
                if "429" in str(e):
                    st.warning("Rate limit hit. The API is busy. Please wait a minute and try again.")
                else:
                    st.error(f"Error: {e}")
