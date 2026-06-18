import streamlit as st
import fitz  # PyMuPDF
from groq import Groq
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variable
api_key = os.getenv("GROQ_API_KEY")

# Initialize Groq client only if the key exists
client = Groq(api_key=api_key) if api_key else None

def extract_text_from_pdf(uploaded_file):
    """Extracts raw text from an uploaded PDF file."""
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def analyze_resume_with_groq(resume_text, job_description):
    """Sends resume and JD data to Groq's high-speed inference engine."""
    
    # We use a system prompt matrix to align the behavioral persona separately
    system_prompt = (
        "You are an expert technical recruiter and ATS (Applicant Tracking System) optimization engine. "
        "Analyze the provided Resume against the Job Description and provide structural, actionable insights."
    )
    
    user_prompt = f"""
    Analyze the provided Resume against the Job Description.
    Provide a highly detailed response structured exactly as follows:
    
    ### 📊 Match Overview
    * **Overall Match Score:** [Provide a percentage match from 0% to 100%]
    * **Job Alignment Tier:** [Strong Match / Partial Match / Low Match]
    
    ### 🎯 Skill Matrix Analysis
    * **Matching Hard Skills:** [List skills found in both, comma-separated]
    * **Missing/Underemphasized Skills:** [List critical skills from the JD that are completely missing or weak in the resume]
    * **Soft Skills Evaluated:** [List soft skills or behavioral traits detected/requested]
    
    ### ⚠️ Gap Analysis & Weaknesses
    [Provide a short paragraph pointing out critical phrasing gaps, missing certifications, or structural weaknesses in the resume relative to the JD.]
    
    ### 💡 Strategic Recommendations
    1. **Resume Tailoring Advice:** [Give actionable advice on how to rewrite or add bullets to match the JD]
    2. **Upskilling Roadmap:** [Suggest 1-2 specific technological gaps they should study or certify in based on what's missing]
    
    ---
    **Resume Text:**
    {resume_text}
    
    **Job Description:**
    {job_description}
    """

    # Making the API call to a production model on Groq (e.g., Llama 3.3 70B)
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model="llama-3.3-70b-versatile",  # High context window & strong reasoning capabilities
        temperature=0.3,                 # Lower temperature keeps evaluation objective and strict
    )
    
    return chat_completion.choices[0].message.content

# 2. Build the Streamlit Dashboard Layout
st.set_page_config(page_title="Groq AI Resume Analyzer", page_icon="⚡", layout="wide")

st.title("⚡ Ultra-Fast Groq AI Resume Analyzer")
st.markdown("Leverage Groq's low-latency inference to benchmark skill sets and uncover critical ATS visibility gaps.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📥 Input Sources")
    uploaded_file = st.file_uploader("Upload Resume (PDF format)", type=["pdf"])
    job_desc = st.text_area("Paste Job Description Here", height=300, placeholder="Paste the full job criteria details...")

with col2:
    st.subheader("🔍 Analysis Dashboard")
    if st.button("Run AI Deep-Scan Evaluation", type="primary"):
        if not api_key:
            st.error("Groq API Key missing! Set GROQ_API_KEY as an environment variable or in Streamlit secrets.")
        elif uploaded_file and job_desc:
            with st.spinner("Processing token vectors and generating matching matrix via Groq..."):
                try:
                    # Execute extraction and evaluation
                    resume_text = extract_text_from_pdf(uploaded_file)
                    analysis_report = analyze_resume_with_groq(resume_text, job_desc)
                    
                    st.success("Analysis Complete!")
                    st.markdown(analysis_report)
                    
                except Exception as e:
                    st.error(f"An error occurred during evaluation: {e}")
        else:
            st.warning("Please provide both an uploaded resume file and a valid job description.")