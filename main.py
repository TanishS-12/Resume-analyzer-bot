import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import textwrap
import os

# --- Page Configuration ---
st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")

# --- Load Model and Vectorizer ---
@st.cache_resource(ttl=3600)
def load_model():
    try:
        model = joblib.load('resume_classifier_model.pkl')
        tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, tfidf_vectorizer
    except FileNotFoundError:
        return None, None

model, tfidf_vectorizer = load_model()

# --- NLTK Setup ---
@st.cache_data
def get_nltk_resources():
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    return set(stopwords.words('english')), WordNetLemmatizer()

stop_words, lemmatizer = get_nltk_resources()

# --- Clean Resume Function ---
def clean_resume(resume_text):
    clean_text = re.sub(r'http\S+\s*', ' ', resume_text)
    clean_text = re.sub(r'RT|cc', ' ', clean_text)
    clean_text = re.sub(r'#\S+|@\S+', '', clean_text)
    clean_text = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', clean_text)
    clean_text = re.sub(r'[^\x00-\x7f]', r' ', clean_text)
    clean_text = clean_text.lower()
    tokens = word_tokenize(clean_text)
    filtered_tokens = [
        lemmatizer.lemmatize(w) for w in tokens
        if w not in stop_words and len(w) > 2
    ]
    return ' '.join(filtered_tokens)

# --- Custom CSS ---
st.markdown("""
<style>
    .stButton>button {
        background-color: #4B8BBE; color: white; border-radius: 20px;
        border: 1px solid #4B8BBE; padding: 10px 20px; font-weight: bold;
    }
    .stTextInput>div>div>input, .stTextArea>div>textarea { border-radius: 10px; }
    h1, h2 { color: #1E3D59; }
</style>
""", unsafe_allow_html=True)

# --- App Header ---
st.title("📄 AI Resume Analyzer")
st.write("Fill in the details below and our AI will classify the resume's job category.")
st.markdown("---")

# --- Main App Logic ---
if model is None or tfidf_vectorizer is None:
    st.error("🚨 Model files not found! Please ensure `resume_classifier_model.pkl` and `tfidf_vectorizer.pkl` are in the directory.")
else:
    with st.form("resume_form"):
        st.header("👤 Personal Information")
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Full Name")
            email = st.text_input("Email Address")
        with col2:
            address = st.text_input("Address")
            number = st.text_input("Phone Number")

        st.header("💼 Professional Details")
        objective = st.text_area("Objective", height=100, placeholder="A brief career goal statement...")
        skills = st.text_area("Skills", height=150, placeholder="List your technical and soft skills...")
        experience = st.text_area("Experience", height=200, placeholder="Describe your work experience...")

        submitted = st.form_submit_button("Analyze Resume")

    if submitted:
        if not any([name, email, objective, skills, experience]):
            st.warning("⚠️ Please fill in at least one field to analyze the resume.")
        else:
            with st.spinner("AI is analyzing the resume..."):
                # Construct unified text
                raw_resume_text = " ".join([name, email, address, number, objective, skills, experience])

                # Clean & Vectorize
                cleaned_text = clean_resume(raw_resume_text)
                resume_tfidf = tfidf_vectorizer.transform([cleaned_text])

                # Predict Category and Confidence
                predicted_category = model.predict(resume_tfidf)[0]
                proba = model.predict_proba(resume_tfidf)[0]
                sorted_indices = proba.argsort()[::-1][:3]

                top_predictions = [
                    (model.classes_[i], proba[i]) for i in sorted_indices
                ]

                # --- Display Results ---
                st.markdown("---")
                st.header("📝 Generated Resume & Analysis")

                col1, col2 = st.columns([2, 1.5])

                with col1:
                    st.subheader("📄 Resume Preview")
                    st.markdown(f"""
**{name}**  
{address} | {number} | {email}

### 🎯 Objective  
{objective}

### 🛠️ Skills  
{skills}

### 🧑‍💼 Experience  
{experience}
                    """, unsafe_allow_html=True)

                with col2:
                    st.subheader("🤖 AI Job Category Prediction")
                    st.success(f"**Predicted Category:** {predicted_category}")
                    st.markdown("### 🔍 Top 3 Predictions")
                    for label, score in top_predictions:
                        st.markdown(f"- **{label}**: {score:.2%}")
                    st.balloons()

# --- Footer ---
st.markdown("---")
st.write("Built with using Streamlit")
