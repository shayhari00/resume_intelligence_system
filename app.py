import streamlit as st
from utils.extract_text import extract_text_from_pdf_or_txt
from utils.preprocess import preprocess_text
from utils.feature_engineering import compute_features, train_or_load_model
from utils.summary import generate_summary

st.set_page_config(page_title='Resume Intelligence System', layout='wide')

st.title('Resume Intelligence System (RAG-like + ML ranker demo)')

with st.sidebar:
    st.header('Upload / Options')
    uploaded_file = st.file_uploader('Upload Resume (PDF or TXT)', type=['pdf','txt'])
    st.markdown('Or use one of the sample resumes included in the `data/sample_resumes` folder.')
    st.write('---')
    st.header('Model')
    model = train_or_load_model()

st.header('1) Job Description Input')
job_desc = st.text_area('Paste a job description here', height=200, placeholder="Enter the job description you want to match against...")

st.header('2) Resume Processing & Matching')
if uploaded_file is None:
    st.info('Please upload a resume file (PDF or TXT) to analyze.')
else:
    with st.spinner('Extracting text...'):
        text = extract_text_from_pdf_or_txt(uploaded_file)
    st.subheader('Extracted resume text (first 800 chars)')
    st.write(text[:800] + ('...' if len(text) > 800 else ''))

    with st.spinner('Preprocessing and computing features...'):
        preprocessed_resume = preprocess_text(text)
        features = compute_features(preprocessed_resume, job_desc)
        import numpy as np

        # Prepare features for model (pass as list of dict)
        score = model.predict_proba([features])[0, 1] if hasattr(model, "predict_proba") else model.predict([features])[0]

    # Clean UI without tabs
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric('🎯 Overall Match Score', f"{score:.1%}", delta=f"{score-0.5:.1%}" if score > 0.5 else None)
    
    with col2:
        skill_ratio = features.get('skill_match_ratio', 0)
        st.metric('🔧 Skills Match', f"{skill_ratio:.1%}")
    
    with col3:
        years = features.get('years_exp', 0)
        st.metric('💼 Experience', f"{years} years" if years > 0 else "Not detected")
    
    # Detailed analysis section
    st.subheader('📊 Detailed Analysis')
    st.markdown(generate_summary(text, job_desc, features))
    
    # Action items section
    st.subheader('🎯 Recommendations')
    recommendations = []
    
    missing_skills = features.get('missing_skills', [])
    if missing_skills:
        recommendations.append(f"**Add Missing Skills:** {', '.join(missing_skills[:5])}")
    
    if features.get('years_exp', 0) == 0:
        recommendations.append("**Add Experience Duration:** Include specific years of experience")
    
    if features.get('education_score', 0) == 0:
        recommendations.append("**Add Education:** Include degree and institution information")
    
    if features.get('project_score', 0) < 0.3:
        recommendations.append("**Add Projects:** Include quantifiable achievements and projects")
    
    if features.get('keyword_density', 0) < 0.3:
        recommendations.append("**Improve Keywords:** Use more job description keywords naturally")
    
    if not recommendations:
        st.success("🎉 Great job! Your resume looks well-matched to this position.")
    else:
        for i, rec in enumerate(recommendations, 1):
            st.warning(f"{i}. {rec}")
    
    # Skills breakdown
    if features.get('resume_skills'):
        st.subheader('✅ Skills Found in Resume')
        st.write(', '.join(features['resume_skills']))
    
    if features.get('missing_skills'):
        st.subheader('❌ Missing Skills')
        st.write(', '.join(features['missing_skills']))

st.write('---')
st.markdown('Project created by Hari (demo version). Replace template summarizer with LLM for production RAG behavior.')
