def generate_summary(resume_text, job_desc, features):
    # More accurate and realistic feedback system
    bullets = []
    
    # Overall match score with realistic assessment
    cos = features.get('cos_sim', 0.0)
    if cos > 0.7:
        match_level = "Excellent"
    elif cos > 0.5:
        match_level = "Good"
    elif cos > 0.3:
        match_level = "Fair"
    else:
        match_level = "Poor"
    
    bullets.append(f"📊 **Overall Match Score: {cos:.1%}** - {match_level} textual similarity")
    
    # Skills analysis with realistic percentages
    skills = features.get('skill_overlap', 0)
    skill_match_ratio = features.get('skill_match_ratio', 0)
    missing_skills = features.get('missing_skills', [])
    resume_skills = features.get('resume_skills', [])
    
    bullets.append(f"🔧 **Skills Match: {skill_match_ratio:.1%}** - Found {skills} relevant skills")
    
    if resume_skills:
        bullets.append(f"✅ **Your Skills:** {', '.join(resume_skills[:6])}{'...' if len(resume_skills) > 6 else ''}")
    
    if missing_skills:
        bullets.append(f"❌ **Missing Skills:** {', '.join(missing_skills[:4])}{'...' if len(missing_skills) > 4 else ''}")
    
    # Experience analysis
    years = features.get('years_exp', 0)
    if years > 0:
        if years >= 5:
            exp_level = "Senior-level"
        elif years >= 3:
            exp_level = "Mid-level"
        else:
            exp_level = "Entry-level"
        bullets.append(f"💼 **Experience:** {years} years detected - {exp_level} experience")
    else:
        bullets.append("💼 **Experience:** No clear years detected - Consider adding specific experience duration")
    
    # Education check
    education_score = features.get('education_score', 0)
    if education_score > 0:
        bullets.append("🎓 **Education:** Degree information found - Good!")
    else:
        bullets.append("🎓 **Education:** No clear degree information - Consider adding education section")
    
    # Project/achievement analysis
    project_score = features.get('project_score', 0)
    if project_score > 0.6:
        bullets.append("🚀 **Projects/Achievements:** Strong project indicators found - Excellent!")
    elif project_score > 0.3:
        bullets.append("🚀 **Projects/Achievements:** Some project indicators - Consider adding more quantifiable achievements")
    else:
        bullets.append("🚀 **Projects/Achievements:** Limited project indicators - Add specific projects with measurable results")
    
    # Keyword density with realistic assessment
    keyword_density = features.get('keyword_density', 0)
    if keyword_density > 0.6:
        keyword_level = "Excellent"
    elif keyword_density > 0.4:
        keyword_level = "Good"
    elif keyword_density > 0.2:
        keyword_level = "Fair"
    else:
        keyword_level = "Needs improvement"
    
    bullets.append(f"📝 **Keyword Match: {keyword_density:.1%}** - {keyword_level} job description keyword coverage")
    
    # Specific recommendations based on realistic thresholds
    bullets.append("\n**🎯 RECOMMENDATIONS:**")
    
    if missing_skills and len(missing_skills) > 2:
        bullets.append(f"• Add these missing skills: {', '.join(missing_skills[:3])}")
    
    if years == 0:
        bullets.append("• Include specific years of experience (e.g., '5+ years in Python development')")
    
    if education_score == 0:
        bullets.append("• Add education section with degree and institution")
    
    if project_score < 0.4:
        bullets.append("• Add quantifiable achievements (e.g., 'Increased efficiency by 30%', 'Led team of 5')")
    
    if keyword_density < 0.4:
        bullets.append("• Use more keywords from the job description naturally in your resume")
    
    if cos < 0.5:
        bullets.append("• Rewrite resume sections to better match job requirements")
    
    # Highlight relevant sections
    lines = [l.strip() for l in resume_text.split('\n') if l.strip()]
    matched_lines = [l for l in lines if any(k in l.lower() for k in ['machine','learn','python','nlp','deploy','model','tensorflow','pytorch','project','achievement','implemented','react','angular','vue','frontend','backend','fullstack'])]
    if matched_lines:
        bullets.append(f"\n**📋 RELEVANT SECTIONS:**")
        for line in matched_lines[:2]:
            bullets.append(f"• {line[:80]}{'...' if len(line) > 80 else ''}")
    
    summary = "\n".join(bullets)
    return summary
