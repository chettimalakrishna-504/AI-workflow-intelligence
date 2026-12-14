import re
import os
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
from collections import Counter
from urllib.parse import urlparse
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
import json

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

app = FastAPI(
    title="AI Workforce Intelligence API",
    version="0.1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/ui", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


class ResumeRequest(BaseModel):
    resume_text: str = Field(min_length=1)


class SkillGapRequest(ResumeRequest):
    required_skills: list[str] = Field(min_length=1)


class JobMatchRequest(ResumeRequest):
    job_description: str = Field(min_length=1)


class RoadmapRequest(ResumeRequest):
    role: str = Field(min_length=1)


class ResumeGenerationRequest(ResumeRequest):
    role: str = Field(min_length=1)


class JobRecommendationRequest(ResumeRequest):
    limit: int = Field(default=5, ge=1, le=10)


class LiveJobMarketRequest(BaseModel):
    role: str = Field(min_length=1, max_length=120)
    location: str = Field(default="", max_length=120)
    limit: int = Field(default=25, ge=1, le=50)


class LearningRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=5)


class JobPosting(BaseModel):
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)


class MultiJobMatchRequest(ResumeRequest):
    jobs: list[JobPosting] = Field(min_length=1, max_length=20)


class LinkedInRequest(ResumeRequest):
    linkedin_text: str = Field(min_length=1)


class GitHubRequest(BaseModel):
    repository_url: str = Field(min_length=1)


class ApplicationTrackerRequest(BaseModel):
    applications: list[dict] = Field(default_factory=list, max_length=100)


class CareerCopilotRequest(ResumeRequest):
    question: str = Field(min_length=1)


class ResumeVersionsRequest(BaseModel):
    original_resume: str = Field(min_length=1)
    updated_resume: str = Field(min_length=1)


class JobAnalysisRequest(BaseModel):
    jobs: list[JobPosting] = Field(min_length=1)


class CareerProgressRequest(BaseModel):
    role: str = Field(min_length=1)
    completed_skills: list[str] = Field(default_factory=list)


SKILL_PATTERNS = {
    "python": r"\bpython\b",
    "sql": r"\bsql\b",
    "pandas": r"\bpandas\b",
    "numpy": r"\bnumpy\b",
    "scikit-learn": r"\bscikit[- ]learn\b",
    "machine learning": r"\bmachine learning\b",
    "fastapi": r"\bfastapi\b",
    "docker": r"\bdocker\b",
    "git": r"\bgit\b",
    "javascript": r"\bjavascript\b|\bjs\b",
    "typescript": r"\btypescript\b|\bts\b",
    "react": r"\breact(?:\.js)?\b",
    "java": r"\bjava\b",
    "c++": r"\bc\+\+\b",
    "aws": r"\baws\b|amazon web services",
    "azure": r"\bazure\b",
    "excel": r"\bexcel\b|microsoft excel",
    "power bi": r"\bpower bi\b",
    "spark": r"\bspark\b|apache spark",
    "tableau": r"\btableau\b",
    "kubernetes": r"\bkubernetes\b|\bk8s\b",
    "terraform": r"\bterraform\b",
    "node.js": r"\bnode(?:\.js)?\b",
    "cybersecurity": r"\bcybersecurity\b|\bcyber security\b",
}

ROLE_REQUIREMENTS = {
    "data scientist": {"python", "sql", "pandas", "numpy", "machine learning", "scikit-learn"},
    "backend developer": {"python", "fastapi", "sql", "docker", "git"},
    "frontend developer": {"javascript", "typescript", "react", "git"},
    "cloud engineer": {"aws", "azure", "docker", "python", "git"},
    "business analyst": {"sql", "excel", "power bi"},
    "data engineer": {"python", "sql", "spark", "docker", "git"},
    "devops engineer": {"docker", "kubernetes", "terraform", "aws", "git"},
    "full stack developer": {"javascript", "react", "node.js", "sql", "git"},
    "security analyst": {"python", "sql", "cybersecurity", "git"},
    "product analyst": {"sql", "excel", "tableau", "python"},
    "data analyst": {"sql", "excel", "power bi", "tableau", "python"},
}

ML_ROLE_EXAMPLES = [
    ("python sql pandas numpy machine learning statistics", "data scientist"),
    ("python scikit-learn pandas predictive modeling data analysis", "data scientist"),
    ("python fastapi sql docker git api backend services", "backend developer"),
    ("python rest api fastapi docker databases git", "backend developer"),
    ("javascript typescript react git html css frontend", "frontend developer"),
    ("javascript react typescript web interface git", "frontend developer"),
    ("aws azure docker python git cloud infrastructure", "cloud engineer"),
    ("aws docker azure deployment python monitoring", "cloud engineer"),
    ("sql excel power bi reporting dashboards business analysis", "business analyst"),
    ("excel sql power bi data reporting stakeholders", "business analyst"),
    ("python sql spark docker git data pipelines etl", "data engineer"),
    ("python apache spark sql distributed data processing", "data engineer"),
    ("docker kubernetes terraform aws git ci cd infrastructure", "devops engineer"),
    ("k8s terraform cloud deployment docker monitoring", "devops engineer"),
    ("javascript react node.js sql git full stack web", "full stack developer"),
    ("typescript react node express sql frontend backend", "full stack developer"),
    ("python sql cybersecurity git incident response security", "security analyst"),
    ("cyber security python networks risk analysis", "security analyst"),
    ("sql excel tableau python product metrics analytics", "product analyst"),
    ("tableau sql excel dashboards experiments product", "product analyst"),
    ("sql excel power bi tableau python data analysis reporting", "data analyst"),
    ("sql dashboards excel tableau business insights", "data analyst"),
]

ML_ROLE_MODEL = Pipeline([
    ("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000)),
])
ML_ROLE_MODEL.fit(
    [text for text, _ in ML_ROLE_EXAMPLES],
    [role for _, role in ML_ROLE_EXAMPLES],
)

LEARNING_DOCUMENTS = [
    {"skill": "python", "title": "Python foundations", "content": "Practice functions, collections, error handling, modules, and object-oriented design. Build a small command-line project."},
    {"skill": "sql", "title": "SQL for analytics", "content": "Learn SELECT, JOIN, GROUP BY, window functions, indexes, and query planning using a small relational dataset."},
    {"skill": "machine learning", "title": "Machine learning workflow", "content": "Study train-test splits, feature preparation, evaluation metrics, cross-validation, and model interpretation."},
    {"skill": "react", "title": "React application basics", "content": "Learn components, props, state, effects, forms, and accessible UI patterns by building a small dashboard."},
    {"skill": "aws", "title": "AWS cloud essentials", "content": "Start with IAM, EC2, S3, networking, monitoring, and cost awareness. Deploy a small service with least-privilege access."},
    {"skill": "docker", "title": "Docker fundamentals", "content": "Learn images, containers, Dockerfiles, volumes, networks, and compose. Containerize a simple API and run it locally."},
    {"skill": "power bi", "title": "Power BI reporting", "content": "Practice data modeling, relationships, calculated measures, visual design, and publishing a clear business dashboard."},
    {"skill": "excel", "title": "Excel for analysis", "content": "Practice formulas, pivot tables, lookup functions, data cleaning, and clear charts for business analysis."},
    {"skill": "tableau", "title": "Tableau dashboards", "content": "Learn to connect data, build calculated fields, choose effective charts, and publish interactive dashboards."},
]
LEARNING_VECTORIZER = TfidfVectorizer(stop_words="english")
LEARNING_MATRIX = LEARNING_VECTORIZER.fit_transform(
    [f"{document['skill']} {document['title']} {document['content']}" for document in LEARNING_DOCUMENTS]
)


def retrieve_learning_recommendations(query: str, top_k: int = 3):
    query_vector = LEARNING_VECTORIZER.transform([query])
    scores = cosine_similarity(query_vector, LEARNING_MATRIX)[0]
    ranked_indexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]
    return [
        {**LEARNING_DOCUMENTS[index], "relevance": round(float(scores[index]) * 100, 2)}
        for index in ranked_indexes
        if scores[index] > 0
    ]


def extract_skills(resume_text: str) -> list[str]:
    return [
        skill
        for skill, pattern in SKILL_PATTERNS.items()
        if re.search(pattern, resume_text, flags=re.IGNORECASE)
    ]


RESUME_SECTION_ALIASES = {
    "summary": ("summary", "professional summary", "profile", "objective", "about me"),
    "experience": ("experience", "work experience", "professional experience", "employment history"),
    "education": ("education", "academic background", "qualifications"),
    "certifications": ("certifications", "certificates", "licenses"),
    "projects": ("projects", "personal projects", "academic projects"),
    "skills": ("skills", "technical skills", "core competencies", "technologies"),
    "achievements": ("achievements", "awards", "honors"),
}
SECTION_HEADING_PATTERN = re.compile(
    r"^\s*(summary|professional summary|profile|objective|about me|experience|work experience|"
    r"professional experience|employment history|education|academic background|qualifications|"
    r"certifications|certificates|licenses|projects|personal projects|academic projects|skills|"
    r"technical skills|core competencies|technologies|achievements|awards|honors)\s*:?\s*$",
    re.IGNORECASE,
)
DATE_PATTERN = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)?"
    r"\s*\d{4}\s*(?:-|–|to)\s*(?:present|current|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)?\s*\d{4})\b",
    re.IGNORECASE,
)


def _normalise_section_name(heading: str) -> str:
    heading = heading.strip().rstrip(":").lower()
    for section, aliases in RESUME_SECTION_ALIASES.items():
        if heading in aliases:
            return section
    return heading


def _extract_resume_sections(resume_text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current_section = "header"
    sections[current_section] = []
    for line in resume_text.splitlines():
        heading = SECTION_HEADING_PATTERN.match(line)
        if heading:
            current_section = _normalise_section_name(heading.group(1))
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line.strip())
    return {
        section: "\n".join(line for line in lines if line).strip()
        for section, lines in sections.items()
        if any(line for line in lines)
    }


def _extract_contact_details(header_text: str, resume_text: str) -> dict[str, str | None]:
    email_match = re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", resume_text, re.IGNORECASE)
    phone_match = re.search(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}(?!\d)", resume_text)
    header_lines = [line.strip() for line in header_text.splitlines() if line.strip()]
    name = None
    if header_lines and not re.search(r"@|\d|resume|curriculum vitae", header_lines[0], re.IGNORECASE):
        name = header_lines[0]
    location_match = re.search(
        r"\b([A-Z][A-Za-z .'-]+,\s*[A-Z][A-Za-z .'-]+)\b", header_text
    )
    return {
        "name": name,
        "email": email_match.group(0) if email_match else None,
        "phone": phone_match.group(0) if phone_match else None,
        "location": location_match.group(1).strip() if location_match else None,
    }


def parse_resume(resume_text: str) -> dict:
    sections = _extract_resume_sections(resume_text)
    contact = _extract_contact_details(sections.get("header", ""), resume_text)
    education = [line for line in sections.get("education", "").splitlines() if line]
    certifications = [line for line in sections.get("certifications", "").splitlines() if line]
    projects = [line for line in sections.get("projects", "").splitlines() if line]
    achievements = [line for line in sections.get("achievements", "").splitlines() if line]
    experience_lines = [line for line in sections.get("experience", "").splitlines() if line]
    dates = DATE_PATTERN.findall(resume_text)
    missing_information = [
        field for field, value in contact.items() if not value
    ]
    for section in ("summary", "experience", "education"):
        if not sections.get(section):
            missing_information.append(section)
    return {
        "contact": contact,
        "summary": sections.get("summary", ""),
        "skills": extract_skills(resume_text),
        "education": education,
        "experience": {
            "entries": experience_lines,
            "date_ranges": dates,
            "duration_note": "Exact duration requires complete start and end dates." if dates else None,
        },
        "certifications": certifications,
        "projects": projects,
        "achievements": achievements,
        "sections_detected": sorted(section for section in sections if section != "header"),
        "missing_information": sorted(set(missing_information)),
    }


def analyze_ats_compatibility(resume_text: str) -> dict:
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    lower_text = resume_text.lower()
    checks = []

    def add_check(name: str, passed: bool, detail: str, recommendation: str | None = None):
        checks.append({
            "name": name,
            "passed": passed,
            "detail": detail,
            "recommendation": recommendation,
        })

    add_check(
        "Readable text",
        bool(resume_text.strip()),
        "The resume contains extractable text." if resume_text.strip() else "No extractable text was found.",
        "Use OCR for scanned PDFs before analysis." if not resume_text.strip() else None,
    )
    has_email = bool(re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", resume_text, re.IGNORECASE))
    add_check("Email address", has_email, "A contact email was detected." if has_email else "No email address was detected.", "Add a professional email address near your name." if not has_email else None)
    has_phone = bool(re.search(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}(?!\d)", resume_text))
    add_check("Phone number", has_phone, "A phone number was detected." if has_phone else "No phone number was detected.", "Add a reachable phone number near your contact details." if not has_phone else None)
    required_sections = ("summary", "experience", "education", "skills")
    sections = _extract_resume_sections(resume_text)
    missing_sections = [section for section in required_sections if not sections.get(section)]
    add_check(
        "Standard sections",
        not missing_sections,
        "Summary, experience, education, and skills sections were detected." if not missing_sections else f"Missing sections: {', '.join(missing_sections)}.",
        "Use clear headings such as Summary, Experience, Education, and Skills." if missing_sections else None,
    )
    word_count = len(re.findall(r"\b[\w+#.-]+\b", resume_text))
    sensible_length = 150 <= word_count <= 1200
    add_check(
        "Resume length",
        sensible_length,
        f"The resume contains approximately {word_count} words.",
        "Aim for roughly 150-1200 words and keep content relevant to the target role." if not sensible_length else None,
    )
    bullet_lines = [line for line in lines if line.startswith(("-", "*", "•", "·"))]
    has_bullets = bool(bullet_lines)
    add_check(
        "Bullet formatting",
        has_bullets,
        f"{len(bullet_lines)} bullet points were detected." if has_bullets else "No conventional bullet points were detected.",
        "Use consistent '-' or '•' bullets for responsibilities and achievements." if not has_bullets else None,
    )
    quantified_lines = [line for line in lines if re.search(r"\b\d+(?:[.,]\d+)?%?\b", line)]
    has_quantified_evidence = bool(quantified_lines)
    add_check(
        "Evidence and outcomes",
        has_quantified_evidence,
        "At least one measurable result or quantity was detected." if has_quantified_evidence else "No measurable results were detected.",
        "Where truthful, add metrics such as volume, time saved, scale, or percentage improvement." if not has_quantified_evidence else None,
    )
    inconsistent_bullets = len({line[0] for line in bullet_lines if line}) > 1
    add_check(
        "Consistent bullet style",
        not inconsistent_bullets,
        "Bullet markers appear consistent." if not inconsistent_bullets else "Multiple bullet marker styles were detected.",
        "Use one bullet marker style throughout the resume." if inconsistent_bullets else None,
    )
    unusual_symbols = bool(re.search(r"[^\x00-\x7F]", resume_text))
    add_check(
        "Special characters",
        not unusual_symbols,
        "No non-standard characters were detected." if not unusual_symbols else "Some non-ASCII characters were detected.",
        "Replace decorative symbols with standard text where they are not necessary." if unusual_symbols else None,
    )
    keyword_count = len(extract_skills(resume_text))
    add_check(
        "Technical keywords",
        keyword_count >= 2,
        f"{keyword_count} known technical skills were detected.",
        "Include truthful, role-relevant technical skills in a dedicated Skills section." if keyword_count < 2 else None,
    )
    failed = [check for check in checks if not check["passed"]]
    score = round((len(checks) - len(failed)) / len(checks) * 100)
    return {
        "score": score,
        "methodology": "Score is the percentage of transparent text-based checks passed. It is not a simulation of any proprietary ATS.",
        "passed_checks": [check["name"] for check in checks if check["passed"]],
        "failed_checks": [check["name"] for check in failed],
        "warnings": [check["detail"] for check in failed],
        "recommendations": [check["recommendation"] for check in failed if check["recommendation"]],
        "checks": checks,
        "limitations": [
            "Plain text analysis cannot reliably detect visual columns, font choices, headers, footers, or tables after extraction.",
            "A high ATS score does not guarantee a job match or interview.",
        ],
    }


def match_resume_to_job(resume_text: str, job_description: str) -> dict:
    resume_skills = set(extract_skills(resume_text))
    job_skills = set(extract_skills(job_description))
    matched_skills = sorted(resume_skills & job_skills)
    missing_skills = sorted(job_skills - resume_skills)
    technical_score = round(len(matched_skills) / len(job_skills) * 100, 2) if job_skills else 0

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([resume_text, job_description])
    semantic_score = round(float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]) * 100, 2)
    term_analyzer = TfidfVectorizer(stop_words="english").build_analyzer()
    resume_terms = set(term_analyzer(resume_text))
    job_terms = set(term_analyzer(job_description))
    keyword_matches = sorted(resume_terms & job_terms)
    keyword_score = round(len(keyword_matches) / len(job_terms) * 100, 2) if job_terms else 0
    overall_score = round(technical_score * 0.45 + semantic_score * 0.35 + keyword_score * 0.20, 2)
    mandatory_lines = [
        line.strip() for line in job_description.splitlines()
        if re.search(r"\b(required|must have|mandatory|qualifications)\b", line, re.IGNORECASE)
    ]
    return {
        "overall_match": overall_score,
        "technical_skills_match": technical_score,
        "semantic_similarity": semantic_score,
        "keyword_match": keyword_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "matched_keywords": keyword_matches[:30],
        "mandatory_requirement_lines": mandatory_lines[:20],
        "explanation": "Overall match weights technical skills 45%, semantic similarity 35%, and shared job-description keywords 20%.",
        "recommendations": [
            f"Add truthful evidence for: {', '.join(missing_skills)}." if missing_skills else "No known technical skill gaps were detected.",
            "Use the job description's terminology naturally where it accurately describes your experience." if keyword_score < 60 else "Keyword coverage is reasonably aligned.",
        ],
    }


def analyze_keyword_optimization(resume_text: str, job_description: str) -> dict:
    analyzer = TfidfVectorizer(stop_words="english").build_analyzer()
    resume_terms = analyzer(resume_text)
    job_terms = analyzer(job_description)
    job_frequency = Counter(job_terms)
    resume_frequency = Counter(resume_terms)
    required_keywords = sorted(set(job_terms))
    matched_keywords = sorted(set(required_keywords) & set(resume_terms))
    missing_keywords = sorted(set(required_keywords) - set(resume_terms))
    coverage = round(len(matched_keywords) / len(required_keywords) * 100, 2) if required_keywords else 0
    keyword_rows = [
        {
            "keyword": keyword,
            "job_frequency": job_frequency[keyword],
            "resume_frequency": resume_frequency.get(keyword, 0),
            "matched": keyword in resume_frequency,
        }
        for keyword in sorted(required_keywords, key=lambda item: (-job_frequency[item], item))[:40]
    ]
    return {
        "coverage_percentage": coverage,
        "required_keyword_count": len(required_keywords),
        "matched_keyword_count": len(matched_keywords),
        "missing_keyword_count": len(missing_keywords),
        "required_keywords": required_keywords[:40],
        "matched_keywords": matched_keywords[:40],
        "missing_keywords": missing_keywords[:40],
        "keyword_frequency": keyword_rows,
        "recommendations": [
            f"Naturally include truthful evidence for: {', '.join(missing_keywords[:10])}." if missing_keywords else "All detected job-description keywords also appear in the resume.",
            "Avoid repeating keywords without context; connect each keyword to a responsibility, project, or measurable result.",
        ],
    }


def analyze_resume_quality(resume_text: str) -> dict:
    parsed = parse_resume(resume_text)
    checks = [
        ("Contact details", all(parsed["contact"].values()), 15),
        ("Professional summary", bool(parsed["summary"]), 15),
        ("Work experience", bool(parsed["experience"]["entries"]), 20),
        ("Education", bool(parsed["education"]), 10),
        ("Technical skills", len(parsed["skills"]) >= 3, 15),
        ("Action bullets", any(line.startswith(("-", "*", "•", "·")) for line in resume_text.splitlines()), 15),
        ("Measured outcomes", bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", resume_text)), 10),
    ]
    passed = [name for name, result, _ in checks if result]
    improvements = [name for name, result, _ in checks if not result]
    score = sum(weight for _, result, weight in checks if result)
    return {
        "score": score,
        "methodology": "Score is the weighted total of transparent resume-content checks; it is not a hiring prediction.",
        "passed_checks": passed,
        "improvements": improvements,
        "checks": [{"name": name, "passed": result, "weight": weight} for name, result, weight in checks],
        "recommendations": [f"Improve: {item}." for item in improvements],
    }


def analyze_bullets(resume_text: str) -> dict:
    bullets = [
        line.strip().lstrip("-*•· ").strip()
        for line in resume_text.splitlines()
        if line.strip().startswith(("-", "*", "•", "·"))
    ]
    weak_verbs = {"worked", "helped", "responsible", "did", "made", "handled", "participated"}
    analyzed = []
    for bullet in bullets[:30]:
        first_word = bullet.split(maxsplit=1)[0].lower().rstrip(",.:") if bullet else ""
        has_metric = bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", bullet))
        is_weak = first_word in weak_verbs
        quality = 100 - (25 if is_weak else 0) - (25 if not has_metric else 0) - (15 if len(bullet.split()) < 8 else 0)
        recommendation = "Start with a strong action verb and add a truthful measurable outcome." if is_weak or not has_metric else "Clear action and measurable evidence detected."
        analyzed.append({"original": bullet, "quality_score": max(0, quality), "weak_action_verb": is_weak, "has_metric": has_metric, "recommendation": recommendation})
    average = round(sum(item["quality_score"] for item in analyzed) / len(analyzed), 2) if analyzed else 0
    return {"bullet_count": len(bullets), "average_score": average, "bullets": analyzed, "recommendation": "Use action + task + result structure without inventing metrics."}


def build_skill_gap_roadmap(resume_text: str, role: str) -> dict:
    role_key = role.strip().lower()
    required = ROLE_REQUIREMENTS.get(role_key)
    if required is None:
        raise HTTPException(status_code=404, detail=f"Unknown role: {role}")
    missing = sorted(required - set(extract_skills(resume_text)))
    stages = [
        ("7_days", missing[:2], "Learn fundamentals and terminology."),
        ("30_days", missing[2:4], "Practice with guided exercises and a small project."),
        ("60_days", missing[4:], "Build a portfolio-ready project and document the evidence."),
    ]
    return {
        "role": role_key,
        "missing_skills": missing,
        "roadmap": [{"period": period, "skills": skills, "goal": goal} for period, skills, goal in stages],
        "completion_percentage": round((len(required) - len(missing)) / len(required) * 100, 2),
    }


def recommend_career_path(resume_text: str) -> dict:
    resume_skills = set(extract_skills(resume_text))
    ranked = []
    for role, requirements in ROLE_REQUIREMENTS.items():
        matched = sorted(resume_skills & requirements)
        readiness = round(len(matched) / len(requirements) * 100, 2)
        ranked.append({
            "role": role,
            "readiness_percentage": readiness,
            "matched_skills": matched,
            "next_skills": sorted(requirements - resume_skills),
        })
    ranked.sort(key=lambda item: item["readiness_percentage"], reverse=True)
    top_role = ranked[0]["role"] if ranked else "target role"
    return {
        "recommended_roles": ranked[:5],
        "progression": [
            {"stage": "Current strengths", "description": f"Use your strongest skills to target {top_role}."},
            {"stage": "Next step", "description": "Build one focused project using the role's missing skills."},
            {"stage": "Career strength", "description": "Document measurable outcomes and build on your strongest skills for adjacent roles."},
        ],
    }


def generate_interview_prep(resume_text: str, role: str) -> dict:
    role_key = role.strip().lower()
    skills = sorted(set(extract_skills(resume_text)))
    role_skills = sorted(ROLE_REQUIREMENTS.get(role_key, set(skills)))
    technical = [
        {"question": f"How have you used {skill} in a project?", "skill": skill, "category": "technical"}
        for skill in role_skills[:5]
    ]
    hr = [
        {"question": "Tell me about a challenging project and how you solved it.", "category": "behavioral"},
        {"question": "How do you prioritize work when requirements change?", "category": "behavioral"},
        {"question": "Why are you interested in this role?", "category": "behavioral"},
    ]
    return {
        "role": role_key,
        "prepared_skill_count": len(set(skills) & set(role_skills)),
        "required_skill_count": len(role_skills),
        "readiness_percentage": round(len(set(skills) & set(role_skills)) / len(role_skills) * 100, 2) if role_skills else 0,
        "technical_questions": technical,
        "behavioral_questions": hr,
        "guidance": "Answer with Situation, Task, Action, and Result. Use only truthful experience and metrics.",
    }


def match_multiple_jobs(resume_text: str, jobs: list[JobPosting]) -> dict:
    ranked = []
    for job in jobs:
        result = match_resume_to_job(resume_text, job.description)
        ranked.append({
            "title": job.title,
            "overall_match": result["overall_match"],
            "technical_skills_match": result["technical_skills_match"],
            "missing_skills": result["missing_skills"],
            "matched_skills": result["matched_skills"],
        })
    ranked.sort(key=lambda item: item["overall_match"], reverse=True)
    return {"job_count": len(ranked), "ranked_jobs": ranked}


DEMO_JOB_LISTINGS = [
    {"title": "Backend Developer", "company": "Acme Technologies", "location": "Hyderabad, India", "description": "Python FastAPI SQL Docker Git API development", "apply_url": "https://www.linkedin.com/jobs/search/?keywords=backend%20developer"},
    {"title": "Data Analyst", "company": "Insight Labs", "location": "Bengaluru, India", "description": "SQL Excel Tableau Python dashboards reporting", "apply_url": "https://www.linkedin.com/jobs/search/?keywords=data%20analyst"},
    {"title": "Data Scientist", "company": "DataWorks", "location": "Pune, India", "description": "Python SQL pandas numpy machine learning scikit-learn", "apply_url": "https://www.linkedin.com/jobs/search/?keywords=data%20scientist"},
    {"title": "Cloud Engineer", "company": "CloudScale", "location": "Chennai, India", "description": "AWS Azure Docker Python Git cloud infrastructure", "apply_url": "https://www.linkedin.com/jobs/search/?keywords=cloud%20engineer"},
    {"title": "Frontend Developer", "company": "Pixel Systems", "location": "Mumbai, India", "description": "JavaScript TypeScript React Git frontend web", "apply_url": "https://www.linkedin.com/jobs/search/?keywords=frontend%20developer"},
]


def recommend_jobs(resume_text: str, limit: int = 5) -> dict:
    recommendations = []
    for listing in DEMO_JOB_LISTINGS:
        match = match_resume_to_job(resume_text, listing["description"])
        recommendations.append({
            "title": listing["title"],
            "company": listing["company"],
            "location": listing["location"],
            "apply_url": listing["apply_url"],
            "map_url": f"https://www.google.com/maps/search/?api=1&query={quote_plus(listing['company'] + ' ' + listing['location'])}",
            "match_percentage": match["overall_match"],
            "matched_skills": match["matched_skills"],
            "missing_skills": match["missing_skills"],
        })
    recommendations.sort(key=lambda item: item["match_percentage"], reverse=True)
    return {
        "source": "local demo listings",
        "notice": "These are demo recommendations. Review the external listing before applying.",
        "recommendations": recommendations[:limit],
    }


LIVE_ROLE_ALIASES = {
    "data analyst": ["data analyst", "business intelligence analyst"],
    "data scientist": ["data scientist"],
    "python developer": ["python developer", "backend developer"],
    "ai/ml engineer": ["machine learning engineer", "ai engineer", "ml engineer"],
    "generative ai engineer": ["generative ai", "llm engineer", "ai engineer"],
    "data engineer": ["data engineer"],
    "software developer": ["software developer", "software engineer"],
    "business analyst": ["business analyst"],
}


def _live_job_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _normalise_live_job(job: dict) -> dict:
    description = re.sub(r"<[^>]+>", " ", str(job.get("description") or ""))
    description = re.sub(r"\s+", " ", description).strip()
    posted = job.get("created") or job.get("date")
    return {
        "title": str(job.get("title") or "Untitled role").strip(),
        "company": str(job.get("company_name") or job.get("company") or "Company not listed").strip(),
        "location": str(job.get("location") or "Location not listed").strip(),
        "description": description,
        "posted_at": posted,
        "apply_url": str(job.get("url") or "").strip(),
        "salary": str(job.get("salary") or "Not listed").strip(),
    }


def _fetch_arbeitnow_jobs() -> list[dict]:
    request = Request(
        "https://www.arbeitnow.com/api/job-board-api",
        headers={"User-Agent": "AI-Workforce-Intelligence/1.0"},
    )
    with urlopen(request, timeout=12) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("data", []) if isinstance(payload, dict) else []


def _fetch_adzuna_jobs(role: str, location: str) -> list[dict]:
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    country = os.getenv("ADZUNA_COUNTRY", "in")
    if not app_id or not app_key:
        return []
    query = quote_plus(role)
    where = f"&where={quote_plus(location)}" if location else ""
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1?app_id={quote_plus(app_id)}&app_key={quote_plus(app_key)}&results_per_page=50&what={query}{where}"
    request = Request(url, headers={"User-Agent": "AI-Workforce-Intelligence/1.0"})
    with urlopen(request, timeout=12) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("results", []) if isinstance(payload, dict) else []


def analyze_live_job_market(role: str, location: str, limit: int) -> dict:
    role_key = role.strip().lower()
    terms = LIVE_ROLE_ALIASES.get(role_key, [role_key])
    try:
        raw_jobs = _fetch_arbeitnow_jobs()
        provider = "Arbeitnow public job-board API"
        adzuna_jobs = _fetch_adzuna_jobs(role, location)
        if adzuna_jobs:
            raw_jobs.extend(adzuna_jobs)
            provider = "Arbeitnow public job-board API + Adzuna API"
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Live job provider request failed: {error}") from error

    jobs = [_normalise_live_job(job) for job in raw_jobs]
    jobs = [
        job for job in jobs
        if any(term in f"{job['title']} {job['description']}".lower() for term in terms)
        and (not location or location.lower() in job["location"].lower())
        and job["apply_url"]
    ]
    unique = {job["apply_url"]: job for job in jobs}
    jobs = list(unique.values())
    jobs.sort(key=lambda job: job["posted_at"] or "", reverse=True)
    now = datetime.now(timezone.utc)
    today_count = 0
    week_count = 0
    for job in jobs:
        posted = _live_job_date(job["posted_at"])
        if posted:
            age_days = (now - posted).total_seconds() / 86400
            today_count += age_days < 1
            week_count += age_days < 7
    company_counts = Counter(job["company"] for job in jobs)
    location_counts = Counter(job["location"] for job in jobs)
    skill_counts = Counter(skill for job in jobs for skill in extract_skills(job["description"]))
    experience_terms = Counter(
        match.group(0).lower()
        for job in jobs
        for match in re.finditer(r"\b(?:[0-9]+|one|two|three|four|five)\+?\s+years?\b", job["description"], re.IGNORECASE)
    )
    return {
        "role": role,
        "location": location,
        "provider": provider,
        "source_notice": "Results come from permitted public job data sources. Verify each posting and employer before applying.",
        "active_openings": len(jobs),
        "posted_today": today_count,
        "posted_last_7_days": week_count,
        "company_openings": [{"company": name, "openings": count} for name, count in company_counts.most_common(10)],
        "location_demand": [{"location": name, "openings": count} for name, count in location_counts.most_common(10)],
        "required_experience": [{"experience": name, "openings": count} for name, count in experience_terms.most_common(10)],
        "required_technical_skills": [{"skill": name, "openings": count} for name, count in skill_counts.most_common(15)],
        "jobs": jobs[:limit],
    }


def analyze_linkedin(resume_text: str, linkedin_text: str) -> dict:
    linkedin_skills = set(extract_skills(linkedin_text))
    resume_skills = set(extract_skills(resume_text))
    sections = {name: bool(re.search(pattern, linkedin_text, re.IGNORECASE)) for name, pattern in {
        "headline": r"\bheadline\b",
        "about": r"\babout\b",
        "experience": r"\bexperience\b",
        "skills": r"\bskills?\b",
        "projects": r"\bprojects?\b",
        "certifications": r"\bcertifications?\b",
    }.items()}
    completeness = round(sum(sections.values()) / len(sections) * 100)
    return {
        "completeness_percentage": completeness,
        "sections": sections,
        "linkedin_skills": sorted(linkedin_skills),
        "shared_skills": sorted(linkedin_skills & resume_skills),
        "missing_from_linkedin": sorted(resume_skills - linkedin_skills),
        "recommendations": [
            "Add a clear headline and About section." if not sections["headline"] or not sections["about"] else "Headline and About sections detected.",
            "Keep LinkedIn skills consistent with the resume." if resume_skills - linkedin_skills else "Resume and LinkedIn technical skills are aligned.",
        ],
    }


def check_resume_evidence(resume_text: str) -> dict:
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    vague_terms = ("responsible for", "worked on", "helped", "hardworking", "team player", "excellent")
    vague_lines = [line for line in lines if any(term in line.lower() for term in vague_terms)]
    metric_lines = [line for line in lines if re.search(r"\b\d+(?:[.,]\d+)?%?\b", line)]
    date_ranges = DATE_PATTERN.findall(resume_text)
    unsupported_claims = [line for line in lines if any(term in line.lower() for term in ("expert", "best", "proven", "highly skilled")) and not re.search(r"\b\d", line)]
    score = round((sum(bool(line) for line in lines) and ((len(metric_lines) > 0) * 40 + (len(vague_lines) == 0) * 30 + (len(unsupported_claims) == 0) * 30)) or 0)
    return {
        "score": score,
        "measured_evidence_count": len(metric_lines),
        "vague_claim_count": len(vague_lines),
        "unsupported_claim_count": len(unsupported_claims),
        "date_range_count": len(date_ranges),
        "vague_claims": vague_lines[:20],
        "unsupported_claims": unsupported_claims[:20],
        "recommendations": [
            "Replace vague claims with action, context, and truthful measurable results." if vague_lines else "No common vague phrases detected.",
            "Support strong claims with concrete evidence." if unsupported_claims else "No unsupported superlative claims detected.",
        ],
    }


def analyze_github_repository(repository_url: str) -> dict:
    parsed = urlparse(repository_url)
    if parsed.scheme not in ("http", "https") or parsed.netloc.lower() != "github.com":
        raise HTTPException(status_code=400, detail="Provide a public github.com repository URL")
    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2:
        raise HTTPException(status_code=400, detail="Use a repository URL such as https://github.com/owner/repository")
    owner, repository = parts[:2]
    api_url = f"https://api.github.com/repos/{owner}/{repository}"
    try:
        request = Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "AI-Workforce-Intelligence"})
        with urlopen(request, timeout=10) as response:
            metadata = json.loads(response.read().decode("utf-8"))
    except Exception as error:
        raise HTTPException(status_code=502, detail="Could not read the public GitHub repository metadata") from error
    readme_present = False
    try:
        readme_request = Request(f"{api_url}/readme", headers={"Accept": "application/vnd.github.raw+json", "User-Agent": "AI-Workforce-Intelligence"})
        with urlopen(readme_request, timeout=10) as response:
            readme_present = bool(response.read().strip())
    except Exception:
        readme_present = False
    documentation_score = 100 if readme_present else 0
    return {
        "repository": metadata.get("full_name", f"{owner}/{repository}"),
        "description": metadata.get("description") or "",
        "stars": metadata.get("stargazers_count", 0),
        "forks": metadata.get("forks_count", 0),
        "language": metadata.get("language"),
        "has_readme": readme_present,
        "documentation_score": documentation_score,
        "analysis_scope": "Public metadata and README presence only. Repository code was not executed.",
        "recommendations": ["Add or improve README documentation." if not readme_present else "README detected; keep setup and usage instructions current."],
    }


def track_applications(applications: list[dict]) -> dict:
    allowed_statuses = {"applied", "interview", "offer", "rejected", "saved"}
    counts = {status: 0 for status in sorted(allowed_statuses)}
    cleaned = []
    for application in applications:
        title = str(application.get("title", "")).strip()
        status = str(application.get("status", "saved")).strip().lower()
        if not title:
            continue
        if status not in allowed_statuses:
            status = "saved"
        counts[status] += 1
        cleaned.append({"title": title, "company": str(application.get("company", "")).strip(), "status": status})
    total = len(cleaned)
    return {
        "total_applications": total,
        "status_counts": counts,
        "response_rate": round((counts["interview"] + counts["offer"]) / total * 100, 2) if total else 0,
        "offer_rate": round(counts["offer"] / total * 100, 2) if total else 0,
        "applications": cleaned,
    }


def answer_career_question(resume_text: str, question: str) -> dict:
    skills = extract_skills(resume_text)
    lowered = question.lower()
    if "skill" in lowered or "learn" in lowered:
        answer = f"Based on your resume, your strongest detected skills are {', '.join(skills) or 'not yet detected'}. Focus next on one role-relevant project and document measurable results."
    elif "role" in lowered or "career" in lowered:
        top = recommend_career_path(resume_text)["recommended_roles"][0]
        answer = f"Your current profile is closest to {top['role']} at {top['readiness_percentage']}% readiness. Build evidence for these next skills: {', '.join(top['next_skills']) or 'none detected'}."
    else:
        answer = f"I can help plan your next step using your resume. Detected skills: {', '.join(skills) or 'none yet'}. Ask about suitable roles, missing skills, projects, or interview preparation."
    return {"question": question, "answer": answer, "detected_skills": skills, "disclaimer": "This guidance is based only on the resume text supplied; verify important career decisions independently."}


def compare_resume_versions(original_resume: str, updated_resume: str) -> dict:
    original_lines = {line.strip() for line in original_resume.splitlines() if line.strip()}
    updated_lines = {line.strip() for line in updated_resume.splitlines() if line.strip()}
    added = sorted(updated_lines - original_lines)
    removed = sorted(original_lines - updated_lines)
    original_skills = set(extract_skills(original_resume))
    updated_skills = set(extract_skills(updated_resume))
    return {
        "added_lines": added[:30],
        "removed_lines": removed[:30],
        "added_skills": sorted(updated_skills - original_skills),
        "removed_skills": sorted(original_skills - updated_skills),
        "original_word_count": len(original_resume.split()),
        "updated_word_count": len(updated_resume.split()),
        "change_score": round(min(100, (len(added) + len(removed)) / max(1, len(updated_lines)) * 100), 2),
        "recommendation": "Keep changes that add truthful, role-relevant evidence; do not add skills you cannot support.",
    }


def generate_tailored_resume(resume_text: str, role: str) -> dict:
    parsed = parse_resume(resume_text)
    role_key = role.strip().lower()
    role_skills = ROLE_REQUIREMENTS.get(role_key, set())
    matched_skills = sorted(set(parsed["skills"]) & role_skills)
    missing_skills = sorted(role_skills - set(parsed["skills"]))
    contact = parsed["contact"]
    headline = role.strip().title()
    summary = parsed["summary"] or (
        f"Professional targeting a {role.strip()} role with experience in "
        f"{', '.join(parsed['skills'][:5]) or 'the skills listed below'}."
    )
    sections = [
        {"heading": "Professional Summary", "content": summary},
        {"heading": "Core Skills", "items": matched_skills or parsed["skills"]},
        {"heading": "Professional Experience", "items": parsed["experience"]["entries"]},
        {"heading": "Projects", "items": parsed["projects"]},
        {"heading": "Education", "items": parsed["education"]},
        {"heading": "Certifications", "items": parsed["certifications"]},
        {"heading": "Achievements", "items": parsed["achievements"]},
    ]
    sections = [section for section in sections if section.get("content") or section.get("items")]
    return {
        "target_role": role_key,
        "headline": headline,
        "contact": contact,
        "sections": sections,
        "matched_role_skills": matched_skills,
        "recommended_skills_to_learn": missing_skills,
        "tailoring_note": "Only information detected in the supplied resume was used. Recommended skills are listed separately and were not claimed as existing skills.",
    }


def create_resume_docx(generated: dict) -> BytesIO:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError as error:
        raise HTTPException(status_code=500, detail="DOCX export is not installed") from error
    document = Document()
    name = generated["contact"].get("name") or "Tailored Resume"
    title = document.add_heading(name, 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    contact_values = [
        generated["contact"].get(field)
        for field in ("email", "phone", "location")
        if generated["contact"].get(field)
    ]
    if contact_values:
        contact = document.add_paragraph(" | ".join(contact_values))
        contact.alignment = WD_ALIGN_PARAGRAPH.CENTER
    role_heading = document.add_paragraph(generated["headline"])
    role_heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for section in generated["sections"]:
        document.add_heading(section["heading"], level=1)
        if "content" in section:
            document.add_paragraph(section["content"])
        for item in section.get("items", []):
            document.add_paragraph(item, style="List Bullet")
    document.add_heading("Tailoring notes", level=1)
    document.add_paragraph(generated["tailoring_note"])
    if generated["recommended_skills_to_learn"]:
        document.add_paragraph(
            "Recommended skills to learn (not represented as current experience): "
            + ", ".join(generated["recommended_skills_to_learn"])
        )
    output = BytesIO()
    document.save(output)
    output.seek(0)
    return output


@app.get("/")
def root():
    return {
        "message": "AI Workforce Intelligence API is running"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/resume/skills")
def extract_resume_skills(request: ResumeRequest):
    skills = extract_skills(request.resume_text)
    return {"skills": skills, "count": len(skills)}


@app.post("/resume/ats")
def resume_ats_compatibility(request: ResumeRequest):
    return analyze_ats_compatibility(request.resume_text)


@app.post("/resume/job-match")
def resume_job_match(request: JobMatchRequest):
    return match_resume_to_job(request.resume_text, request.job_description)


@app.post("/resume/keyword-analysis")
def resume_keyword_analysis(request: JobMatchRequest):
    return analyze_keyword_optimization(request.resume_text, request.job_description)


@app.post("/resume/quality")
def resume_quality(request: ResumeRequest):
    return analyze_resume_quality(request.resume_text)


@app.post("/resume/bullets")
def resume_bullets(request: ResumeRequest):
    return analyze_bullets(request.resume_text)


@app.post("/resume/roadmap")
def resume_roadmap(request: RoadmapRequest):
    return build_skill_gap_roadmap(request.resume_text, request.role)


@app.post("/resume/career-path")
def resume_career_path(request: ResumeRequest):
    return recommend_career_path(request.resume_text)


@app.post("/resume/interview-prep")
def resume_interview_prep(request: RoadmapRequest):
    return generate_interview_prep(request.resume_text, request.role)


@app.post("/resume/multi-job-match")
def resume_multi_job_match(request: MultiJobMatchRequest):
    return match_multiple_jobs(request.resume_text, request.jobs)


@app.post("/resume/linkedin")
def resume_linkedin(request: LinkedInRequest):
    return analyze_linkedin(request.resume_text, request.linkedin_text)


@app.post("/resume/evidence")
def resume_evidence(request: ResumeRequest):
    return check_resume_evidence(request.resume_text)


@app.post("/github/analyze")
def github_analyze(request: GitHubRequest):
    return analyze_github_repository(request.repository_url)


@app.post("/applications/track")
def applications_track(request: ApplicationTrackerRequest):
    return track_applications(request.applications)


@app.post("/career/copilot")
def career_copilot(request: CareerCopilotRequest):
    return answer_career_question(request.resume_text, request.question)


@app.post("/resume/versions/compare")
def resume_versions_compare(request: ResumeVersionsRequest):
    return compare_resume_versions(request.original_resume, request.updated_resume)


@app.post("/resume/generate")
def resume_generate(request: ResumeGenerationRequest):
    return generate_tailored_resume(request.resume_text, request.role)


@app.post("/resume/generate-docx")
def resume_generate_docx(request: ResumeGenerationRequest):
    generated = generate_tailored_resume(request.resume_text, request.role)
    document = create_resume_docx(generated)
    safe_role = re.sub(r"[^a-zA-Z0-9]+", "-", request.role.strip()).strip("-").lower() or "tailored"
    return StreamingResponse(
        document,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{safe_role}-resume.docx"'},
    )


@app.post("/jobs/recommendations")
def jobs_recommendations(request: JobRecommendationRequest):
    return recommend_jobs(request.resume_text, request.limit)


@app.post("/jobs/live-market")
def jobs_live_market(request: LiveJobMarketRequest):
    return analyze_live_job_market(request.role, request.location, request.limit)


@app.post("/resume/skill-gap")
def analyze_skill_gap(request: SkillGapRequest):
    resume_skills = set(extract_skills(request.resume_text))
    required_skills = list(dict.fromkeys(skill.strip().lower() for skill in request.required_skills))
    matched_skills = [skill for skill in required_skills if skill in resume_skills]
    missing_skills = [skill for skill in required_skills if skill not in resume_skills]
    match_percentage = round(len(matched_skills) / len(required_skills) * 100, 2)
    return {
        "resume_skills": sorted(resume_skills),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "match_percentage": match_percentage,
    }


@app.post("/resume/roles")
def predict_roles(request: ResumeRequest):
    resume_skills = set(extract_skills(request.resume_text))
    predictions = []
    for role, required_skills in ROLE_REQUIREMENTS.items():
        matched_skills = sorted(resume_skills & required_skills)
        score = round(len(matched_skills) / len(required_skills) * 100, 2)
        predictions.append({"role": role, "match_percentage": score, "matched_skills": matched_skills})
    predictions.sort(key=lambda prediction: prediction["match_percentage"], reverse=True)
    return {"predictions": predictions}


@app.post("/resume/ml-role")
def predict_role_with_ml(request: ResumeRequest):
    probabilities = ML_ROLE_MODEL.predict_proba([request.resume_text])[0]
    classes = ML_ROLE_MODEL.classes_
    ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
    return {
        "model": "tfidf-logistic-regression-starter",
        "predictions": [
            {"role": role, "confidence": round(float(confidence) * 100, 2)}
            for role, confidence in ranked[:3]
        ],
    }


@app.post("/learning/recommendations")
def learning_recommendations(request: LearningRequest):
    return {
        "query": request.query,
        "recommendations": retrieve_learning_recommendations(request.query, request.top_k),
    }


@app.post("/jobs/analyze")
def analyze_job_market(request: JobAnalysisRequest):
    skill_counts = {skill: 0 for skill in SKILL_PATTERNS}
    role_counts = {}
    for job in request.jobs:
        role_counts[job.title] = role_counts.get(job.title, 0) + 1
        for skill in extract_skills(job.description):
            skill_counts[skill] += 1
    demanded_skills = [
        {"skill": skill, "job_count": count}
        for skill, count in sorted(skill_counts.items(), key=lambda item: item[1], reverse=True)
        if count > 0
    ]
    return {
        "job_count": len(request.jobs),
        "role_counts": role_counts,
        "most_demanded_skills": demanded_skills,
    }


@app.post("/career/progress")
def career_progress(request: CareerProgressRequest):
    return calculate_career_progress(request.role, request.completed_skills)


def calculate_career_progress(role_name: str, completed_skill_names: list[str]):
    role = role_name.strip().lower()
    required_skills = ROLE_REQUIREMENTS.get(role)
    if required_skills is None:
        raise HTTPException(status_code=404, detail=f"Unknown role: {role_name}")
    completed_skills = sorted(set(skill.strip().lower() for skill in completed_skill_names) & required_skills)
    missing_skills = sorted(required_skills - set(completed_skills))
    completion_percentage = round(len(completed_skills) / len(required_skills) * 100, 2)
    recommendations = retrieve_learning_recommendations(" ".join(missing_skills), len(missing_skills)) if missing_skills else []
    return {
        "role": role,
        "completed_skills": completed_skills,
        "missing_skills": missing_skills,
        "completion_percentage": completion_percentage,
        "next_step": "Learn the missing skills" if missing_skills else "You have completed this role's skill requirements",
        "learning_recommendations": recommendations,
    }


@app.get("/career/progress")
def career_progress_from_browser(
    role: str,
    completed_skills: list[str] = Query(default=[]),
):
    return calculate_career_progress(role, completed_skills)


@app.post("/resume/upload")
async def upload_resume(file: UploadFile = File(...)):
    filename = (file.filename or "").lower()
    if not filename.endswith((".txt", ".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="Only .txt, .pdf, and .docx files are supported")

    content = await file.read()
    if filename.endswith(".txt"):
        resume_text = content.decode("utf-8-sig", errors="replace")
    elif filename.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(content))
        resume_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        try:
            from docx import Document
        except ImportError as error:
            raise HTTPException(status_code=500, detail="DOCX support is not installed") from error
        document = Document(BytesIO(content))
        resume_text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        for table in document.tables:
            for row in table.rows:
                resume_text += "\n" + " | ".join(cell.text for cell in row.cells)

    if not resume_text.strip():
        detail = "The uploaded resume has no readable text"
        if filename.endswith(".pdf"):
            detail += ". This may be a scanned PDF and require OCR."
        raise HTTPException(status_code=400, detail=detail)
    skills = extract_skills(resume_text)
    return {
        "filename": file.filename,
        "resume_text": resume_text,
        "skills": skills,
        "count": len(skills),
        "structured_resume": parse_resume(resume_text),
    }
         