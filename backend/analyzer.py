import json
import os
import re
import time
from typing import Any

import docx
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing in your .env file")

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]


class ATSResult(BaseModel):
    candidate_name: str
    job_title: str
    match_score: int
    matched_skills: list[str]
    missing_skills: list[str]
    experience_summary: str = Field(
        description="Total years of professional work experience formatted strictly as a short number string like '0 years (Fresher)', '2 years', '3.5 years', or '5+ years'."
    )
    ai_feedback: str


class BatchCandidateResult(BaseModel):
    candidate_index: int = Field(default=1)
    candidate_name: str = Field(default="Unknown Candidate")
    job_title: str = Field(default="Target Role")
    match_score: int = Field(default=0)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    experience_summary: str = Field(
        default="0 years (Fresher)",
        description="Total years of professional work experience formatted strictly as a short number string like '0 years (Fresher)', '2 years', '3.5 years', or '5+ years'.",
    )
    ai_feedback: str = Field(default="")


class BatchATSResponse(BaseModel):
    results: list[BatchCandidateResult] = Field(default_factory=list)


class InterviewQuestionItem(BaseModel):
    question: str = Field(
        description="A specific, role- and resume-grounded interview question with no fixed cap and no generic filler."
    )
    why_ask: str = Field(
        description="Short 'Why ask this?' note explaining what the recruiter learns from the candidate's answer."
    )


class InterviewQuestionsSet(BaseModel):
    basic: list[InterviewQuestionItem] = Field(default_factory=list)
    intermediate: list[InterviewQuestionItem] = Field(default_factory=list)
    advanced: list[InterviewQuestionItem] = Field(default_factory=list)


def _normalize_question_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    tokens = [t for t in cleaned.split() if len(t) > 2]
    return " ".join(tokens)


def _is_too_similar(candidate_key: str, seen_keys: list[str]) -> bool:
    if not candidate_key:
        return True
    cand_tokens = set(candidate_key.split())
    if not cand_tokens:
        return True

    for existing in seen_keys:
        if candidate_key == existing or candidate_key in existing or existing in candidate_key:
            return True
        ex_tokens = set(existing.split())
        overlap = len(cand_tokens & ex_tokens) / max(1, min(len(cand_tokens), len(ex_tokens)))
        if overlap >= 0.78:
            return True
    return False


def sanitize_interview_questions(raw_data: Any) -> dict[str, list[dict[str, str]]]:
    cleaned_set: dict[str, list[dict[str, str]]] = {
        "basic": [],
        "intermediate": [],
        "advanced": [],
    }
    if not isinstance(raw_data, dict):
        return cleaned_set

    seen_keys: list[str] = []
    for level in ("basic", "intermediate", "advanced"):
        items = raw_data.get(level)
        if not isinstance(items, list):
            continue
        for entry in items:
            if isinstance(entry, dict):
                question = str(entry.get("question") or "").strip()
                why_ask = str(entry.get("why_ask") or "").strip()
            else:
                question = str(entry or "").strip()
                why_ask = ""

            if not question:
                continue

            norm_key = _normalize_question_key(question)
            if _is_too_similar(norm_key, seen_keys):
                continue

            seen_keys.append(norm_key)
            cleaned_set[level].append({
                "question": question,
                "why_ask": why_ask or "Checks how well the candidate's experience aligns with this role requirement.",
            })

    return cleaned_set


def _fallback_interview_questions(resume_text: str, jd_text: str) -> dict[str, list[dict[str, str]]]:
    """Generate rich dynamic concept, rationale, and resume-grounded fallback questions."""
    combined = f"{jd_text or ''}\n{resume_text or ''}"
    combined_lower = combined.lower()

    is_ai_ml = bool(
        re.search(
            r"\b(ai|ml|machine learning|artificial intelligence|data science|deep learning|regression|classification|supervised|unsupervised|pandas|numpy|scikit-learn|sklearn|tensorflow|pytorch)\b",
            combined_lower,
        )
    )

    known_skills = [
        "Python", "Machine Learning", "Deep Learning", "Pandas", "NumPy",
        "Scikit-learn", "TensorFlow", "PyTorch", "SQL", "Linear Regression",
        "JavaScript", "TypeScript", "React", "React.js", "Node.js",
        "FastAPI", "Flask", "Django", "MySQL", "PostgreSQL", "MongoDB",
        "Git", "GitHub", "Docker", "AWS", "Azure", "Google Cloud", "REST APIs",
        "OOP", "Data Structures", "Algorithms", "HTML", "CSS",
    ]
    found_skills = [
        s for s in known_skills
        if re.search(rf"\b{re.escape(s)}\b", combined, flags=re.IGNORECASE)
    ]

    s1 = found_skills[0] if len(found_skills) >= 1 else ("Machine Learning" if is_ai_ml else "core role skills")
    s2 = found_skills[1] if len(found_skills) >= 2 else ("Python" if is_ai_ml else "application workflows")
    s3 = found_skills[2] if len(found_skills) >= 3 else ("SQL" if is_ai_ml else "system reliability")
    s4 = found_skills[3] if len(found_skills) >= 4 else "testing and debugging"

    first_line = next((ln.strip() for ln in (resume_text or "").splitlines() if ln.strip()), "your background")
    candidate_ref = first_line[:60] if len(first_line) <= 60 else "your listed projects"

    if is_ai_ml:
        return sanitize_interview_questions({
            "basic": [
                {
                    "question": "Why is Python used most widely for AI and ML compared to other languages like C++, Java, or R?",
                    "why_ask": "Checks whether the candidate understands Python's ML/data ecosystem, readability, and rapid experimentation benefits.",
                },
                {
                    "question": "What is supervised learning, and how does it differ from unsupervised learning?",
                    "why_ask": "Verifies understanding of labeled vs. unlabeled data and core problem framing.",
                },
                {
                    "question": "What is linear regression, and what are its key assumptions and limitations?",
                    "why_ask": "Tests foundational modeling knowledge and awareness of when a linear model fits or breaks.",
                },
                {
                    "question": f"How have you used {s1} or {s2} in {candidate_ref}?",
                    "why_ask": "Connects core ML/data concepts to hands-on work in the candidate's resume.",
                },
            ],
            "intermediate": [
                {
                    "question": "What is standardization in ML, when is it required, and why can unscaled features affect model training?",
                    "why_ask": "Evaluates feature preprocessing knowledge for distance-, gradient-, or regularization-based models.",
                },
                {
                    "question": "How do you split datasets, select evaluation metrics, and avoid data leakage or overfitting?",
                    "why_ask": "Checks practical validation discipline beyond raw training accuracy.",
                },
                {
                    "question": f"How would you handle missing values, noisy data, or class imbalance when working with {s2} and {s3}?",
                    "why_ask": "Assesses practical data-cleaning judgment on realistic datasets.",
                },
                {
                    "question": f"Walk through a project or workflow where you built or tuned a solution using {s1} and {s4}.",
                    "why_ask": "Evaluates end-to-end execution and iterative improvement on a concrete task.",
                },
            ],
            "advanced": [
                {
                    "question": "Suppose a deployed ML model performs well offline but degrades in production—how would you diagnose data drift, feature skew, or pipeline bugs?",
                    "why_ask": "Tests production troubleshooting, monitoring awareness, and root-cause analysis.",
                },
                {
                    "question": "When would you choose a simpler model like linear or logistic regression over a complex model or neural network, and why?",
                    "why_ask": "Checks model-selection trade-offs around latency, interpretability, data volume, and maintenance.",
                },
                {
                    "question": f"Looking at the role requirements versus {candidate_ref}, where are your biggest skill gaps and how would you close them quickly?",
                    "why_ask": "Gauges self-awareness, learning speed, and readiness to ramp up on unfamiliar requirements.",
                },
            ],
        })

    return sanitize_interview_questions({
        "basic": [
            {
                "question": f"Why is {s1} often chosen for this kind of work compared to alternative tools or approaches?",
                "why_ask": "Checks understanding of why a technology fits the problem rather than treating it as a buzzword.",
            },
            {
                "question": f"What are the core fundamentals of {s2} that someone needs to get right from day one?",
                "why_ask": "Verifies foundational grasp of essential concepts required by the job description.",
            },
            {
                "question": f"How did you use {s1} and {s2} in {candidate_ref}?",
                "why_ask": "Connects core skills directly to what the candidate listed on their resume.",
            },
            {
                "question": f"How would you explain {s3} and its purpose to a teammate who is new to it?",
                "why_ask": "Tests clarity of explanation and conceptual confidence.",
            },
        ],
        "intermediate": [
            {
                "question": f"Describe a real scenario where you combined {s1} and {s2}—what trade-offs did you make?",
                "why_ask": "Evaluates practical decision-making and how the candidate weighs trade-offs.",
            },
            {
                "question": f"How do you structure, test, and validate your work with {s3} and {s4} before shipping?",
                "why_ask": "Checks quality assurance habits, edge-case thinking, and reliability.",
            },
            {
                "question": f"What common mistakes or pitfalls do developers run into with {s1}, and how do you avoid them?",
                "why_ask": "Reveals hands-on experience beyond textbook tutorials.",
            },
        ],
        "advanced": [
            {
                "question": f"If a system using {s1} or {s2} slows down or fails in production, how do you isolate the bottleneck and fix the root cause?",
                "why_ask": "Tests deeper debugging methodology, systems thinking, and composure under pressure.",
            },
            {
                "question": f"When scaling a solution built with {s2} and {s3}, what architectural or performance trade-offs become critical?",
                "why_ask": "Assesses forward-looking design judgment as workload or data grows.",
            },
            {
                "question": f"Looking at the job description versus {candidate_ref}, what is your biggest gap and how would you ramp up in your first 30–60 days?",
                "why_ask": "Gauges self-awareness, adaptability, and onboarding readiness.",
            },
        ],
    })


def _parse_model_json(response: Any, schema_cls: type[BaseModel]) -> dict[str, Any]:
    if getattr(response, "parsed", None) is not None:
        parsed_obj = response.parsed
        if hasattr(parsed_obj, "model_dump"):
            return parsed_obj.model_dump()
        if isinstance(parsed_obj, dict):
            return parsed_obj

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise ValueError("Empty response text from Gemini model.")

    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    parsed_dict = json.loads(raw_text)
    validated = schema_cls.model_validate(parsed_dict)
    return validated.model_dump()


def generate_interview_questions(resume_text: str, jd_text: str) -> dict[str, list[dict[str, str]]]:
    """Generate deduplicated basic, intermediate, and advanced interview questions with 'Why ask this?' notes.

    Never raises: falls back to role/resume-grounded questions if generation or parsing fails.
    """
    empty_result: dict[str, list[dict[str, str]]] = {
        "basic": [],
        "intermediate": [],
        "advanced": [],
    }
    if not (resume_text or "").strip() or not (jd_text or "").strip():
        return empty_result

    prompt = f"""
    You are an experienced technical and hiring recruiter preparing a thorough set of tailored interview questions
    for a candidate based on BOTH the job description (JD) and the candidate's resume.

    Organize questions into three difficulty levels:
    - "basic": Core concepts, definitions, why a language/tool/approach is chosen over alternatives, and directly stated resume experience (aim for around 4–6 distinct questions when supported by the JD and resume).
    - "intermediate": Practical application, data/workflow handling, comparisons/trade-offs (e.g., why or when to use a specific technique or concept), and project execution (aim for around 4–6 distinct questions when supported).
    - "advanced": Deep problem-solving, design/modeling trade-offs, debugging production or edge-case issues, and closing role skill gaps (aim for around 3–5 distinct questions when supported).

    Guidelines:
    1. Generate a rich, well-rounded set of distinct questions across all three levels when the JD and resume provide enough topics—blending conceptual/"why/comparison" questions (such as why a tool or language is preferred over alternatives, or what key domain concepts mean and how they work) with questions grounded in the candidate's resume and JD.
    2. Avoid weak, generic, or repetitive questions, and do NOT repeat or rephrase the same question across or within levels.
    3. Every item MUST include both "question" and "why_ask" (a concise note explaining what the recruiter learns from the candidate's answer).
    4. Ground questions in the role's domain, required skills, and the candidate's resume.
    5. Never ask about protected or personal characteristics (such as age, marital status, religion, race, health, disability, pregnancy, or national origin) or make assumptions about the candidate.

    JOB DESCRIPTION:
    {jd_text}

    RESUME:
    {resume_text}
    """

    for model_name in MODEL_CANDIDATES:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "temperature": 0.2,
                        "response_mime_type": "application/json",
                        "response_schema": InterviewQuestionsSet,
                    },
                )
                parsed_data = _parse_model_json(response, InterviewQuestionsSet)
                sanitized = sanitize_interview_questions(parsed_data)
                if sanitized["basic"] or sanitized["intermediate"] or sanitized["advanced"]:
                    return sanitized
                break
            except ServerError as exc:
                if exc.code == 503 and attempt == 0:
                    time.sleep(1.0)
                    continue
                break
            except Exception:
                break

    return _fallback_interview_questions(resume_text=resume_text, jd_text=jd_text)


def extract_text_from_file(file_path: str) -> str:
    lower_path = file_path.lower()
    text = ""

    if lower_path.endswith(".pdf"):
        doc = pymupdf.open(file_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    elif lower_path.endswith(".docx"):
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            if para.text.strip():
                text += para.text + "\n"
    elif lower_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    else:
        raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")

    return text.strip()


def _fallback_single_evaluation(
    resume_text: str,
    jd_text: str,
    pass_threshold: int = 70,
    filename_hint: str = "",
) -> dict:
    jd_tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{1,}", jd_text or "")
        if len(tok) > 2
    }
    resume_tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{1,}", resume_text or "")
    }

    stop_words = {
        "with", "and", "the", "for", "are", "you", "your", "will", "have", "has",
        "that", "this", "from", "role", "team", "work", "experience", "skills",
        "required", "preferred", "strong", "ability", "knowledge", "using", "job",
    }
    key_terms = sorted(jd_tokens - stop_words)
    matched = [t for t in key_terms if t in resume_tokens][:10]
    missing = [t for t in key_terms if t not in resume_tokens][:10]

    total = len(matched) + len(missing)
    score = round((len(matched) / total) * 100) if total > 0 else 50
    score = max(0, min(100, int(score)))
    status = "PASS" if score >= pass_threshold else "REJECT"

    first_line = next((line.strip() for line in (resume_text or "").splitlines() if line.strip()), "")
    if filename_hint:
        candidate_name = filename_hint.rsplit(".", 1)[0].replace("_", " ").strip() or "Candidate"
    elif first_line and len(first_line) <= 70:
        candidate_name = first_line
    else:
        candidate_name = "Candidate"

    return {
        "candidate_name": candidate_name,
        "job_title": "Target Role",
        "match_score": score,
        "threshold_used": pass_threshold,
        "matched_skills": matched,
        "missing_skills": missing,
        "experience_summary": "0 years (Fresher)",
        "status": status,
        "ai_feedback": "Completed screening using direct skill-keyword matching because the model endpoint was temporarily busy.",
    }


def evaluate_resume(resume_text: str, jd_text: str, pass_threshold: int = 70) -> dict:
    prompt = f"""
    You are an expert recruiter and ATS (Applicant Tracking System).
    Compare the candidate's resume against the job description (JD).

    Strict Rules for Skill Extraction:
    1. Extract ONLY individual, atomic skills explicitly mentioned in the JD (for example, list "AWS", "Azure", and "Google Cloud" as separate items — NEVER group skills with slashes or parentheses like "Cloud platforms (AWS/Azure/GCP)").
    2. Match equivalent or related skills consistently (for example, PostgreSQL or MySQL matches SQL; React.js matches React).
    3. Do not include soft skills or generic phrases unless explicitly listed as required technical skills in the JD.
    4. Keep skill names consistent in casing and phrasing (for example, "Python", "JavaScript", "HTML", "CSS", "React.js", "SQL", "MySQL", "REST APIs", "Git", "GitHub", "OOP", "Data Structures", "Flask").
    5. For experience_summary, output ONLY total years of professional work experience as a short string like "0 years (Fresher)", "1 year", "2 years", or "5 years". Do NOT write a paragraph.
    6. Give concise, helpful ai_feedback explaining the candidate's fit and what to improve.

    JOB DESCRIPTION:
    {jd_text}

    RESUME:
    {resume_text}
    """

    response = None

    for model_name in MODEL_CANDIDATES:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "temperature": 0,
                        "response_mime_type": "application/json",
                        "response_schema": ATSResult,
                    },
                )
                break
            except ServerError as exc:
                if exc.code == 503 and attempt < 2:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                response = None
                break
            except Exception:
                response = None
                break
        if response is not None:
            break

    if response is None:
        return _fallback_single_evaluation(
            resume_text=resume_text,
            jd_text=jd_text,
            pass_threshold=pass_threshold,
        )

    try:
        data = _parse_model_json(response, ATSResult)
    except Exception:
        return _fallback_single_evaluation(
            resume_text=resume_text,
            jd_text=jd_text,
            pass_threshold=pass_threshold,
        )

    matched = data.get("matched_skills", [])
    missing = data.get("missing_skills", [])
    total_skills = len(matched) + len(missing)

    if total_skills > 0:
        score = round((len(matched) / total_skills) * 100)
    else:
        score = max(0, min(100, int(data.get("match_score", 0))))

    score = max(0, min(100, int(score)))
    data["match_score"] = score
    data["threshold_used"] = pass_threshold
    data["status"] = "PASS" if score >= pass_threshold else "REJECT"
    return data


def evaluate_resumes_batch(
    resumes: list[dict],
    jd_text: str,
    pass_threshold: int = 70,
) -> list[dict]:
    """Evaluate all uploaded resumes together in a single combined pass with safe fallback."""
    if not resumes:
        return []

    formatted_resumes = []
    for idx, item in enumerate(resumes, start=1):
        fname = item.get("filename") or f"Resume_{idx}"
        r_text = (item.get("resume_text") or "")[:12000]
        formatted_resumes.append(
            f"=== CANDIDATE {idx} (File: {fname}) ===\n{r_text}"
        )

    prompt = f"""
    You are an expert recruiter and ATS (Applicant Tracking System).
    Evaluate ALL provided resumes together against the same job description (JD).
    Return a result object in "results" for EVERY candidate from index 1 to {len(resumes)} with candidate_index set to 1..{len(resumes)}.

    Strict Rules for Skill Extraction:
    1. Extract ONLY individual, atomic skills explicitly mentioned in the JD (for example, list "AWS", "Azure", and "Google Cloud" as separate items — NEVER group skills with slashes or parentheses like "Cloud platforms (AWS/Azure/GCP)").
    2. Match equivalent or related skills consistently (for example, PostgreSQL or MySQL matches SQL; React.js matches React).
    3. Do not include soft skills or generic phrases unless explicitly listed as required technical skills in the JD.
    4. Keep skill names consistent in casing and phrasing (for example, "Python", "JavaScript", "HTML", "CSS", "React.js", "SQL", "MySQL", "REST APIs", "Git", "GitHub", "OOP", "Data Structures", "Flask").
    5. For experience_summary, output ONLY total years of professional work experience as a short string like "0 years (Fresher)", "1 year", "2 years", or "5 years". Do NOT write a paragraph.
    6. Give concise, helpful ai_feedback explaining each candidate's fit and what to improve.

    JOB DESCRIPTION:
    {(jd_text or '')[:12000]}

    ALL UPLOADED RESUMES TO EVALUATE TOGETHER:
    {chr(10).join(formatted_resumes)}
    """

    response = None

    for model_name in MODEL_CANDIDATES:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "temperature": 0,
                        "response_mime_type": "application/json",
                        "response_schema": BatchATSResponse,
                    },
                )
                break
            except ServerError as exc:
                if exc.code == 503 and attempt < 2:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                response = None
                break
            except Exception:
                response = None
                break
        if response is not None:
            break

    parsed_items: list[dict[str, Any]] = []
    if response is not None:
        try:
            parsed_data = _parse_model_json(response, BatchATSResponse)
            raw_list = parsed_data.get("results")
            if isinstance(raw_list, list):
                parsed_items = [x for x in raw_list if isinstance(x, dict)]
        except Exception:
            parsed_items = []

    by_index: dict[int, dict[str, Any]] = {}
    for item_obj in parsed_items:
        try:
            c_idx = int(item_obj.get("candidate_index", 0))
        except (TypeError, ValueError):
            c_idx = 0
        if c_idx >= 1 and c_idx not in by_index:
            by_index[c_idx] = item_obj

    final_results: list[dict] = []
    for idx, entry in enumerate(resumes, start=1):
        r_text = entry.get("resume_text") or ""
        fname = entry.get("filename") or ""
        matched_obj = by_index.get(idx) or (
            parsed_items[idx - 1] if idx - 1 < len(parsed_items) else None
        )

        if matched_obj:
            matched_skills = matched_obj.get("matched_skills") or []
            missing_skills = matched_obj.get("missing_skills") or []
            total_skills = len(matched_skills) + len(missing_skills)
            if total_skills > 0:
                score = round((len(matched_skills) / total_skills) * 100)
            else:
                score = max(0, min(100, int(matched_obj.get("match_score", 0))))
            score = max(0, min(100, int(score)))

            final_results.append({
                "candidate_name": (matched_obj.get("candidate_name") or "").strip()
                or (fname.rsplit(".", 1)[0].replace("_", " ").strip() if fname else f"Candidate {idx}"),
                "job_title": (matched_obj.get("job_title") or "Target Role").strip(),
                "match_score": score,
                "threshold_used": pass_threshold,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "experience_summary": (matched_obj.get("experience_summary") or "0 years (Fresher)").strip(),
                "status": "PASS" if score >= pass_threshold else "REJECT",
                "ai_feedback": (matched_obj.get("ai_feedback") or "").strip(),
            })
        else:
            final_results.append(
                _fallback_single_evaluation(
                    resume_text=r_text,
                    jd_text=jd_text,
                    pass_threshold=pass_threshold,
                    filename_hint=fname,
                )
            )

    return final_results