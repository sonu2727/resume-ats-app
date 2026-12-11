import hashlib
import hmac
import os
from pathlib import Path
import shutil
import smtplib
import ssl
import traceback
import uuid
from datetime import timedelta
from email.message import EmailMessage
from typing import Any, Optional
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from analyzer import (
    evaluate_resume,
    evaluate_resumes_batch,
    extract_text_from_file,
    generate_interview_questions,
    sanitize_interview_questions,
)
from auth import create_access_token, decode_access_token, hash_password, verify_password
from database import Base, engine, ensure_interview_questions_column, get_db
from interview_questions import generate_jd_questions
from models import ResumeScan, User

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

FRONTEND_HTML = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
PASSWORD_RESET_EXPIRE_MINUTES = 30

USED_RESET_JTIS: set[str] = set()

Base.metadata.create_all(bind=engine)
ensure_interview_questions_column(engine)

UPLOAD_DIR = "uploads/resumes"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

app = FastAPI(title="Resume ATS Screening API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SignupRequest(BaseModel):
    full_name: str
    email: EmailStr
    password: str
    role: str = "recruiter"


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class GoogleLoginRequest(BaseModel):
    credential: str
    role: str = "recruiter"


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str


def _normalize_question_item(item: Any, default_difficulty: str) -> Optional[dict[str, str]]:
    if isinstance(item, str):
        q_text = item.strip()
        if not q_text:
            return None
        return {
            "difficulty": default_difficulty,
            "skill": "General",
            "question": q_text,
        }
    if isinstance(item, dict):
        q_text = str(item.get("question") or item.get("q") or "").strip()
        if not q_text:
            return None
        diff = str(item.get("difficulty") or default_difficulty).strip() or default_difficulty
        skill = str(item.get("skill") or item.get("topic") or "General").strip() or "General"
        return {
            "difficulty": diff,
            "skill": skill,
            "question": q_text,
        }
    return None


def _merge_question_buckets(
    primary: dict[str, list[dict[str, str]]],
    jd_items: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    buckets: dict[str, list[dict[str, str]]] = {
        "basic": [],
        "intermediate": [],
        "advanced": [],
    }
    seen_questions: set[str] = set()

    level_defaults = {
        "basic": "Easy",
        "intermediate": "Intermediate",
        "advanced": "Hard",
    }

    for level in ("basic", "intermediate", "advanced"):
        raw_list = primary.get(level) if isinstance(primary, dict) else []
        if not isinstance(raw_list, list):
            continue
        for raw_item in raw_list:
            norm = _normalize_question_item(raw_item, level_defaults[level])
            if not norm:
                continue
            key = norm["question"].lower()
            if key not in seen_questions:
                seen_questions.add(key)
                buckets[level].append(norm)

    for raw_item in jd_items:
        norm = _normalize_question_item(raw_item, "Easy")
        if not norm:
            continue
        key = norm["question"].lower()
        if key in seen_questions:
            continue
        seen_questions.add(key)

        diff_lower = norm["difficulty"].lower()
        if diff_lower in {"hard", "advanced"}:
            norm["difficulty"] = "Hard"
            buckets["advanced"].append(norm)
        elif diff_lower in {"medium", "intermediate"}:
            norm["difficulty"] = "Intermediate"
            buckets["intermediate"].append(norm)
        else:
            norm["difficulty"] = "Easy"
            buckets["basic"].append(norm)

    return buckets


def _has_any_questions(questions: Any) -> bool:
    if not isinstance(questions, dict):
        return False
    return any(
        isinstance(questions.get(level), list) and len(questions.get(level)) > 0
        for level in ("basic", "intermediate", "advanced")
    )


def _safe_generate_interview_questions(resume_text: str, jd_text: str) -> dict[str, list[dict[str, str]]]:
    sanitized_analyzer: dict[str, list[dict[str, str]]] = {
        "basic": [],
        "intermediate": [],
        "advanced": [],
    }
    try:
        raw_questions = generate_interview_questions(resume_text=resume_text, jd_text=jd_text)
        cleaned = sanitize_interview_questions(raw_questions)
        if isinstance(cleaned, dict):
            for level in ("basic", "intermediate", "advanced"):
                lvl_items = cleaned.get(level)
                if isinstance(lvl_items, list):
                    for item in lvl_items:
                        norm = _normalize_question_item(
                            item,
                            "Easy" if level == "basic" else ("Intermediate" if level == "intermediate" else "Hard"),
                        )
                        if norm:
                            sanitized_analyzer[level].append(norm)
    except Exception as exc:
        print("INTERVIEW QUESTIONS WARNING:", repr(exc))

    jd_questions: list[dict[str, str]] = []
    try:
        jd_questions = generate_jd_questions(jd_text or "")
    except Exception as exc:
        print("JD QUESTION BANK WARNING:", repr(exc))

    return _merge_question_buckets(sanitized_analyzer, jd_questions)


def ensure_scan_has_questions(
    scan_record: ResumeScan,
    db: Session,
    resume_text_fallback: Optional[str] = None,
) -> dict[str, list[dict[str, str]]]:
    existing_raw = sanitize_interview_questions(scan_record.interview_questions)
    existing_norm: dict[str, list[dict[str, str]]] = {
        "basic": [],
        "intermediate": [],
        "advanced": [],
    }
    if isinstance(existing_raw, dict):
        for level in ("basic", "intermediate", "advanced"):
            items = existing_raw.get(level)
            if isinstance(items, list):
                for item in items:
                    norm = _normalize_question_item(
                        item,
                        "Easy" if level == "basic" else ("Intermediate" if level == "intermediate" else "Hard"),
                    )
                    if norm:
                        existing_norm[level].append(norm)

    # Refresh if empty or if JD-specific questions haven't been merged yet
    jd_items: list[dict[str, str]] = []
    try:
        jd_items = generate_jd_questions(scan_record.jd_text or "")
    except Exception:
        jd_items = []

    merged = _merge_question_buckets(existing_norm, jd_items)
    if _has_any_questions(merged):
        if merged != existing_norm or scan_record.interview_questions != merged:
            scan_record.interview_questions = merged
            db.commit()
            db.refresh(scan_record)
        return merged

    resume_text = (resume_text_fallback or "").strip()
    if not resume_text and scan_record.resume_file_path and os.path.exists(scan_record.resume_file_path):
        try:
            resume_text = extract_text_from_file(scan_record.resume_file_path).strip()
        except Exception:
            resume_text = ""

    if not resume_text:
        matched = ", ".join(scan_record.matched_skills or [])
        missing = ", ".join(scan_record.missing_skills or [])
        resume_text = (
            f"Candidate: {scan_record.candidate_name or 'Candidate'}\n"
            f"Target Role: {scan_record.job_title or 'Target Role'}\n"
            f"Experience: {scan_record.experience_summary or 'Not specified'}\n"
            f"Matched Skills: {matched or 'None'}\n"
            f"Missing Skills: {missing or 'None'}\n"
            f"Summary: {scan_record.ai_feedback or ''}"
        ).strip()

    generated = _safe_generate_interview_questions(resume_text=resume_text, jd_text=scan_record.jd_text or "")
    scan_record.interview_questions = generated
    db.commit()
    db.refresh(scan_record)
    return generated


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> User:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    token = authorization.split(" ", 1)[1].strip()
    payload = decode_access_token(token)
    if not payload or "user_id" not in payload or payload.get("purpose") == "password_reset":
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user = db.query(User).filter(User.id == payload["user_id"]).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    return user


def save_uploaded_file(upload_file: UploadFile, folder: str) -> str:
    ext = os.path.splitext(upload_file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT",
        )

    unique_name = f"{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(folder, unique_name)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    return file_path


def compute_scan_fingerprint(resume_text: str, jd_text: str) -> str:
    payload = f"{resume_text.strip()}\n---\n{jd_text.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cleanup_resume_file_if_unused(file_path: Optional[str], db: Session) -> None:
    if not file_path:
        return
    still_referenced = (
        db.query(ResumeScan).filter(ResumeScan.resume_file_path == file_path).first() is not None
    )
    if not still_referenced and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass


def classify_candidate_tier(score: int, pass_threshold: int) -> str:
    medium_floor = max(0, pass_threshold - 20)
    if score >= pass_threshold:
        return "Strong"
    if score >= medium_floor:
        return "Medium"
    return "Weak"


def find_cached_scan(
    db: Session,
    user_id: int,
    final_jd_text: str,
    fingerprint: str,
    file_text_cache: dict[str, str],
) -> Optional[ResumeScan]:
    previous_scans = (
        db.query(ResumeScan)
        .filter(
            ResumeScan.user_id == user_id,
            ResumeScan.jd_text == final_jd_text,
        )
        .order_by(ResumeScan.id.desc())
        .limit(50)
        .all()
    )

    for prev in previous_scans:
        path = prev.resume_file_path
        if not path or not os.path.exists(path):
            continue
        try:
            if path not in file_text_cache:
                file_text_cache[path] = extract_text_from_file(path)
            prev_resume_text = file_text_cache[path]
            if compute_scan_fingerprint(prev_resume_text, prev.jd_text) == fingerprint:
                return prev
        except Exception:
            continue

    return None


def build_scan_record_from_cache(
    cached_scan: ResumeScan,
    user_id: int,
    resume_path: str,
    final_jd_text: str,
    pass_threshold: int,
    db: Optional[Session] = None,
    resume_text: Optional[str] = None,
) -> ResumeScan:
    matched_skills = cached_scan.matched_skills or []
    missing_skills = cached_scan.missing_skills or []
    total_skills = len(matched_skills) + len(missing_skills)
    score = (
        round((len(matched_skills) / total_skills) * 100)
        if total_skills > 0
        else cached_scan.match_score
    )
    score = max(0, min(100, int(score)))
    status_label = "PASS" if score >= pass_threshold else "REJECT"

    questions = sanitize_interview_questions(cached_scan.interview_questions)
    if not _has_any_questions(questions):
        if db is not None:
            questions = ensure_scan_has_questions(cached_scan, db, resume_text_fallback=resume_text)
        else:
            questions = _safe_generate_interview_questions(
                resume_text=resume_text or "",
                jd_text=final_jd_text,
            )

    return ResumeScan(
        user_id=user_id,
        candidate_name=cached_scan.candidate_name,
        job_title=cached_scan.job_title,
        resume_file_path=resume_path,
        jd_text=final_jd_text,
        match_score=score,
        threshold_used=pass_threshold,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        experience_summary=cached_scan.experience_summary,
        status=status_label,
        ai_feedback=cached_scan.ai_feedback,
        interview_questions=questions,
    )


def build_scan_record_from_result(
    result: dict,
    user_id: int,
    resume_path: str,
    final_jd_text: str,
    pass_threshold: int,
    interview_questions: Optional[dict[str, list[dict[str, str]]]] = None,
) -> ResumeScan:
    questions = sanitize_interview_questions(
        interview_questions if interview_questions is not None else result.get("interview_questions")
    )
    return ResumeScan(
        user_id=user_id,
        candidate_name=result.get("candidate_name") or "Unknown Candidate",
        job_title=result.get("job_title") or "Target Role",
        resume_file_path=resume_path,
        jd_text=final_jd_text,
        match_score=result["match_score"],
        threshold_used=pass_threshold,
        matched_skills=result.get("matched_skills", []),
        missing_skills=result.get("missing_skills", []),
        experience_summary=result.get("experience_summary", ""),
        status=result["status"],
        ai_feedback=result.get("ai_feedback", ""),
        interview_questions=questions,
    )


def serialize_scan_response(
    scan_record: ResumeScan,
    pass_threshold: int,
    filename: Optional[str] = None,
) -> dict:
    payload = {
        "id": scan_record.id,
        "candidate_name": scan_record.candidate_name,
        "job_title": scan_record.job_title,
        "match_score": scan_record.match_score,
        "threshold_used": scan_record.threshold_used,
        "matched_skills": scan_record.matched_skills,
        "missing_skills": scan_record.missing_skills,
        "experience_summary": scan_record.experience_summary,
        "status": scan_record.status,
        "tier": classify_candidate_tier(scan_record.match_score, pass_threshold),
        "ai_feedback": scan_record.ai_feedback,
        "interview_questions": sanitize_interview_questions(scan_record.interview_questions),
        "created_at": scan_record.created_at.isoformat(),
    }
    if filename is not None:
        payload["filename"] = filename
    return payload


@app.get("/")
def root():
    if FRONTEND_HTML.exists():
        return FileResponse(FRONTEND_HTML)
    return {"status": "ok", "message": "Resume ATS backend is running"}


@app.post("/signup")
def signup(req: SignupRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == req.email.lower()).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email is already registered")

    role = req.role.lower() if req.role.lower() in {"recruiter", "candidate"} else "recruiter"
    new_user = User(
        full_name=req.full_name.strip(),
        email=req.email.lower().strip(),
        password_hash=hash_password(req.password),
        role=role,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    token = create_access_token({"user_id": new_user.id, "role": new_user.role})
    return {
        "message": "Account created successfully",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": new_user.id,
            "full_name": new_user.full_name,
            "email": new_user.email,
            "role": new_user.role,
        },
    }


@app.post("/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email.lower().strip()).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_access_token({"user_id": user.id, "role": user.role})
    return {
        "message": "Login successful",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": user.role,
        },
    }


def _password_reset_mail_settings():
    required = {
        "SMTP_HOST": os.getenv("SMTP_HOST", "").strip(),
        "SMTP_PORT": os.getenv("SMTP_PORT", "").strip(),
        "SMTP_USERNAME": os.getenv("SMTP_USERNAME", "").strip(),
        "SMTP_PASSWORD": os.getenv("SMTP_PASSWORD", "").replace(" ", "").strip(),
        "SMTP_FROM_EMAIL": os.getenv("SMTP_FROM_EMAIL", "").strip(),
    }
    if not all(required.values()):
        return None
    try:
        required["SMTP_PORT"] = int(required["SMTP_PORT"])
    except ValueError:
        return None
    return required


def _send_via_starttls(settings: dict, message: EmailMessage) -> None:
    context = ssl.create_default_context()
    with smtplib.SMTP(settings["SMTP_HOST"], settings["SMTP_PORT"], timeout=15) as smtp:
        smtp.ehlo()
        smtp.starttls(context=context)
        smtp.ehlo()
        smtp.login(settings["SMTP_USERNAME"], settings["SMTP_PASSWORD"])
        smtp.send_message(message)


def _send_via_ssl(settings: dict, message: EmailMessage, ssl_port: int = 465) -> None:
    context = ssl.create_default_context()
    with smtplib.SMTP_SSL(settings["SMTP_HOST"], ssl_port, timeout=15, context=context) as smtp:
        smtp.ehlo()
        smtp.login(settings["SMTP_USERNAME"], settings["SMTP_PASSWORD"])
        smtp.send_message(message)


def _send_password_reset_email(recipient: str, reset_url: str) -> None:
    settings = _password_reset_mail_settings()
    if not settings:
        raise HTTPException(
            status_code=503,
            detail="Password reset email is not configured. Set SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD, and SMTP_FROM_EMAIL in backend/.env.",
        )

    message = EmailMessage()
    message["Subject"] = "Reset your Resume ATS password"
    message["From"] = settings["SMTP_FROM_EMAIL"]
    message["To"] = recipient
    message.set_content(
        "We received a request to reset your Resume ATS password.\n\n"
        f"Open this link within {PASSWORD_RESET_EXPIRE_MINUTES} minutes to choose a new password:\n"
        f"{reset_url}\n\n"
        "If you did not request this, you can ignore this email."
    )

    use_ssl_explicitly = os.getenv("SMTP_USE_SSL", "").strip().lower() in {"1", "true", "yes"}
    print(
        f"SMTP ATTEMPT: host={settings['SMTP_HOST']} port={settings['SMTP_PORT']} "
        f"user={settings['SMTP_USERNAME']} pw_len={len(settings['SMTP_PASSWORD'])} ssl={use_ssl_explicitly}"
    )

    try:
        if use_ssl_explicitly or settings["SMTP_PORT"] == 465:
            _send_via_ssl(settings, message, ssl_port=settings["SMTP_PORT"])
        else:
            try:
                _send_via_starttls(settings, message)
            except (OSError, smtplib.SMTPException) as starttls_exc:
                print(
                    f"SMTP STARTTLS ({settings['SMTP_HOST']}:{settings['SMTP_PORT']}) failed: {repr(starttls_exc)}; "
                    f"retrying via SMTP_SSL on port 465..."
                )
                _send_via_ssl(settings, message, ssl_port=465)
    except (OSError, smtplib.SMTPException) as exc:
        print(f"SMTP ERROR for {settings['SMTP_USERNAME']}:", repr(exc))
        traceback.print_exc()
        raise HTTPException(
            status_code=502,
            detail="Could not send the password reset email. Check the SMTP settings.",
        ) from exc


@app.post("/auth/forgot-password")
def forgot_password(req: ForgotPasswordRequest, db: Session = Depends(get_db)):
    if not _password_reset_mail_settings():
        raise HTTPException(
            status_code=503,
            detail="Password reset email is not configured. Set SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD, and SMTP_FROM_EMAIL in backend/.env.",
        )

    email = str(req.email).lower().strip()
    user = db.query(User).filter(User.email == email).first()
    if user:
        password_fingerprint = hashlib.sha256(user.password_hash.encode("utf-8")).hexdigest()
        unique_jti = uuid.uuid4().hex
        reset_token = create_access_token(
            {
                "purpose": "password_reset",
                "jti": unique_jti,
                "nonce": uuid.uuid4().hex,
                "user_id": user.id,
                "password_fingerprint": password_fingerprint,
            },
            expires_delta=timedelta(minutes=PASSWORD_RESET_EXPIRE_MINUTES),
        )
        frontend_url = os.getenv("PASSWORD_RESET_URL", "http://127.0.0.1:8000/").strip()
        reset_url = f"{frontend_url}#reset_token={quote(reset_token)}"
        _send_password_reset_email(user.email, reset_url)

    return {"message": "If an account exists for that email, a password reset link has been sent."}


@app.post("/auth/reset-password")
def reset_password(req: ResetPasswordRequest, db: Session = Depends(get_db)):
    password_bytes = req.new_password.encode("utf-8")
    if len(password_bytes) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters long.")
    if len(password_bytes) > 72:
        raise HTTPException(status_code=400, detail="Password must be no more than 72 UTF-8 bytes.")

    payload = decode_access_token(req.token)
    if not payload or payload.get("purpose") != "password_reset":
        raise HTTPException(status_code=400, detail="This reset link is invalid or expired. Request a new one.")

    jti = payload.get("jti")
    if not jti or jti in USED_RESET_JTIS:
        raise HTTPException(status_code=400, detail="This reset link has already been used. Request a new one.")

    user = db.query(User).filter(User.id == payload.get("user_id")).first()
    if not user:
        raise HTTPException(status_code=400, detail="This reset link is invalid or expired. Request a new one.")

    old_password_hash = user.password_hash
    expected_fingerprint = hashlib.sha256(old_password_hash.encode("utf-8")).hexdigest()
    supplied_fingerprint = payload.get("password_fingerprint", "")
    if not hmac.compare_digest(expected_fingerprint, supplied_fingerprint):
        raise HTTPException(status_code=400, detail="This reset link has already been used. Request a new one.")

    updated = (
        db.query(User)
        .filter(User.id == user.id, User.password_hash == old_password_hash)
        .update({User.password_hash: hash_password(req.new_password)}, synchronize_session=False)
    )
    if updated != 1:
        raise HTTPException(status_code=400, detail="This reset link has already been used. Request a new one.")

    USED_RESET_JTIS.add(jti)
    db.commit()
    return {"message": "Password reset successfully. You can now log in with your new password."}


@app.post("/auth/google")
def auth_google(req: GoogleLoginRequest, db: Session = Depends(get_db)):
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_CLIENT_ID is not configured on the server",
        )

    try:
        id_info = id_token.verify_oauth2_token(
            req.credential,
            google_requests.Request(),
            GOOGLE_CLIENT_ID,
        )
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired Google token")

    email = (id_info.get("email") or "").lower().strip()
    if not email or not id_info.get("email_verified", False):
        raise HTTPException(status_code=401, detail="Google account email is not verified")

    full_name = (id_info.get("name") or email.split("@")[0]).strip()
    role = req.role.lower() if req.role.lower() in {"recruiter", "candidate"} else "recruiter"

    user = db.query(User).filter(User.email == email).first()
    if not user:
        user = User(
            full_name=full_name,
            email=email,
            password_hash=hash_password(uuid.uuid4().hex),
            role=role,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

    token = create_access_token({"user_id": user.id, "role": user.role})
    return {
        "message": "Google login successful",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": user.role,
        },
    }


@app.post("/scan-resume")
def scan_resume(
    resume_file: UploadFile = File(...),
    jd_text: Optional[str] = Form(default=None),
    jd_file: Optional[UploadFile] = File(default=None),
    pass_threshold: int = Form(default=70),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    jd_temp_path: Optional[str] = None
    resume_path: Optional[str] = None
    scan_saved = False

    try:
        final_jd_text = (jd_text or "").strip()
        if not final_jd_text and jd_file and jd_file.filename:
            jd_temp_path = save_uploaded_file(jd_file, UPLOAD_DIR)
            final_jd_text = extract_text_from_file(jd_temp_path).strip()

        if not final_jd_text:
            raise HTTPException(
                status_code=400,
                detail="Provide job description text or upload a JD file",
            )

        resume_path = save_uploaded_file(resume_file, UPLOAD_DIR)
        resume_text = extract_text_from_file(resume_path)
        if not resume_text:
            raise HTTPException(status_code=400, detail="Could not extract text from resume")

        fingerprint = compute_scan_fingerprint(resume_text, final_jd_text)
        file_text_cache: dict[str, str] = {resume_path: resume_text}
        cached_scan = find_cached_scan(
            db, current_user.id, final_jd_text, fingerprint, file_text_cache
        )

        if cached_scan:
            scan_record = build_scan_record_from_cache(
                cached_scan=cached_scan,
                user_id=current_user.id,
                resume_path=resume_path,
                final_jd_text=final_jd_text,
                pass_threshold=pass_threshold,
                db=db,
                resume_text=resume_text,
            )
        else:
            result = evaluate_resume(
                resume_text=resume_text,
                jd_text=final_jd_text,
                pass_threshold=pass_threshold,
            )
            questions = (
                _safe_generate_interview_questions(resume_text=resume_text, jd_text=final_jd_text)
                if current_user.role == "recruiter"
                else {"basic": [], "intermediate": [], "advanced": []}
            )
            scan_record = build_scan_record_from_result(
                result=result,
                user_id=current_user.id,
                resume_path=resume_path,
                final_jd_text=final_jd_text,
                pass_threshold=pass_threshold,
                interview_questions=questions,
            )

        db.add(scan_record)
        db.commit()
        db.refresh(scan_record)
        scan_saved = True

        return serialize_scan_response(scan_record, pass_threshold)
    finally:
        if jd_temp_path and os.path.exists(jd_temp_path):
            os.remove(jd_temp_path)
        if not scan_saved and resume_path and os.path.exists(resume_path):
            os.remove(resume_path)


@app.post("/scan-resumes/bulk")
def scan_resumes_bulk(
    resume_files: list[UploadFile] = File(...),
    jd_text: Optional[str] = Form(default=None),
    jd_file: Optional[UploadFile] = File(default=None),
    pass_threshold: int = Form(default=70),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not resume_files:
        raise HTTPException(status_code=400, detail="Upload at least one resume file")

    jd_temp_path: Optional[str] = None

    try:
        final_jd_text = (jd_text or "").strip()
        if not final_jd_text and jd_file and jd_file.filename:
            jd_temp_path = save_uploaded_file(jd_file, UPLOAD_DIR)
            final_jd_text = extract_text_from_file(jd_temp_path).strip()

        if not final_jd_text:
            raise HTTPException(
                status_code=400,
                detail="Provide job description text or upload a JD file",
            )

        grouped = {"Strong": [], "Medium": [], "Weak": []}
        errors: list[dict] = []
        file_text_cache: dict[str, str] = {}
        pending_batch_entries: list[dict] = []

        for upload in resume_files:
            resume_path: Optional[str] = None
            try:
                resume_path = save_uploaded_file(upload, UPLOAD_DIR)
                resume_text = extract_text_from_file(resume_path)
                if not resume_text:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Could not extract text from '{upload.filename}'",
                    )

                file_text_cache[resume_path] = resume_text
                fingerprint = compute_scan_fingerprint(resume_text, final_jd_text)
                cached_scan = find_cached_scan(
                    db, current_user.id, final_jd_text, fingerprint, file_text_cache
                )

                entry = {
                    "filename": upload.filename or "unknown",
                    "resume_path": resume_path,
                    "resume_text": resume_text,
                }

                if cached_scan:
                    scan_record = build_scan_record_from_cache(
                        cached_scan=cached_scan,
                        user_id=current_user.id,
                        resume_path=resume_path,
                        final_jd_text=final_jd_text,
                        pass_threshold=pass_threshold,
                        db=db,
                        resume_text=resume_text,
                    )
                    db.add(scan_record)
                    db.commit()
                    db.refresh(scan_record)

                    item = serialize_scan_response(
                        scan_record, pass_threshold, filename=entry["filename"]
                    )
                    grouped[item["tier"]].append(item)
                else:
                    pending_batch_entries.append(entry)
            except HTTPException as exc:
                db.rollback()
                if resume_path and os.path.exists(resume_path):
                    os.remove(resume_path)
                errors.append({"filename": upload.filename or "unknown", "error": exc.detail})
            except Exception as exc:
                db.rollback()
                if resume_path and os.path.exists(resume_path):
                    os.remove(resume_path)
                errors.append({"filename": upload.filename or "unknown", "error": str(exc)})

        if pending_batch_entries:
            batch_results = evaluate_resumes_batch(
                resumes=pending_batch_entries,
                jd_text=final_jd_text,
                pass_threshold=pass_threshold,
            )

            for entry, result in zip(pending_batch_entries, batch_results):
                try:
                    questions = (
                        _safe_generate_interview_questions(
                            resume_text=entry["resume_text"],
                            jd_text=final_jd_text,
                        )
                        if current_user.role == "recruiter"
                        else {"basic": [], "intermediate": [], "advanced": []}
                    )
                    scan_record = build_scan_record_from_result(
                        result=result,
                        user_id=current_user.id,
                        resume_path=entry["resume_path"],
                        final_jd_text=final_jd_text,
                        pass_threshold=pass_threshold,
                        interview_questions=questions,
                    )
                    db.add(scan_record)
                    db.commit()
                    db.refresh(scan_record)

                    item = serialize_scan_response(
                        scan_record, pass_threshold, filename=entry["filename"]
                    )
                    grouped[item["tier"]].append(item)
                except Exception as exc:
                    db.rollback()
                    if os.path.exists(entry["resume_path"]):
                        os.remove(entry["resume_path"])
                    errors.append({"filename": entry["filename"], "error": str(exc)})

        for bucket in grouped.values():
            bucket.sort(key=lambda c: c["match_score"], reverse=True)

        return {
            "pass_threshold": pass_threshold,
            "medium_floor": max(0, pass_threshold - 20),
            "counts": {
                "strong": len(grouped["Strong"]),
                "medium": len(grouped["Medium"]),
                "weak": len(grouped["Weak"]),
                "errors": len(errors),
            },
            "strong": grouped["Strong"],
            "medium": grouped["Medium"],
            "weak": grouped["Weak"],
            "errors": errors,
        }
    finally:
        if jd_temp_path and os.path.exists(jd_temp_path):
            os.remove(jd_temp_path)


@app.get("/history")
def get_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(ResumeScan)
    if current_user.role != "recruiter":
        query = query.filter(ResumeScan.user_id == current_user.id)

    scans = query.order_by(ResumeScan.created_at.desc()).all()
    payload = []
    for s in scans:
        questions = (
            ensure_scan_has_questions(s, db)
            if current_user.role == "recruiter"
            else sanitize_interview_questions(s.interview_questions)
        )
        payload.append(
            {
                "id": s.id,
                "candidate_name": s.candidate_name,
                "job_title": s.job_title,
                "match_score": s.match_score,
                "threshold_used": s.threshold_used,
                "matched_skills": s.matched_skills,
                "missing_skills": s.missing_skills,
                "experience_summary": s.experience_summary,
                "status": s.status,
                "ai_feedback": s.ai_feedback,
                "interview_questions": questions,
                "created_at": s.created_at.isoformat(),
            }
        )
    return payload


@app.delete("/history/{scan_id}")
def delete_scan_item(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = db.query(ResumeScan).filter(ResumeScan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan record not found")

    if current_user.role != "recruiter" and scan.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to delete this scan")

    file_path = scan.resume_file_path
    db.delete(scan)
    db.commit()
    cleanup_resume_file_if_unused(file_path, db)

    return {"message": "Scan deleted successfully", "id": scan_id}


@app.delete("/history")
def delete_all_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(ResumeScan)
    if current_user.role != "recruiter":
        query = query.filter(ResumeScan.user_id == current_user.id)

    scans = query.all()
    file_paths = {s.resume_file_path for s in scans if s.resume_file_path}

    deleted_count = 0
    for scan in scans:
        db.delete(scan)
        deleted_count += 1

    db.commit()

    for path in file_paths:
        cleanup_resume_file_if_unused(path, db)

    return {"message": "History deleted successfully", "deleted_count": deleted_count}