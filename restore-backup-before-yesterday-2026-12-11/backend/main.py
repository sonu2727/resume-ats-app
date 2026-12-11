from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import hmac
import json
import os
from pathlib import Path
import shutil
import smtplib
import sqlite3
import ssl
import traceback
import uuid
from datetime import datetime, timedelta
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
    recalculate_match_from_evidence,
    extract_text_from_file,
    filter_interview_questions_for_jd,
    generate_interview_questions,
    sanitize_interview_questions,
)
from auth import create_access_token, decode_access_token, hash_password, verify_password
from database import Base, engine, ensure_interview_questions_column, ensure_screening_evidence_columns, get_db
from models import ResumeScan, User

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

FRONTEND_HTML = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
PASSWORD_RESET_EXPIRE_MINUTES = 30

USED_RESET_JTIS: set[str] = set()

Base.metadata.create_all(bind=engine)
ensure_interview_questions_column(engine)
ensure_screening_evidence_columns(engine)

UPLOAD_DIR = "uploads/resumes"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_BULK_WORKERS = 4


def _is_recruiter_role(role: Any) -> bool:
    normalized = "".join(character for character in str(role or "").casefold() if character.isalnum())
    return normalized in {"recruiter", "hr", "humanresources", "recruiterhr", "hrrecruiter"}


def _canonical_role(role: Any) -> str:
    normalized = "".join(character for character in str(role or "").casefold() if character.isalnum())
    return "candidate" if normalized == "candidate" else "recruiter"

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


def _has_any_questions(questions: Any) -> bool:
    if not isinstance(questions, dict):
        return False
    return any(
        isinstance(questions.get(level), list) and len(questions.get(level)) > 0
        for level in ("basic", "intermediate", "advanced")
    )


def _has_complete_answer_guides(questions: Any) -> bool:
    if not _has_any_questions(questions):
        return False
    items = [
        item
        for level in ("basic", "intermediate", "advanced")
        for item in (questions.get(level) or [])
    ]
    return all(
        isinstance(item, dict)
        and bool(str(item.get("answer") or "").strip())
        and not str(item.get("answer") or "").startswith("Answer guide unavailable")
        for item in items
    )


def _safe_generate_interview_questions(resume_text: str, jd_text: str) -> dict[str, list[dict[str, str]]]:
    try:
        raw_questions = generate_interview_questions(resume_text=resume_text, jd_text=jd_text)
        return filter_interview_questions_for_jd(raw_questions, jd_text)
    except Exception as exc:
        print("INTERVIEW QUESTIONS WARNING:", repr(exc))
        return {"basic": [], "intermediate": [], "advanced": []}


LEGACY_SQLITE_DB = Path(__file__).resolve().parent / "resume_ats.db"


def _authenticate_legacy_sqlite_user(email: str, password: str) -> Optional[dict[str, Any]]:
    """Verify credentials against the old project SQLite DB, without changing it."""
    if not LEGACY_SQLITE_DB.is_file():
        return None

    connection = None
    try:
        connection = sqlite3.connect(
            f"file:{LEGACY_SQLITE_DB.as_posix()}?mode=ro",
            uri=True,
            timeout=2,
        )
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT id, full_name, email, password_hash, role FROM users WHERE lower(email) = ?",
            (email.lower().strip(),),
        ).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        return {
            "legacy_id": row["id"],
            "full_name": row["full_name"],
            "email": row["email"].lower().strip(),
            "password_hash": row["password_hash"],
            "role": row["role"],
        }
    except (sqlite3.Error, ValueError) as exc:
        print("LEGACY ACCOUNT CHECK WARNING:", type(exc).__name__)
        return None
    finally:
        if connection is not None:
            connection.close()


def _migrate_legacy_sqlite_user(db: Session, legacy_user: dict[str, Any]) -> User:
    """Copy a legacy user and their scans into the active DB after password verification."""
    user = db.query(User).filter(User.email == legacy_user["email"]).first()
    if user:
        # The legacy password was verified, so sync its hash; keep the active role and profile.
        user.password_hash = legacy_user["password_hash"]
        db.commit()
        db.refresh(user)
        return user

    user = User(
        full_name=legacy_user["full_name"],
        email=legacy_user["email"],
        password_hash=legacy_user["password_hash"],
        role=legacy_user["role"] if legacy_user["role"] in {"recruiter", "candidate"} else "recruiter",
    )
    db.add(user)
    db.flush()

    legacy_connection = None
    try:
        legacy_connection = sqlite3.connect(
            f"file:{LEGACY_SQLITE_DB.as_posix()}?mode=ro",
            uri=True,
            timeout=2,
        )
        legacy_connection.row_factory = sqlite3.Row
        scan_rows = legacy_connection.execute(
            """SELECT candidate_name, job_title, resume_file_path, jd_text, match_score,
                      threshold_used, matched_skills, missing_skills, experience_summary,
                      status, ai_feedback, interview_questions, created_at
                 FROM resume_scans WHERE user_id = ?""",
            (legacy_user["legacy_id"],),
        ).fetchall()

        def decode_json(value: Any, default: Any) -> Any:
            if value is None:
                return default
            if isinstance(value, str):
                try:
                    return json.loads(value)
                except (TypeError, ValueError):
                    return default
            return value

        for row in scan_rows:
            created_at = None
            if row["created_at"]:
                try:
                    created_at = datetime.fromisoformat(row["created_at"])
                except (TypeError, ValueError):
                    pass
            db.add(ResumeScan(
                user_id=user.id,
                candidate_name=row["candidate_name"],
                job_title=row["job_title"],
                resume_file_path=row["resume_file_path"],
                jd_text=row["jd_text"],
                match_score=row["match_score"],
                threshold_used=row["threshold_used"] or 70,
                matched_skills=decode_json(row["matched_skills"], []),
                missing_skills=decode_json(row["missing_skills"], []),
                experience_summary=row["experience_summary"],
                status=row["status"],
                ai_feedback=row["ai_feedback"],
                interview_questions=decode_json(row["interview_questions"], None),
                created_at=created_at,
            ))
        db.commit()
        db.refresh(user)
        print(f"Migrated a verified legacy account and {len(scan_rows)} scan(s) into the active database.")
        return user
    except Exception:
        db.rollback()
        raise
    finally:
        if legacy_connection is not None:
            legacy_connection.close()


def ensure_scan_has_questions(
    scan_record: ResumeScan,
    db: Session,
    resume_text_fallback: Optional[str] = None,
) -> dict[str, list[dict[str, str]]]:
    existing = filter_interview_questions_for_jd(scan_record.interview_questions, scan_record.jd_text or "")
    if _has_any_questions(existing) and _has_complete_answer_guides(existing):
        if scan_record.interview_questions != existing:
            scan_record.interview_questions = existing
            db.commit()
            db.refresh(scan_record)
        return existing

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


def _refresh_cached_screening_evidence(
    cached_scan: ResumeScan,
    resume_text: Optional[str],
    jd_text: str,
    pass_threshold: int,
    db: Optional[Session],
) -> None:
    """Re-evaluate old cached scans once so they gain evidence-based scores."""
    if not (resume_text or "").strip():
        return
    try:
        if cached_scan.skill_evidence:
            refreshed = recalculate_match_from_evidence(
                skill_evidence=cached_scan.skill_evidence,
                resume_text=resume_text or "",
                jd_text=jd_text,
                experience_relevance_score=cached_scan.experience_relevance_score,
            )
        else:
            refreshed = evaluate_resume(resume_text=resume_text or "", jd_text=jd_text, pass_threshold=pass_threshold)
        cached_scan.match_score = refreshed.get("match_score", cached_scan.match_score)
        cached_scan.threshold_used = pass_threshold
        cached_scan.status = "PASS" if cached_scan.match_score >= pass_threshold else "REJECT"
        cached_scan.matched_skills = refreshed.get("matched_skills", [])
        cached_scan.partial_skills = refreshed.get("partial_skills", [])
        cached_scan.missing_skills = refreshed.get("missing_skills", [])
        cached_scan.skill_evidence = refreshed.get("skill_evidence", [])
        cached_scan.experience_relevance_score = refreshed.get("experience_relevance_score")
        cached_scan.ai_feedback = refreshed.get("ai_feedback", cached_scan.ai_feedback)
        if db is not None:
            db.add(cached_scan)
            db.commit()
            db.refresh(cached_scan)
    except Exception as exc:
        if db is not None:
            db.rollback()
        print("CACHED SCREENING REFRESH WARNING:", type(exc).__name__)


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
    _refresh_cached_screening_evidence(cached_scan, resume_text, final_jd_text, pass_threshold, db)
    matched_skills = cached_scan.matched_skills or []
    missing_skills = cached_scan.missing_skills or []
    score = cached_scan.match_score
    score = max(0, min(100, int(score)))
    status_label = "PASS" if score >= pass_threshold else "REJECT"

    questions = filter_interview_questions_for_jd(cached_scan.interview_questions, final_jd_text)
    if not _has_complete_answer_guides(questions):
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
        partial_skills=cached_scan.partial_skills or [],
        missing_skills=missing_skills,
        skill_evidence=cached_scan.skill_evidence or [],
        experience_relevance_score=cached_scan.experience_relevance_score,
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
        partial_skills=result.get("partial_skills", []),
        missing_skills=result.get("missing_skills", []),
        skill_evidence=result.get("skill_evidence", []),
        experience_relevance_score=result.get("experience_relevance_score"),
        experience_summary=result.get("experience_summary", ""),
        status=result["status"],
        ai_feedback=result.get("ai_feedback", ""),
        interview_questions=questions,
    )


def serialize_scan_response(
    scan_record: ResumeScan,
    pass_threshold: int,
    filename: Optional[str] = None,
    viewer_role: Optional[str] = None,
) -> dict:
    payload = {
        "id": scan_record.id,
        "candidate_name": scan_record.candidate_name,
        "job_title": scan_record.job_title,
        "match_score": scan_record.match_score,
        "threshold_used": scan_record.threshold_used,
        "matched_skills": scan_record.matched_skills,
        "partial_skills": scan_record.partial_skills or [],
        "missing_skills": scan_record.missing_skills,
        "skill_evidence": scan_record.skill_evidence or [],
        "experience_relevance_score": scan_record.experience_relevance_score,
        "experience_summary": scan_record.experience_summary,
        "status": scan_record.status,
        "tier": classify_candidate_tier(scan_record.match_score, pass_threshold),
        "ai_feedback": scan_record.ai_feedback,
        "interview_questions": filter_interview_questions_for_jd(scan_record.interview_questions, scan_record.jd_text or ""),
        "viewer_role": viewer_role,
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

    role = _canonical_role(req.role)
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
        legacy_user = _authenticate_legacy_sqlite_user(req.email, req.password)
        if not legacy_user:
            raise HTTPException(status_code=401, detail="Invalid email or password")
        user = _migrate_legacy_sqlite_user(db, legacy_user)

    token = create_access_token({"user_id": user.id, "role": _canonical_role(user.role)})
    return {
        "message": "Login successful",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": _canonical_role(user.role),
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
    role = _canonical_role(req.role)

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
    recalculate_match_from_evidence,
    evaluate_resumes_batch,
    extract_text_from_file,
    filter_interview_questions_for_jd,
    generate_interview_questions,
    sanitize_interview_questions,
)
from auth import create_access_token, decode_access_token, hash_password, verify_password
from database import Base, engine, ensure_interview_questions_column, ensure_screening_evidence_columns, get_db
from models import ResumeScan, User

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

FRONTEND_HTML = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
PASSWORD_RESET_EXPIRE_MINUTES = 30

USED_RESET_JTIS: set[str] = set()

Base.metadata.create_all(bind=engine)
ensure_interview_questions_column(engine)
ensure_screening_evidence_columns(engine)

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


def _has_any_questions(questions: Any) -> bool:
    if not isinstance(questions, dict):
        return False
    return any(
        isinstance(questions.get(level), list) and len(questions.get(level)) > 0
        for level in ("basic", "intermediate", "advanced")
    )


def _has_complete_answer_guides(questions: Any) -> bool:
    if not _has_any_questions(questions):
        return False
    items = [
        item
        for level in ("basic", "intermediate", "advanced")
        for item in (questions.get(level) or [])
    ]
    return all(
        isinstance(item, dict)
        and bool(str(item.get("answer") or "").strip())
        and not str(item.get("answer") or "").startswith("Answer guide unavailable")
        for item in items
    )


def _safe_generate_interview_questions(resume_text: str, jd_text: str) -> dict[str, list[dict[str, str]]]:
    try:
        raw_questions = generate_interview_questions(resume_text=resume_text, jd_text=jd_text)
        return filter_interview_questions_for_jd(raw_questions, jd_text)
    except Exception as exc:
        print("INTERVIEW QUESTIONS WARNING:", repr(exc))
        return {"basic": [], "intermediate": [], "advanced": []}


def ensure_scan_has_questions(
    scan_record: ResumeScan,
    db: Session,
    resume_text_fallback: Optional[str] = None,
) -> dict[str, list[dict[str, str]]]:
    existing = filter_interview_questions_for_jd(scan_record.interview_questions, scan_record.jd_text or "")
    if _has_any_questions(existing) and _has_complete_answer_guides(existing):
        if scan_record.interview_questions != existing:
            scan_record.interview_questions = existing
            db.commit()
            db.refresh(scan_record)
        return existing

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
    _refresh_cached_screening_evidence(cached_scan, resume_text, final_jd_text, pass_threshold, db)
    matched_skills = cached_scan.matched_skills or []
    missing_skills = cached_scan.missing_skills or []
    score = cached_scan.match_score
    score = max(0, min(100, int(score)))
    status_label = "PASS" if score >= pass_threshold else "REJECT"

    questions = filter_interview_questions_for_jd(cached_scan.interview_questions, final_jd_text)
    if not _has_complete_answer_guides(questions):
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
        partial_skills=cached_scan.partial_skills or [],
        missing_skills=missing_skills,
        skill_evidence=cached_scan.skill_evidence or [],
        experience_relevance_score=cached_scan.experience_relevance_score,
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
        partial_skills=result.get("partial_skills", []),
        missing_skills=result.get("missing_skills", []),
        skill_evidence=result.get("skill_evidence", []),
        experience_relevance_score=result.get("experience_relevance_score"),
        experience_summary=result.get("experience_summary", ""),
        status=result["status"],
        ai_feedback=result.get("ai_feedback", ""),
        interview_questions=questions,
    )


def serialize_scan_response(
    scan_record: ResumeScan,
    pass_threshold: int,
    filename: Optional[str] = None,
    viewer_role: Optional[str] = None,
) -> dict:
    payload = {
        "id": scan_record.id,
        "candidate_name": scan_record.candidate_name,
        "job_title": scan_record.job_title,
        "match_score": scan_record.match_score,
        "threshold_used": scan_record.threshold_used,
        "matched_skills": scan_record.matched_skills,
        "partial_skills": scan_record.partial_skills or [],
        "missing_skills": scan_record.missing_skills,
        "skill_evidence": scan_record.skill_evidence or [],
        "experience_relevance_score": scan_record.experience_relevance_score,
        "experience_summary": scan_record.experience_summary,
        "status": scan_record.status,
        "tier": classify_candidate_tier(scan_record.match_score, pass_threshold),
        "ai_feedback": scan_record.ai_feedback,
        "interview_questions": filter_interview_questions_for_jd(scan_record.interview_questions, scan_record.jd_text or ""),
        "viewer_role": viewer_role,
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

    role = _canonical_role(req.role)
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
        legacy_user = _authenticate_legacy_sqlite_user(req.email, req.password)
        if not legacy_user:
            raise HTTPException(status_code=401, detail="Invalid email or password")
        user = _migrate_legacy_sqlite_user(db, legacy_user)

    token = create_access_token({"user_id": user.id, "role": _canonical_role(user.role)})
    return {
        "message": "Login successful",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": _canonical_role(user.role),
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
    role = _canonical_role(req.role)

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

    token = create_access_token({"user_id": user.id, "role": _canonical_role(user.role)})
    return {
        "message": "Google login successful",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": _canonical_role(user.role),
        },
    }


@app.post("/history/{scan_id}/more-questions")
def generate_more_interview_questions(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not _is_recruiter_role(current_user.role):
        raise HTTPException(status_code=403, detail="Only recruiters can generate interview questions")

    scan = db.query(ResumeScan).filter(ResumeScan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Screening result not found")
    if not scan.resume_file_path or not os.path.exists(scan.resume_file_path):
        raise HTTPException(status_code=410, detail="The saved resume file is unavailable. Upload the resume again to generate more questions.")

    try:
        resume_text = extract_text_from_file(scan.resume_file_path)
        existing = filter_interview_questions_for_jd(scan.interview_questions, scan.jd_text or "")
        already_asked = [
            item["question"]
            for level in ("basic", "intermediate", "advanced")
            for item in existing[level]
        ]
        additional = filter_interview_questions_for_jd(
            generate_interview_questions(
                resume_text=resume_text,
                jd_text=scan.jd_text or "",
                exclude_questions=already_asked,
            ),
            scan.jd_text or "",
        )
    except Exception as exc:
        print("MORE INTERVIEW QUESTIONS WARNING:", repr(exc))
        raise HTTPException(status_code=502, detail="Could not generate more questions right now. Please try again.") from exc

    combined = filter_interview_questions_for_jd({
        level: existing[level] + additional.get(level, [])
        for level in ("basic", "intermediate", "advanced")
    }, scan.jd_text or "")
    added_count = sum(len(combined[level]) - len(existing[level]) for level in combined)
    if added_count <= 0:
        raise HTTPException(status_code=409, detail="No new unique questions were generated. Try again in a moment.")

    scan.interview_questions = combined
    db.commit()
    return {
        "message": f"Added {added_count} new unique interview question(s).",
        "added_count": added_count,
        "interview_questions": combined,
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
                if _is_recruiter_role(current_user.role)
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

        return serialize_scan_response(
            scan_record, pass_threshold, viewer_role=_canonical_role(current_user.role)
        )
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
                        scan_record, pass_threshold, filename=entry["filename"],
                        viewer_role=_canonical_role(current_user.role),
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
                        if _is_recruiter_role(current_user.role)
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
                        scan_record, pass_threshold, filename=entry["filename"],
                        viewer_role=_canonical_role(current_user.role),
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
    if not _is_recruiter_role(current_user.role):
        query = query.filter(ResumeScan.user_id == current_user.id)

    scans = query.order_by(ResumeScan.created_at.desc()).all()
    payload = []
    for s in scans:
        questions = (
            ensure_scan_has_questions(s, db)
            if _is_recruiter_role(current_user.role)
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
                "partial_skills": s.partial_skills or [],
                "missing_skills": s.missing_skills,
                "skill_evidence": s.skill_evidence or [],
                "experience_relevance_score": s.experience_relevance_score,
                "experience_summary": s.experience_summary,
                "status": s.status,
                "ai_feedback": s.ai_feedback,
                "interview_questions": questions,
                "viewer_role": _canonical_role(current_user.role),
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

    if not _is_recruiter_role(current_user.role) and scan.user_id != current_user.id:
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
    if not _is_recruiter_role(current_user.role):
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
