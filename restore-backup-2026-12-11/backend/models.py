from datetime import datetime
from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship
from database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(100), nullable=False)
    email = Column(String(150), unique=True, index=True, nullable=False)
    password_hash = Column(Text, nullable=False)
    role = Column(String(20), default="recruiter")
    created_at = Column(DateTime, default=datetime.utcnow)

    scans = relationship("ResumeScan", back_populates="owner", cascade="all, delete-orphan")


class ResumeScan(Base):
    __tablename__ = "resume_scans"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    candidate_name = Column(String(150))
    job_title = Column(String(150))
    resume_file_path = Column(Text, nullable=False)
    jd_text = Column(Text, nullable=False)
    match_score = Column(Integer, nullable=False)
    threshold_used = Column(Integer, default=70)
    matched_skills = Column(JSON, nullable=False)
    partial_skills = Column(JSON, nullable=True)
    missing_skills = Column(JSON, nullable=False)
    skill_evidence = Column(JSON, nullable=True)
    experience_relevance_score = Column(Integer, nullable=True)
    experience_summary = Column(Text)
    status = Column(String(20), nullable=False)
    ai_feedback = Column(Text)
    interview_questions = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    owner = relationship("User", back_populates="scans")
