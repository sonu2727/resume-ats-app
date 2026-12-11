import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing in your .env file")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def ensure_interview_questions_column(db_engine=engine) -> None:
    """Safely add `interview_questions` to `resume_scans` on existing databases without losing data."""
    inspector = inspect(db_engine)
    if "resume_scans" not in inspector.get_table_names():
        return
    columns = {col["name"] for col in inspector.get_columns("resume_scans")}
    if "interview_questions" not in columns:
        with db_engine.begin() as conn:
            conn.execute(text("ALTER TABLE resume_scans ADD COLUMN interview_questions JSON"))


def ensure_screening_evidence_columns(db_engine=engine) -> None:
    """Add evidence fields to existing PostgreSQL/SQLite scan tables without deleting data."""
    inspector = inspect(db_engine)
    if "resume_scans" not in inspector.get_table_names():
        return
    columns = {col["name"] for col in inspector.get_columns("resume_scans")}
    additions = {
        "partial_skills": "JSON",
        "skill_evidence": "JSON",
        "experience_relevance_score": "INTEGER",
    }
    missing = [(name, sql_type) for name, sql_type in additions.items() if name not in columns]
    if missing:
        with db_engine.begin() as conn:
            for name, sql_type in missing:
                conn.execute(text(f"ALTER TABLE resume_scans ADD COLUMN {name} {sql_type}"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
