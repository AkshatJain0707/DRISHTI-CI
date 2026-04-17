import asyncio
import hashlib
import json
import os
import secrets
import subprocess
import tempfile
import traceback
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path as PathLib
from typing import (
    Any,
    Dict,
    Generator,
    List,
    Optional,
    Union,
)

import structlog
import uvicorn
from celery import Celery, Task
from celery.exceptions import SoftTimeLimitExceeded
from celery.result import AsyncResult
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from kombu import Exchange, Queue as CeleryQueue
from pydantic import BaseModel, EmailStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool

# ────────────────────────────────────────────────────────────────────────────────
# SETTINGS
# ────────────────────────────────────────────────────────────────────────────────


class Settings(BaseSettings):
    API_TITLE: str = "Strategic CI Spider API - Clean v1"
    API_VERSION: str = "1.0.0"
    API_DESCRIPTION: str = "Simplified, robust CI spider API"

    ENVIRONMENT: str = "development"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    RELOAD: bool = True

    DATABASE_URL: str = "postgresql://pharma_admin:password@localhost:5432/pharma_scraper"

    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"
    CELERY_TASK_TIME_LIMIT: int = 7200
    CELERY_TASK_SOFT_TIME_LIMIT: int = 6900

    API_KEY_HEADER: str = "X-API-Key"

    SECRET_KEY: Optional[str] = None  # accepted but unused

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()

# ────────────────────────────────────────────────────────────────────────────────
# LOGGING
# ────────────────────────────────────────────────────────────────────────────────


def setup_logging() -> None:
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


setup_logging()
logger = structlog.get_logger("scraper_api_clean")

# ────────────────────────────────────────────────────────────────────────────────
# SIMPLE API KEY SYSTEM (SHA‑256)
# ────────────────────────────────────────────────────────────────────────────────


def generate_api_key() -> str:
    """Generate a random API key (64 hex chars)."""
    return secrets.token_hex(32)


def hash_api_key(raw_key: str) -> str:
    """Hash API key with SHA‑256 for storage."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


# ────────────────────────────────────────────────────────────────────────────────
# DATABASE MODELS
# ────────────────────────────────────────────────────────────────────────────────

Base = declarative_base()


class APIClient(Base):
    __tablename__ = "api_clients_clean"

    id = Column(Integer, primary_key=True, index=True)
    client_id = Column(String(64), unique=True, index=True, nullable=False)
    client_name = Column(String(200), nullable=False)
    api_key_hash = Column(String(64), nullable=False)
    email = Column(String(255), unique=True, index=True)

    tier = Column(String(50), default="free")
    max_concurrent_jobs = Column(Integer, default=5)
    max_jobs_per_day = Column(Integer, default=200)

    is_active = Column(Boolean, default=True)
    created_at = Column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    last_used_at = Column(DateTime(timezone=True))

    __table_args__ = (Index("idx_clean_client_active", "is_active"),)


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Job(Base):
    __tablename__ = "jobs_clean"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(64), unique=True, index=True, nullable=False)
    client_id = Column(String(64), index=True, nullable=False)

    url = Column(String(2000), nullable=False)
    status = Column(String(32), index=True, default=JobStatus.PENDING.value)
    task_id = Column(String(100), index=True)

    created_at = Column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))

    result_json = Column(JSON)
    error_message = Column(String(2000))
    duration_seconds = Column(Float)

    __table_args__ = (Index("idx_clean_job_client", "client_id", "status"),)


class Company(Base):
    __tablename__ = "companies"

    id = Column(Integer, primary_key=True, index=True)
    company_slug = Column(String(200), unique=True, index=True, nullable=False)
    company_name = Column(String(200), nullable=False)
    domain = Column(String(500))

    latest_job_id = Column(String(64), index=True)
    latest_intelligence_at = Column(DateTime(timezone=True))

    latest_alpha_score = Column(Float)
    latest_health_score = Column(Float)
    latest_recommendation = Column(String(50))
    latest_conviction = Column(String(50))
    latest_competitive_pressure = Column(Float)
    latest_sentiment = Column(Float)

    created_at = Column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at = Column(
        DateTime(timezone=True), onupdate=lambda: datetime.now(timezone.utc)
    )

    __table_args__ = (
        Index("idx_company_updated", "updated_at"),
        Index("idx_company_alpha", "latest_alpha_score"),
    )


# ────────────────────────────────────────────────────────────────────────────────
# CI INTELLIGENCE SCHEMA (Pydantic)
# ────────────────────────────────────────────────────────────────────────────────


class StrategicPositioning(BaseModel):
    taglines: List[str] = []
    mission_statements: List[str] = []
    value_propositions: List[str] = []
    brand_themes: List[str] = []


class TherapeuticAreaMention(BaseModel):
    mentions: int
    competitive_intensity: str
    growth_rate: str


class AlphaSignals(BaseModel):
    recommendation: str
    conviction_level: str
    opportunity_score: float
    risk_score: float
    net_alpha_score: float
    valuation_impact: str
    price_target_delta: float
    investment_horizon: str


class ExecutiveDashboard(BaseModel):
    overall_health_score: float
    scorecard: Dict[str, float]
    traffic_lights: Dict[str, str]
    critical_alerts: List[str]
    strategic_imperatives: List[str]
    one_line_summary: str


class RecommendationSummary(BaseModel):
    action: str
    conviction: str
    score: float
    rationale: str
    horizon: str
    risk_flags: Dict[str, bool]


class CIMetadata(BaseModel):
    url: str
    company: str
    extraction_timestamp: str
    intelligence_level: str
    spider_version: str


class CISummaryResponse(BaseModel):
    job_id: str
    company: str
    extracted_at: datetime
    alpha_signals: AlphaSignals
    executive_dashboard: ExecutiveDashboard
    recommendation: RecommendationSummary


class CIFullIntelligence(BaseModel):
    metadata: CIMetadata
    level_1_basic: Dict[str, Any]
    level_2_patterns: Dict[str, Any]
    level_3_contextual: Dict[str, Any]
    level_4_predictive: Dict[str, Any]
    level_5_prescriptive: Dict[str, Any]
    recommendation_summary: RecommendationSummary
    quality: Dict[str, Any]


# ────────────────────────────────────────────────────────────────────────────────
# DB ENGINE & SESSION
# ────────────────────────────────────────────────────────────────────────────────

engine = create_engine(
    settings.DATABASE_URL,
    poolclass=QueuePool,
    pool_size=10,
    max_overflow=20,
    pool_timeout=30,
    pool_recycle=3600,
    echo=(settings.ENVIRONMENT == "development"),
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ────────────────────────────────────────────────────────────────────────────────
# SCRAPY SUBPROCESS RUNNER
# ────────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = PathLib(__file__).parent.resolve()
SCRAPY_PROJECT_DIR = PROJECT_ROOT / "pharma_scraper"

# You can adjust this if you do not use a .venv layout
SCRAPY_PYTHON = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
SCRAPY_CWD = str(SCRAPY_PROJECT_DIR)


def run_ci_spider_for_url(url: str) -> List[Dict[str, Any]]:
    """
    Run the advanced CI spider via Scrapy subprocess for a single URL.

    Returns a list of item dicts or raises RuntimeError with detailed diagnostics.
    """
    start_time = datetime.now(timezone.utc)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = os.path.join(tmpdir, "ci_output.json")
        log_file = os.path.join(tmpdir, "scrapy.log")

        cmd = [
            SCRAPY_PYTHON,
            "-m",
            "scrapy",
            "crawl",
            "advanced_ci_spider",
            "-a",
            f"start_url={url}",
            "-o",
            out_file,
            "-L",
            "INFO",
            "--logfile",
            log_file,
        ]

        env = os.environ.copy()
        env["PYTHONPATH"] = (
            str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        )

        logger.info(
            "ci_scrapy_subprocess_start",
            url=url,
            cwd=SCRAPY_CWD,
            cmd=" ".join(cmd),
        )

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=SCRAPY_CWD,
                env=env,
                timeout=300,
            )
        except subprocess.TimeoutExpired as e:
            logger.error(
                "ci_scrapy_timeout",
                url=url,
                cwd=SCRAPY_CWD,
                timeout=300,
                error=str(e),
            )
            raise RuntimeError(f"Scrapy timeout for URL: {url}") from e

        logger.info(
            "ci_scrapy_subprocess_exit",
            url=url,
            exit_code=proc.returncode,
            stdout_preview=proc.stdout[:1000],
            stderr_preview=proc.stderr[:1000],
            duration_seconds=(
                datetime.now(timezone.utc) - start_time
            ).total_seconds(),
        )

        if proc.returncode != 0:
            log_content = ""
            if os.path.exists(log_file):
                try:
                    with open(log_file, "r", encoding="utf-8") as lf:
                        log_content = lf.read()
                except Exception:
                    log_content = ""

            error_msg = (
                "Scrapy Command Failed\n"
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"Exit Code: {proc.returncode}\n"
                f"Working Dir: {SCRAPY_CWD}\n\n"
                f"STDOUT:\n{proc.stdout[:2000]}\n\n"
                f"STDERR:\n{proc.stderr[:2000]}\n\n"
                "LOG FILE:\n"
                f"{log_content[-2000:] if log_content else 'Not available'}\n"
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            )
            logger.error("ci_scrapy_subprocess_failed", url=url, details=error_msg)
            raise RuntimeError(error_msg)

        if not os.path.exists(out_file):
            logger.error("ci_scrapy_missing_output_file", url=url, path=out_file)
            raise RuntimeError("Scrapy did not produce output file")

        try:
            with open(out_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.error(
                "ci_scrapy_output_parse_error",
                url=url,
                path=out_file,
                error=str(e),
                traceback=traceback.format_exc(),
            )
            raise RuntimeError("Failed to parse Scrapy output JSON") from e

        logger.info(
            "ci_scrapy_output_loaded",
            url=url,
            type=str(type(data)),
            length=len(data) if isinstance(data, list) else None,
            preview=str(data)[:800],
        )

        if isinstance(data, list) and data:
            return data

        logger.error("ci_scrapy_output_empty", url=url)
        raise RuntimeError("Scrapy output empty or invalid")


# ────────────────────────────────────────────────────────────────────────────────
# CELERY CONFIG & TASK
# ────────────────────────────────────────────────────────────────────────────────

celery_app = Celery(
    "ci_spider_clean",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_time_limit=settings.CELERY_TASK_TIME_LIMIT,
    task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT,
    result_expires=86400,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_routes={"scraper_api.run_ci_spider_clean": {"queue": "ci_clean"}},
)

celery_app.conf.task_queues = (
    CeleryQueue("ci_clean", Exchange("ci_clean"), routing_key="ci_clean"),
)


class InstrumentedTask(Task):
    def on_failure(self, exc, task_id, args, kwargs, einfo) -> None:
        logger.error(
            "celery_task_failed",
            task_id=task_id,
            error=str(exc),
            traceback=str(einfo),
        )

    def on_success(self, retval, task_id, args, kwargs) -> None:
        logger.info("celery_task_succeeded", task_id=task_id)


celery_app.Task = InstrumentedTask


@celery_app.task(
    bind=True,
    name="scraper_api.run_ci_spider_clean",
    autoretry_for=(),
    acks_late=True,
    reject_on_worker_lost=True,
)
def run_ci_spider_task(self, job_id: str, url: str, client_id: str) -> Dict[str, Any]:
    """
    Investor‑grade CI spider task.

    - Validates job existence and ownership.
    - Runs Scrapy via hardened subprocess wrapper.
    - Normalizes result into 6‑level intelligence.
    - Updates Company cache.
    - Never leaks tracebacks to clients.
    """
    db = SessionLocal()
    job: Optional[Job] = None
    start_time = datetime.now(timezone.utc)

    def _error_result(message: str, error_type: str = "RuntimeError") -> Dict[str, Any]:
        return {
            "job_id": job_id,
            "status": "failed",
            "url": url,
            "error": message,
            "error_type": error_type,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    try:
        # PHASE 1: load & validate job
        job = db.query(Job).filter(Job.job_id == job_id).first()
        if not job:
            logger.error(
                "ci_job_not_found", job_id=job_id, url=url, client_id=client_id
            )
            return _error_result("Job not found in database", "JobNotFound")

        if job.client_id != client_id:
            logger.error(
                "ci_job_client_mismatch",
                job_id=job_id,
                job_client_id=job.client_id,
                request_client_id=client_id,
            )
            job.status = JobStatus.FAILED.value
            job.completed_at = datetime.now(timezone.utc)
            job.error_message = "Job does not belong to this client"
            db.commit()
            return _error_result("Job does not belong to this client", "AuthorizationError")

        if job.status in (JobStatus.COMPLETED.value, JobStatus.FAILED.value):
            logger.warning(
                "ci_job_already_terminal", job_id=job_id, status=job.status
            )
            return job.result_json or _error_result(
                f"Job already in terminal state: {job.status}", "IdempotentReinvoke"
            )

        job.status = JobStatus.PROCESSING.value
        job.started_at = start_time
        db.commit()

        logger.info(
            "ci_spider_start",
            job_id=job_id,
            url=url,
            client_id=client_id,
            timestamp=start_time.isoformat(),
        )

        # PHASE 2: execute spider
        try:
            spider_items = run_ci_spider_for_url(url)
        except Exception as spider_exc:
            logger.error(
                "ci_spider_execution_error_debug",
                job_id=job_id,
                url=url,
                client_id=client_id,
                error=str(spider_exc),
                error_type=type(spider_exc).__name__,
                traceback=traceback.format_exc(),
            )
            raise RuntimeError(f"Spider execution failed: {spider_exc}") from spider_exc

        logger.info(
            "ci_spider_raw_output",
            job_id=job_id,
            url=url,
            type=str(type(spider_items)),
            preview=str(spider_items)[:500],
        )

        # PHASE 3: normalize & validate intelligence
        if not spider_items:
            raise ValueError("Spider completed but returned no data")

        if isinstance(spider_items, dict):
            intelligence = spider_items
        elif isinstance(spider_items, list):
            if not spider_items:
                raise ValueError("Spider completed but extracted no intelligence items")
            intelligence = spider_items[0]
        else:
            raise TypeError(f"Spider returned invalid result type: {type(spider_items)}")

        if not isinstance(intelligence, dict):
            raise TypeError(f"Intelligence item is not a dict: {type(intelligence)}")

        required_keys = ["metadata", "recommendation_summary"]
        missing_keys = [k for k in required_keys if k not in intelligence]
        if missing_keys:
            logger.warning(
                "ci_intelligence_incomplete",
                job_id=job_id,
                missing_keys=missing_keys,
                available_keys=list(intelligence.keys()),
            )

        intelligence_levels = [k for k in intelligence.keys() if k.startswith("level_")]
        logger.info(
            "ci_intelligence_extracted",
            job_id=job_id,
            levels_count=len(intelligence_levels),
            level_keys=intelligence_levels,
        )

        # PHASE 4: metrics
        duration = (datetime.now(timezone.utc) - start_time).total_seconds()
        level2 = intelligence.get("level_2_patterns", {}) or {}
        level3 = intelligence.get("level_3_contextual", {}) or {}
        level4 = intelligence.get("level_4_predictive", {}) or {}
        level5 = intelligence.get("level_5_prescriptive", {}) or {}
        rec_block = intelligence.get("recommendation_summary", {}) or {}

        signals = level2.get("strategic_signals", []) or []
        signal_count = len(signals)

        alpha_signals = level5.get("alpha_signals", {}) or {}
        alpha_score = alpha_signals.get("net_alpha_score", 0.0) or 0.0

        recommendation = rec_block.get("action") or "unknown"

        logger.info(
            "ci_intelligence_metrics",
            job_id=job_id,
            signal_count=signal_count,
            alpha_score=alpha_score,
            recommendation=recommendation,
        )

        # PHASE 5: result package
        completed_at_dt = datetime.now(timezone.utc)
        result: Dict[str, Any] = {
            "job_id": job_id,
            "status": "completed",
            "url": url,
            "intelligence": intelligence,
            "duration_seconds": round(duration, 2),
            "completed_at": completed_at_dt.isoformat(),
            "metrics": {
                "signal_count": signal_count,
                "alpha_score": alpha_score,
                "recommendation": recommendation,
            },
        }

        # PHASE 6: company cache
        try:
            from urllib.parse import urlparse

            parsed = urlparse(url)
            company_domain = parsed.netloc or parsed.path
            company_slug = (
                company_domain.lower()
                .replace("https://", "")
                .replace("http://", "")
                .replace("www.", "")
                .replace(".", "_")
                .strip("_")
            )

            if not company_slug:
                raise ValueError(f"Could not derive company slug from URL: {url}")

            company = (
                db.query(Company)
                .filter(Company.company_slug == company_slug)
                .first()
            )
            if not company:
                company = Company(
                    company_slug=company_slug,
                    company_name=intelligence.get("metadata", {}).get(
                        "company", company_domain
                    ),
                    domain=company_domain,
                )
                db.add(company)
                logger.info(
                    "ci_company_created",
                    company_slug=company_slug,
                    domain=company_domain,
                )

            dashboard = level5.get("executive_dashboard", {}) or {}
            comp_pressure = level4.get("competitive_pressure", {}) or {}
            sentiment_block = level3.get("sentiment_analysis", {}) or {}

            company.latest_job_id = job_id
            company.latest_intelligence_at = completed_at_dt
            company.latest_alpha_score = float(alpha_score or 0.0)
            company.latest_health_score = float(
                dashboard.get("overall_health_score", 0.0) or 0.0
            )
            company.latest_recommendation = rec_block.get("action", "unknown")
            company.latest_conviction = rec_block.get("conviction", "unknown")
            company.latest_competitive_pressure = float(
                comp_pressure.get("overall_pressure_score", 0.0) or 0.0
            )
            company.latest_sentiment = float(
                sentiment_block.get("overall_sentiment", 0.0) or 0.0
            )
            company.updated_at = completed_at_dt

            logger.info(
                "ci_company_cache_updated",
                company_slug=company_slug,
                job_id=job_id,
                recommendation=company.latest_recommendation,
                alpha_score=company.latest_alpha_score,
                health_score=company.latest_health_score,
            )
        except Exception as cache_exc:
            logger.warning(
                "ci_company_cache_update_failed",
                job_id=job_id,
                url=url,
                error=str(cache_exc),
                error_type=type(cache_exc).__name__,
            )

        # PHASE 7: persist job
        job.status = JobStatus.COMPLETED.value
        job.completed_at = completed_at_dt
        job.result_json = result
        job.duration_seconds = duration
        db.commit()

        logger.info(
            "ci_spider_success",
            job_id=job_id,
            url=url,
            duration_seconds=round(duration, 2),
            signal_count=signal_count,
            alpha_score=alpha_score,
            recommendation=recommendation,
        )

        return result

    except Exception as exc:
        duration = (datetime.now(timezone.utc) - start_time).total_seconds()
        logger.error(
            "ci_spider_task_failed",
            job_id=job_id,
            url=url,
            client_id=client_id,
            error=str(exc),
            error_type=type(exc).__name__,
            traceback=traceback.format_exc(),
            duration_seconds=round(duration, 2),
        )
        try:
            if job is not None:
                job.status = JobStatus.FAILED.value
                job.completed_at = datetime.now(timezone.utc)
                job.duration_seconds = duration
                job.error_message = str(exc)
                db.commit()
        except Exception as db_exc:
            logger.error(
                "ci_spider_failure_persist_error",
                job_id=job_id,
                url=url,
                client_id=client_id,
                error=str(db_exc),
                error_type=type(db_exc).__name__,
            )

        return {
            "job_id": job_id,
            "status": "failed",
            "url": url,
            "error": "Scraping pipeline failed",
            "error_type": type(exc).__name__,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    finally:
        try:
            db.close()
        except Exception as close_exc:
            logger.warning(
                "ci_spider_db_close_failed",
                job_id=job_id,
                error=str(close_exc),
                error_type=type(close_exc).__name__,
            )
# ────────────────────────────────────────────────────────────────────────────────
# Pydantic API Models
# ────────────────────────────────────────────────────────────────────────────────


class ClientTier(str, Enum):
    FREE = "free"
    PROFESSIONAL = "professional"


class ClientRegistrationRequest(BaseModel):
    organization_name: str = Field(..., min_length=2, max_length=200)
    contact_email: EmailStr
    tier: ClientTier = ClientTier.FREE
    use_case: Optional[str] = None


class ClientRegistrationResponse(BaseModel):
    client_id: str
    api_key: str
    tier: ClientTier
    organization_name: str
    contact_email: str
    created_at: datetime
    message: str


class ScrapingJobRequest(BaseModel):
    url: str = Field(..., description="Target URL for CI extraction")


class ScrapingJobResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    url: str
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


# ────────────────────────────────────────────────────────────────────────────────
# AUTH (SHA‑256 API KEYS)
# ────────────────────────────────────────────────────────────────────────────────

api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)


async def verify_api_key(
    api_key: Optional[str] = Depends(api_key_header),
    db: Session = Depends(get_db),
) -> APIClient:
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required",
        )

    key_hash = hash_api_key(api_key)
    client = (
        db.query(APIClient)
        .filter(APIClient.api_key_hash == key_hash, APIClient.is_active.is_(True))
        .first()
    )

    if not client:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )

    client.last_used_at = datetime.now(timezone.utc)
    db.commit()
    return client
# ────────────────────────────────────────────────────────────────────────────────
# LIFESPAN & APP
# ────────────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting_api_clean", version=settings.API_VERSION)
    Base.metadata.create_all(bind=engine)
    app.state.start_time = datetime.now(timezone.utc)
    try:
        yield
    finally:
        logger.info("stopping_api_clean")


app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=settings.API_DESCRIPTION,
    lifespan=lifespan,
)

# ────────────────────────────────────────────────────────────────────────────────
# EXCEPTION HANDLERS
# ────────────────────────────────────────────────────────────────────────────────


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Validation error", "details": exc.errors()},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(
        "unhandled_exception",
        path=str(request.url),
        error=str(exc),
        traceback=traceback.format_exc(),
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error"},
    )


# ────────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ────────────────────────────────────────────────────────────────────────────────


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": settings.API_TITLE,
        "version": settings.API_VERSION,
        "status": "ok",
    }


@app.post(
    "/api/v1/clients/register",
    response_model=ClientRegistrationResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Clients"],
)
async def register_client(
    registration: ClientRegistrationRequest,
    db: Session = Depends(get_db),
):
    existing = (
        db.query(APIClient)
        .filter(APIClient.email == registration.contact_email)
        .first()
    )
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered",
        )

    client_id = str(uuid.uuid4())
    api_key = generate_api_key()
    api_key_hash = hash_api_key(api_key)

    if registration.tier == ClientTier.FREE:
        max_concurrent = 2
        max_daily = 50
    else:
        max_concurrent = 10
        max_daily = 500

    client = APIClient(
        client_id=client_id,
        client_name=registration.organization_name,
        api_key_hash=api_key_hash,
        email=registration.contact_email,
        tier=registration.tier.value,
        max_concurrent_jobs=max_concurrent,
        max_jobs_per_day=max_daily,
        is_active=True,
    )
    db.add(client)
    db.commit()
    db.refresh(client)

    logger.info(
        "client_registered_clean",
        client_id=client_id,
        tier=registration.tier.value,
    )

    return ClientRegistrationResponse(
        client_id=client_id,
        api_key=api_key,
        tier=registration.tier,
        organization_name=registration.organization_name,
        contact_email=registration.contact_email,
        created_at=client.created_at,
        message="Client registered successfully",
    )


@app.post(
    "/api/v1/jobs",
    response_model=ScrapingJobResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Jobs"],
)
async def create_job(
    job_request: ScrapingJobRequest,
    client: APIClient = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    # simple quota check
    today_start = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    jobs_today = (
        db.query(Job)
        .filter(
            Job.client_id == client.client_id,
            Job.created_at >= today_start,
        )
        .count()
    )
    if jobs_today >= client.max_jobs_per_day:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Daily job limit reached",
        )

    active_jobs = (
        db.query(Job)
        .filter(
            Job.client_id == client.client_id,
            Job.status.in_([JobStatus.PENDING.value, JobStatus.PROCESSING.value]),
        )
        .count()
    )
    if active_jobs >= client.max_concurrent_jobs:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Concurrent job limit reached",
        )

    job_id = str(uuid.uuid4())
    task = run_ci_spider_task.apply_async(
        args=[job_id, job_request.url, client.client_id],
        queue="ci_clean",
    )

    job = Job(
        job_id=job_id,
        client_id=client.client_id,
        url=job_request.url,
        status=JobStatus.PENDING.value,
        task_id=task.id,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    logger.info(
        "job_created_clean",
        job_id=job_id,
        client_id=client.client_id,
        url=job_request.url,
    )

    return ScrapingJobResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        created_at=job.created_at,
        message="Job created successfully",
    )


@app.get(
    "/api/v1/jobs/{job_id}",
    response_model=JobStatusResponse,
    tags=["Jobs"],
)
async def get_job_status(
    job_id: str = Path(...),
    client: APIClient = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    job = (
        db.query(Job)
        .filter(Job.job_id == job_id, Job.client_id == client.client_id)
        .first()
    )
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )

    return JobStatusResponse(
        job_id=job.job_id,
        status=JobStatus(job.status),
        url=job.url,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        duration_seconds=job.duration_seconds,
        result=job.result_json,
        error=job.error_message,
    )


# ────────────────────────────────────────────────────────────────────────────────
# INTELLIGENCE QUERY ENDPOINTS
# ────────────────────────────────────────────────────────────────────────────────


@app.get(
    "/api/v1/intelligence/{company}",
    tags=["Intelligence"],
)
async def get_company_intelligence(
    company: str = Path(..., description="Company slug (e.g., novartis_com)"),
    client: APIClient = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """
    Get latest competitive intelligence summary for a company.
    Fast query using cached company table.
    """
    company_slug = company.lower().replace(" ", "_").replace(".", "_")

    company_record = (
        db.query(Company)
        .filter(Company.company_slug == company_slug)
        .first()
    )
    if not company_record or not company_record.latest_job_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No intelligence found for company: {company}",
        )

    job = (
        db.query(Job)
        .filter(
            Job.job_id == company_record.latest_job_id,
            Job.client_id == client.client_id,
        )
        .first()
    )
    if not job or not job.result_json:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Intelligence data not accessible",
        )

    intel = job.result_json.get("intelligence", {})

    return {
        "company": company_record.company_name,
        "company_slug": company_record.company_slug,
        "extracted_at": job.completed_at.isoformat() if job.completed_at else None,
        "recommendation": {
            "action": company_record.latest_recommendation,
            "conviction": company_record.latest_conviction,
            "score": intel.get("recommendation_summary", {}).get("score"),
            "rationale": intel.get("recommendation_summary", {}).get("rationale"),
        },
        "alpha_signals": intel.get("level_5_prescriptive", {}).get(
            "alpha_signals", {}
        ),
        "executive_dashboard": intel.get("level_5_prescriptive", {}).get(
            "executive_dashboard", {}
        ),
        "sentiment": {
            "overall": company_record.latest_sentiment,
            "tone": intel.get("level_3_contextual", {})
            .get("sentiment_analysis", {})
            .get("tone_classification"),
        },
        "competitive_pressure": company_record.latest_competitive_pressure,
        "metadata": intel.get("metadata", {}),
    }


@app.get(
    "/api/v1/intelligence/{company}/signals",
    tags=["Intelligence"],
)
async def get_strategic_signals(
    company: str = Path(...),
    signal_type: Optional[str] = Query(
        None, description="Filter by signal type"
    ),
    min_confidence: float = Query(
        0.0, ge=0.0, le=1.0, description="Minimum confidence score"
    ),
    days_back: int = Query(
        90, ge=1, le=365, description="Look back period in days"
    ),
    client: APIClient = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    company_slug = company.lower().replace(" ", "_").replace(".", "_")

    cutoff_date = datetime.now(timezone.utc) - timedelta(days=days_back)
    jobs = (
        db.query(Job)
        .filter(
            Job.client_id == client.client_id,
            Job.status == JobStatus.COMPLETED.value,
            Job.completed_at >= cutoff_date,
        )
        .order_by(Job.completed_at.desc())
        .all()
    )

    relevant_jobs = [
        j for j in jobs if company_slug in j.url.lower().replace(".", "_")
    ]

    if not relevant_jobs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No intelligence found for company: {company}",
        )

    all_signals: List[Dict[str, Any]] = []
    for job in relevant_jobs:
        if not job.result_json:
            continue

        intel = job.result_json.get("intelligence", {})
        signals = intel.get("level_2_patterns", {}).get("strategic_signals", [])

        for signal in signals:
            if signal_type and signal.get("signal_type") != signal_type:
                continue
            if signal.get("confidence", 0.0) < min_confidence:
                continue

            signal["extracted_at"] = (
                job.completed_at.isoformat() if job.completed_at else None
            )
            all_signals.append(signal)

    all_signals.sort(key=lambda s: s.get("confidence", 0.0), reverse=True)

    return {
        "company": company,
        "time_window_days": days_back,
        "total_signals": len(all_signals),
        "filters_applied": {
            "signal_type": signal_type,
            "min_confidence": min_confidence,
        },
        "signals": all_signals[:50],
    }


@app.get(
    "/api/v1/portfolio/compare",
    tags=["Intelligence"],
)
async def compare_companies(
    companies: str = Query(..., description="Comma-separated company slugs"),
    metric: str = Query(
        "all", description="Metric: all, alpha, health, pressure, sentiment"
    ),
    client: APIClient = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    company_list = [c.strip() for c in companies.split(",")]

    if len(company_list) > 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 10 companies per comparison",
        )

    company_records = (
        db.query(Company)
        .filter(Company.company_slug.in_(company_list))
        .all()
    )

    comparison: List[Dict[str, Any]] = []
    for comp in company_records:
        if not comp.latest_job_id:
            continue

        data: Dict[str, Any] = {
            "company": comp.company_name,
            "company_slug": comp.company_slug,
            "extracted_at": comp.latest_intelligence_at.isoformat()
            if comp.latest_intelligence_at
            else None,
            "recommendation": comp.latest_recommendation,
            "conviction": comp.latest_conviction,
        }

        if metric in ("all", "alpha"):
            data["alpha_score"] = comp.latest_alpha_score
        if metric in ("all", "health"):
            data["health_score"] = comp.latest_health_score
        if metric in ("all", "pressure"):
            data["competitive_pressure"] = comp.latest_competitive_pressure
        if metric in ("all", "sentiment"):
            data["sentiment"] = comp.latest_sentiment

        comparison.append(data)

    comparison.sort(key=lambda x: x.get("alpha_score", 0.0) or 0.0, reverse=True)

    return {
        "requested_companies": len(company_list),
        "found_companies": len(comparison),
        "comparison_metric": metric,
        "comparison": comparison,
    }


if __name__ == "__main__":
    uvicorn.run(
        "scraper_api:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.RELOAD,
    )
