"""
Advanced Strategic CI Spider – Part 1/7
Core imports, logging, JSON/Bayesian utilities, and text helpers.

This file is designed to be concatenated with Parts 2–7 into a single
`strategic_ci_spider.py` module.
"""

# ============================================================================
# STANDARD LIBRARY IMPORTS
# ============================================================================

import os
import sys
import re
import json
import math
import uuid
import time
import random
import pickle
import logging
import warnings
import traceback
from pathlib import Path
from dataclasses import dataclass, field, asdict, is_dataclass
from typing import (
    Any,
    Dict,
    List,
    Tuple,
    Set,
    Optional,
    Union,
    Callable,
    Iterator,
    Generator,
    TypeVar,
    Generic,
    Literal,
    Protocol,
)
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone, timedelta
from functools import wraps, lru_cache
from itertools import chain, islice
from enum import Enum, IntEnum, auto
from urllib.parse import urlparse, urljoin, parse_qs, urlunparse
from typing import Any, Dict, List, Optional, Iterable

import scrapy
from scrapy import signals
from scrapy.http import Request, Response, HtmlResponse
from scrapy.exceptions import IgnoreRequest, NotConfigured, CloseSpider
from scrapy.utils.project import get_project_settings

# Your existing normalization pipeline
from pharma_scraper.pipelines import CIIntelligenceNormalizationPipeline  # type: ignore

# Optional scientific / parsing dependencies
try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    warnings.warn("NumPy not available. Some statistical features degraded.")

try:
    from bs4 import BeautifulSoup  # noqa: F401

    BEAUTIFULSOUP_AVAILABLE = True
except ImportError:
    BEAUTIFULSOUP_AVAILABLE = False

# Optional faster JSON
try:
    import ujson as json_lib  # type: ignore
except ImportError:
    json_lib = json  # type: ignore

# Optional advanced regex
try:
    import regex as re_lib  # type: ignore
except ImportError:
    re_lib = re  # type: ignore


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================


class ColoredFormatter(logging.Formatter):
    """Human-friendly console formatter with ANSI colors."""

    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
        "RESET": "\033[0m",
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
        record.levelname = f"{color}{record.levelname}{self.COLORS['RESET']}"
        return super().format(record)


class StructuredJSONFormatter(logging.Formatter):
    """JSON formatter for structured logs (ELK / Datadog / Splunk)."""

    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Common extra fields used throughout the stack
        for attr in ("spider_id", "url", "stage", "kb_key", "dimension"):
            if hasattr(record, attr):
                log_data[attr] = getattr(record, attr)

        return json_lib.dumps(log_data)


def setup_production_logging(spider_name: str = "ADVANCED_CI_SPIDER") -> logging.Logger:
    """
    Configure structured, production-grade logging.

    - Colored console INFO+ for developer ergonomics.
    - JSONL DEBUG+ file logs for aggregation systems.
    - Dedicated ERROR log file for quick triage.
    """
    logger = logging.getLogger(spider_name)
    logger.setLevel(logging.DEBUG)

    # Avoid duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(
        ColoredFormatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(ch)

    # Structured JSON file handler
    json_fh = logging.FileHandler(
        log_dir / f"{spider_name}_{datetime.now().strftime('%Y%m%d')}.jsonl",
        encoding="utf-8",
    )
    json_fh.setLevel(logging.DEBUG)
    json_fh.setFormatter(StructuredJSONFormatter())
    logger.addHandler(json_fh)

    # Error file handler
    err_fh = logging.FileHandler(
        log_dir / f"{spider_name}_errors_{datetime.now().strftime('%Y%m%d')}.log",
        encoding="utf-8",
    )
    err_fh.setLevel(logging.ERROR)
    err_fh.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s\n"
            "File \"%(pathname)s\", line %(lineno)d\n"
        )
    )
    logger.addHandler(err_fh)

    return logger


# Global module logger; spider will override with setup_production_logging.
logger = setup_production_logging()


# ============================================================================
# JSON-SAFE SERIALIZATION UTILITIES
# ============================================================================


def to_json_safe(obj: Any) -> Any:
    """
    Convert nested structures (dataclasses, Enums, sets, etc.) to JSON-serializable
    types. This is the single canonical encoder used before yielding items.
    """
    # Dataclasses -> dict
    if is_dataclass(obj):
        return {k: to_json_safe(v) for k, v in asdict(obj).items()}

    # Plain dict
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}

    # Sequences / sets
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(v) for v in obj]

    # Enums or objects with .value
    if hasattr(obj, "value"):
        return getattr(obj, "value")

    # Fallback repr for unknown non-primitive objects
    if not isinstance(obj, (str, int, float, bool)) and obj is not None:
        return repr(obj)

    return obj


# Backwards-compatible alias used in parts of your existing code
tojsonsafe = to_json_safe  # type: ignore


# ============================================================================
# BAYESIAN CONFIG & HELPERS
# ============================================================================


@dataclass
class BayesianConfig:
    """
    Bayesian configuration for a given signal pattern.

    Attributes
    ----------
    prior_odds:
        Base odds before seeing this signal (p / (1 - p)).
    lr_positive:
        Likelihood ratio if the pattern is present.
    lr_negative:
        Likelihood ratio if the pattern is absent.
    max_impact_delta:
        Clamp on probability change (0–1) in absolute terms.
    """

    prior_odds: float
    lr_positive: float
    lr_negative: float
    max_impact_delta: float


@dataclass
class BayesianUpdateResult:
    """Container for a multi-step Bayesian update explanation."""

    base_prob: float
    final_prob: float
    contributions: List[Dict[str, Any]]


def prob_to_odds(p: float) -> float:
    """Convert probability to odds, with numerical stability guards."""
    p = max(1e-6, min(1.0 - 1e-6, p))
    return p / (1.0 - p)


def odds_to_prob(odds: float) -> float:
    """Convert odds to probability, with numerical stability guards."""
    if odds <= 0:
        return 1e-6
    p = odds / (1.0 + odds)
    return max(1e-6, min(1.0 - 1e-6, p))


def clamp_delta(base: float, candidate: float, max_delta: float) -> float:
    """
    Clamp |candidate - base| to max_delta, preserving direction.
    Keeps Bayesian updates from over-shooting on noisy text.
    """
    candidate = max(1e-6, min(1.0 - 1e-6, candidate))
    delta = candidate - base
    if delta > max_delta:
        return base + max_delta
    if delta < -max_delta:
        return base - max_delta
    return candidate


def bayesian_update_single(
    base_prob: float,
    config: BayesianConfig,
    signal_present: bool = True,
) -> Tuple[float, float]:
    """
    Apply a single BayesianConfig to a base probability.

    Returns
    -------
    (old_prob, new_prob)
    """
    prior_odds = prob_to_odds(base_prob)
    updated_odds = prior_odds * (config.lr_positive if signal_present else config.lr_negative)
    raw_new_prob = odds_to_prob(updated_odds)
    new_prob = clamp_delta(base_prob, raw_new_prob, config.max_impact_delta)
    return base_prob, new_prob


def bayesian_update_bundle(
    base_prob: float,
    bayes_configs: List[Tuple[str, BayesianConfig]],
) -> BayesianUpdateResult:
    """
    Apply a sequence of BayesianConfig updates in order and record
    their individual contributions for explainability.
    """
    current_prob = base_prob
    contributions: List[Dict[str, Any]] = []

    for name, cfg in bayes_configs:
        old_p, new_p = bayesian_update_single(current_prob, cfg, signal_present=True)
        contributions.append(
            {
                "signal": name,
                "before": round(old_p, 4),
                "after": round(new_p, 4),
                "delta": round(new_p - old_p, 4),
            }
        )
        current_prob = new_p

    return BayesianUpdateResult(base_prob=base_prob, final_prob=current_prob, contributions=contributions)


# ============================================================================
# CONFIDENCE SCORING
# ============================================================================


def calculate_confidence_score(factors: Dict[str, float]) -> float:
    """
    Calculate a composite confidence score from multiple factors.

    Expected factor keys (0.0–1.0 each, missing -> 0.0):
      - "pattern_match"
      - "context_relevance"
      - "source_authority"
      - "evidence_strength"
      - "cross_validation"
    """
    if not factors:
        return 0.0

    weights: Dict[str, float] = {
        "pattern_match": 0.30,
        "context_relevance": 0.25,
        "source_authority": 0.20,
        "evidence_strength": 0.15,
        "cross_validation": 0.10,
    }

    weighted_sum = 0.0
    for key, weight in weights.items():
        value = float(factors.get(key, 0.0))
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"Confidence factor '{key}' out of range: {value}")
        weighted_sum += value * weight

    return max(0.0, min(1.0, weighted_sum))


# Backwards-compatible alias for older code paths
def calculateconfidencescore(factors: Dict[str, float]) -> float:  # type: ignore
    return calculate_confidence_score(factors)


# ============================================================================
# TEXT NORMALIZATION & DATE HELPERS
# ============================================================================


def normalize_text(text: str) -> str:
    """
    Normalize text for reliable pattern matching:

    - Lowercase
    - Collapse all whitespace
    - Strip common punctuation
    """
    if not text:
        return ""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[-\.\,\!\?\(\)\[\]\"\'/\\:;]+", " ", text)
    return text.strip()


# Backwards-compatible alias used throughout your current stack
def normalizetext(text: str) -> str:  # type: ignore
    return normalize_text(text)


def extract_dates_from_text(text: str) -> List[str]:
    """
    Extract date-like patterns from text using regex heuristics.

    Captures:
    - DD/MM/YYYY, MM-DD-YYYY
    - Month DD, YYYY
    - YYYY-MM-DD
    - Q1–Q4 YYYY
    """
    if not text:
        return []

    patterns = [
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",            # 12/31/2025 or 12-31-25
        r"\b[A-Za-z]{3,9}\s+\d{1,2},\s*\d{4}\b",         # January 5, 2024
        r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",              # 2024-01-05
        r"\bQ[1-4]\s+\d{4}\b",                           # Q1 2024
    ]

    results: List[str] = []
    for pattern in patterns:
        results.extend(re.findall(pattern, text, flags=re.IGNORECASE))

    # Deduplicate while preserving order
    seen: Set[str] = set()
    unique_results: List[str] = []
    for r in results:
        if r not in seen:
            seen.add(r)
            unique_results.append(r)

    return unique_results


# ============================================================================
# ID GENERATION
# ============================================================================


def generate_signal_id() -> str:
    """Generate a globally unique, human-readable signal ID."""
    return f"SIG-{uuid.uuid4().hex[:16].upper()}"


# Backwards-compatible alias
generatesignalid = generate_signal_id  # type: ignore

"""
Advanced Strategic CI Spider – Part 2/7
Enums and centralized CIKnowledgeBase (patterns, priors, ESG topics, etc.).
"""

# ============================================================================
# ENUMERATIONS
# ============================================================================


class ClinicalPhaseEnum(Enum):
    """
    Canonical clinical phase enum used in CIKnowledgeBase.PHASE_TIMELINES
    and Level 4 risk modeling.
    """

    PRECLINICAL = "PRECLINICAL"
    PHASE1 = "PHASE1"
    PHASE2 = "PHASE2"
    PHASE3 = "PHASE3"
    PIVOTAL = "PIVOTAL"
    NDA_BLA_FILED = "NDA_BLA_FILED"

    def __str__(self) -> str:
        return self.value


# Backwards-compatible alias used in some helpers
ClinicalPhase = ClinicalPhaseEnum  # type: ignore


class ESGMaterialityEnum(Enum):
    """
    Materiality tiers for ESG topics, used in CIKnowledgeBase.ESG_TOPICS
    and Level 2 / 4 impact scoring.
    """

    TIER1_CRITICAL = "TIER1_CRITICAL"
    TIER2_IMPORTANT = "TIER2_IMPORTANT"
    TIER3_EMERGING = "TIER3_EMERGING"

    def __str__(self) -> str:
        return self.value


# Backwards-compatible alias
ESGMateriality = ESGMaterialityEnum  # type: ignore


# ============================================================================
# CENTRAL KNOWLEDGE BASE
# ============================================================================


class CIKnowledgeBase:
    """
    Centralized, investor-grade knowledge base for pharmaceutical CI extraction.

    Each high-impact regulatory/clinical pattern may include a BayesianConfig
    under key "bayes" so Level 4 can update approval probabilities in a
    controlled, explainable way. [file:138]
    """

    # ----------------------------------------------------------------------
    # 1. REGULATORY PATTERNS (with Bayesian configs where relevant)
    # ----------------------------------------------------------------------

    REGULATORYPATTERNS: Dict[str, Dict[str, Any]] = {
        "fdaapproval": {
            "patterns": [
                r"fda\s+approv(?:al|ed)",
                r"granted\s+(?:fda\s+)?approv(?:al|ed)",
                r"receiv(?:ed|ing)\s+(?:fda\s+)?approv(?:al|ed)",
                r"approv(?:al|ed)\s+by\s+(?:the\s+)?fda",
                r"full\s+approv(?:al|ed)",
            ],
            "signaltype": "DRUGAPPROVAL",
            "impact": "CRITICAL",
            "posture": "OFFENSIVE",
            "catalysttype": "regulatorymilestone",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "immediate",
            "revenueimpact": "HIGH",
            "confidencebaseline": 0.90,
            "bayes": BayesianConfig(
                prior_odds=4.0,      # prior ~80% odds at filing
                lr_positive=6.0,     # strong confirming evidence
                lr_negative=0.2,     # strong negative if expected approval absent
                max_impact_delta=0.25,  # clamp to ±25pp
            ),
        },
        "breakthroughdesignation": {
            "patterns": [
                r"breakthrough\s+(?:therapy\s+)?designat(?:ion|ed)",
                r"granted\s+breakthrough\s+(?:therapy\s+)?status",
                r"receiv(?:ed|ing)\s+breakthrough\s+designation",
                r"fda\s+breakthrough",
            ],
            "signaltype": "BREAKTHROUGHDESIGNATION",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalysttype": "regulatoryacceleration",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "6-12months",
            "approvalprobabilityboost": 0.15,
            "confidencebaseline": 0.85,
            "bayes": BayesianConfig(
                prior_odds=1.5,
                lr_positive=2.0,
                lr_negative=0.7,
                max_impact_delta=0.10,
            ),
        },
        "fasttrack": {
            "patterns": [
                r"fast\s+track\s+designat(?:ion|ed)",
                r"granted\s+fast\s+track",
                r"receiv(?:ed|ing)\s+fast\s+track",
            ],
            "signaltype": "FASTTRACKDESIGNATION",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",
            "catalysttype": "regulatoryacceleration",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "6-18months",
            "approvalprobabilityboost": 0.10,
            "confidencebaseline": 0.80,
            "bayes": BayesianConfig(
                prior_odds=1.2,
                lr_positive=1.6,
                lr_negative=0.85,
                max_impact_delta=0.07,
            ),
        },
        "orphandrug": {
            "patterns": [
                r"orphan\s+drug\s+designat(?:ion|ed)",
                r"granted\s+orphan\s+(?:drug\s+)?status",
                r"receiv(?:ed|ing)\s+orphan\s+designation",
            ],
            "signaltype": "ORPHANDRUGSTATUS",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalysttype": "regulatoryincentive",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "variable",
            "pricingpower": "VERYHIGH",
            "marketexclusivityyears": 7,
            "confidencebaseline": 0.85,
            "bayes": BayesianConfig(
                prior_odds=1.8,
                lr_positive=1.7,
                lr_negative=0.8,
                max_impact_delta=0.09,
            ),
        },
        "priorityreview": {
            "patterns": [
                r"priority\s+review\s+(?:status|designation|granted)",
                r"granted\s+priority\s+review",
                r"receiv(?:ed|ing)\s+priority\s+review",
            ],
            "signaltype": "PRIORITYREVIEW",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalysttype": "regulatoryacceleration",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "6monthsvs10",
            "confidencebaseline": 0.82,
            "bayes": BayesianConfig(
                prior_odds=1.3,
                lr_positive=1.8,
                lr_negative=0.8,
                max_impact_delta=0.08,
            ),
        },
        "completeresponseletter": {
            "patterns": [
                r"complete\s+response\s+letter",
                r"\bCRL\b",
                r"receiv(?:ed|ing)\s+(?:a\s+)?CRL",
                r"issued\s+(?:a\s+)?complete\s+response",
            ],
            "signaltype": "REGULATORYSETBACK",
            "impact": "CRITICAL",
            "posture": "DEFENSIVE",
            "catalysttype": "regulatorydelay",
            "investorlens": "RISK",
            "typicaltimeframe": "12-24monthsdelay",
            "approvalprobabilitypenalty": -0.30,
            "confidencebaseline": 0.88,
            "bayes": BayesianConfig(
                prior_odds=3.0,       # high odds pre-CRL
                lr_positive=0.15,     # large negative surprise
                lr_negative=1.2,
                max_impact_delta=0.35,
            ),
        },
        "clinicalhold": {
            "patterns": [
                r"clinical\s+hold",
                r"fda\s+plac(?:ed|ing)\s+(?:a\s+)?hold",
                r"trial\s+(?:plac(?:ed|ing)\s+on\s+)?hold",
                r"halt(?:ed|ing)\s+(?:the\s+)?(?:clinical\s+)?trial",
            ],
            "signaltype": "CLINICALHOLDSETBACK",
            "impact": "CRITICAL",
            "posture": "DEFENSIVE",
            "catalysttype": "safetyregulatory",
            "investorlens": "RISK",
            "typicaltimeframe": "6-18monthsdelay",
            "approvalprobabilitypenalty": -0.40,
            "confidencebaseline": 0.92,
            "bayes": BayesianConfig(
                prior_odds=2.5,
                lr_positive=0.20,
                lr_negative=1.1,
                max_impact_delta=0.30,
            ),
        },
        "warningletter": {
            "patterns": [
                r"warning\s+letter",
                r"fda\s+warning",
                r"receiv(?:ed|ing)\s+(?:a\s+)?warning\s+letter",
                r"regulatory\s+warning",
            ],
            "signaltype": "REGULATORYWARNING",
            "impact": "HIGH",
            "posture": "DEFENSIVE",
            "catalysttype": "compliancerisk",
            "investorlens": "RISK",
            "typicaltimeframe": "immediate",
            "operationalimpact": "MEDIUM",
            "confidencebaseline": 0.85,
            "bayes": BayesianConfig(
                prior_odds=1.5,
                lr_positive=0.5,
                lr_negative=1.1,
                max_impact_delta=0.15,
            ),
        },
        "emaapproval": {
            "patterns": [
                r"ema\s+approv(?:al|ed)",
                r"european\s+medicines\s+agency\s+approv(?:al|ed)",
                r"granted\s+(?:ema\s+)?approv(?:al|ed)\s+in\s+europe",
                r"eu\s+approv(?:al|ed)",
            ],
            "signaltype": "DRUGAPPROVAL",
            "impact": "CRITICAL",
            "posture": "OFFENSIVE",
            "catalysttype": "regulatorymilestone",
            "investorlens": "OPPORTUNITY",
            "geographicscope": "EUROPE",
            "confidencebaseline": 0.88,
            "bayes": BayesianConfig(
                prior_odds=3.0,
                lr_positive=4.0,
                lr_negative=0.3,
                max_impact_delta=0.20,
            ),
        },
    }

    # New-style alias for consistency in newer code
    REGULATORY_PATTERNS = REGULATORYPATTERNS

    # ----------------------------------------------------------------------
    # 2. CLINICAL PATTERNS (with Bayesian configs)
    # ----------------------------------------------------------------------

    CLINICAL_PATTERNS: Dict[str, Dict[str, Any]] = {
        "phase3initiation": {
            "patterns": [
                r"initiat(?:ed|ing)\s+phase\s+(?:3|iii|III)",
                r"launch(?:ed|ing)\s+phase\s+(?:3|iii|III)",
                r"start(?:ed|ing)\s+phase\s+(?:3|iii|III)",
                r"enroll(?:ed|ing)\s+(?:first\s+patient\s+in\s+)?phase\s+(?:3|iii|III)",
            ],
            "signaltype": "CLINICALTRIALADVANCEMENT",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalysttype": "pipelineprogression",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "24-36monthstodata",
            "approvalprobability": 0.58,
            "confidencebaseline": 0.80,
            "phase": "PHASE3",
            "bayes": BayesianConfig(
                prior_odds=1.8,
                lr_positive=1.5,
                lr_negative=0.8,
                max_impact_delta=0.08,
            ),
        },
        "phase3positive": {
            "patterns": [
                r"phase\s+(?:3|iii|III)\s+(?:met|achiev(?:ed|ing))\s+(?:primary\s+)?endpoint",
                r"positive\s+(?:top-?line\s+)?(?:phase\s+(?:3|iii|III)\s+)?results?",
                r"successful\s+phase\s+(?:3|iii|III)",
                r"statistically\s+significant.*phase\s+(?:3|iii|III)",
            ],
            "signaltype": "CLINICALTRIALADVANCEMENT",
            "impact": "CRITICAL",
            "posture": "OFFENSIVE",
            "catalysttype": "clinicalreadout",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "6-12monthstofiling",
            "approvalprobabilityboost": 0.25,
            "confidencebaseline": 0.88,
            "phase": "PHASE3",
            "bayes": BayesianConfig(
                prior_odds=2.5,
                lr_positive=4.0,
                lr_negative=0.3,
                max_impact_delta=0.30,
            ),
        },
        "phase3miss": {
            "patterns": [
                r"phase\s+(?:3|iii|III)\s+(?:fail(?:ed|ure)|miss(?:ed|ing)|did\s+not\s+meet)\s+(?:primary\s+)?endpoint",
                r"negative\s+(?:phase\s+(?:3|iii|III)\s+)?results?",
                r"unsuccessful\s+phase\s+(?:3|iii|III)",
                r"disappointing\s+phase\s+(?:3|iii|III)",
            ],
            "signaltype": "CLINICALFAILURE",
            "impact": "CRITICAL",
            "posture": "DEFENSIVE",
            "catalysttype": "clinicalfailure",
            "investorlens": "RISK",
            "typicaltimeframe": "immediateimpact",
            "approvalprobabilitypenalty": -0.70,
            "confidencebaseline": 0.90,
            "phase": "PHASE3",
            "bayes": BayesianConfig(
                prior_odds=2.5,
                lr_positive=0.10,
                lr_negative=1.5,
                max_impact_delta=0.50,
            ),
        },
        "phase2positive": {
            "patterns": [
                r"phase\s+(?:2|ii|II)\s+(?:met|achiev(?:ed|ing))\s+(?:primary\s+)?endpoint",
                r"positive\s+(?:top-?line\s+)?(?:phase\s+(?:2|ii|II)\s+)?(?:results?|data)",
                r"proof[- ]of[- ]concept",
                r"dose[- ]finding\s+(?:study\s+)?success",
            ],
            "signaltype": "CLINICALTRIALADVANCEMENT",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",
            "catalysttype": "clinicalvalidation",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "12-24monthstophase3",
            "approvalprobability": 0.29,
            "confidencebaseline": 0.75,
            "phase": "PHASE2",
            "bayes": BayesianConfig(
                prior_odds=1.4,
                lr_positive=2.2,
                lr_negative=0.6,
                max_impact_delta=0.15,
            ),
        },
        "enrollmentcomplete": {
            "patterns": [
                r"complet(?:ed|ing)\s+enroll(?:ment|ing)",
                r"fully\s+enroll(?:ed|ing)",
                r"last\s+patient\s+(?:enroll(?:ed|ing)|in)",
                r"enrollment\s+(?:complete(?:d)?|finish(?:ed)?)",
            ],
            "signaltype": "CLINICALTRIALADVANCEMENT",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",
            "catalysttype": "trialmilestone",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "12-18monthstoreadout",
            "confidencebaseline": 0.78,
            "phase": "PHASE3",
            "bayes": BayesianConfig(
                prior_odds=1.0,
                lr_positive=1.4,
                lr_negative=0.9,
                max_impact_delta=0.06,
            ),
        },
        "dmcrecommendation": {
            "patterns": [
                r"data\s+monitoring\s+committee",
                r"\bDMC\b.*recommend(?:ed|s|ation)",
                r"independent\s+data\s+committee",
                r"(?:continue|stop)\s+the\s+trial.*DMC",
            ],
            "signaltype": "CLINICALTRIALADVANCEMENT",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",  # context-dependent
            "catalysttype": "interimreview",
            "investorlens": "NEUTRAL",  # can be positive or negative
            "typicaltimeframe": "immediatesignal",
            "confidencebaseline": 0.70,
            "phase": "PHASE2_3",
            "bayes": BayesianConfig(
                prior_odds=1.6,
                lr_positive=1.3,
                lr_negative=0.9,
                max_impact_delta=0.05,
            ),
        },
        "trialdiscontinuation": {
            "patterns": [
                r"discontinu(?:ed|ing)\s+(?:the\s+)?(?:clinical\s+)?trial",
                r"terminat(?:ed|ing)\s+(?:the\s+)?(?:development|trial|study)",
                r"halt(?:ed|ing)\s+development",
                r"abandon(?:ed|ing)\s+(?:the\s+)?program",
            ],
            "signaltype": "CLINICALHOLDSETBACK",
            "impact": "CRITICAL",
            "posture": "DEFENSIVE",
            "catalysttype": "programtermination",
            "investorlens": "RISK",
            "typicaltimeframe": "immediate",
            "approvalprobabilitypenalty": -1.0,
            "confidencebaseline": 0.92,
            "bayes": BayesianConfig(
                prior_odds=1.8,
                lr_positive=0.05,
                lr_negative=1.3,
                max_impact_delta=0.60,
            ),
        },
    }

    # Legacy alias for existing code
    CLINICALPATTERNS = CLINICAL_PATTERNS

    # ----------------------------------------------------------------------
    # 3. COMMERCIAL / MARKET PATTERNS (non-Bayesian, but investor-critical)
    # ----------------------------------------------------------------------

    COMMERCIAL_PATTERNS: Dict[str, Dict[str, Any]] = {
        "product_launch": {
            "patterns": [
                r"launch(?:ed|ing)\s+(?:our\s+)?(?:new\s+)?(?:product|drug|therapy|treatment)",
                r"commercializ(?:ed|ing|ation)",
                r"now\s+available\s+(?:for\s+patients|in\s+(?:the\s+)?market)",
                r"introduc(?:ed|ing)\s+(?:to\s+(?:the\s+)?market)",
            ],
            "signal_type": "PRODUCTLAUNCH",
            "impact": "CRITICAL",
            "posture": "OFFENSIVE",
            "catalyst_type": "revenue_inflection",
            "investor_lens": "OPPORTUNITY",
            "typical_timeframe": "0-6_months_revenue",
            "revenue_ramp_profile": "IMMEDIATE",
            "confidence_baseline": 0.85,
        },
        "market_expansion": {
            "patterns": [
                r"expand(?:ed|ing)\s+(?:to|into)\s+(?:new\s+)?(?:markets?|geographies|countries)",
                r"launch(?:ed|ing)\s+in\s+(?:\w+\s+)?(?:market|country|region)",
                r"enter(?:ed|ing)\s+(?:the\s+)?(?:\w+\s+)?market",
                r"geographic(?:al)?\s+expansion",
            ],
            "signal_type": "MARKETEXPANSION",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalyst_type": "geographic_growth",
            "investor_lens": "OPPORTUNITY",
            "typical_timeframe": "6-12_months_revenue",
            "confidence_baseline": 0.80,
        },
        "pricing_pressure": {
            "patterns": [
                r"pric(?:e|ing)\s+(?:pressure|erosion|headwinds)",
                r"lower(?:ed|ing)\s+pric(?:e|es)",
                r"reduc(?:ed|ing|tion)\s+in\s+(?:average\s+)?pric(?:e|ing)",
                r"generic\s+(?:competition|entry)",
                r"biosimilar\s+(?:competition|launch)",
            ],
            "signal_type": "PRICINGPRESSURE",
            "impact": "HIGH",
            "posture": "DEFENSIVE",
            "catalyst_type": "margin_compression",
            "investor_lens": "RISK",
            "typical_timeframe": "immediate",
            "margin_impact": "NEGATIVE",
            "confidence_baseline": 0.82,
        },
        "loss_of_exclusivity": {
            "patterns": [
                r"loss\s+of\s+exclusivity",
                r"\bLOE\b",
                r"patent\s+expir(?:y|ation|ed|ing)",
                r"exclusivity\s+period\s+end(?:s|ed|ing)",
            ],
            "signal_type": "LOSSOFEXCLUSIVITY",
            "impact": "CRITICAL",
            "posture": "DEFENSIVE",
            "catalyst_type": "patent_cliff",
            "investor_lens": "RISK",
            "typical_timeframe": "immediate_to_12_months",
            "revenue_decline_typical": 0.80,  # 80% decline expected
            "confidence_baseline": 0.92,
        },
        "reimbursement_win": {
            "patterns": [
                r"reimbursement\s+(?:approv(?:al|ed)|secured|granted)",
                r"(?:favorable|positive)\s+(?:coverage|reimbursement)\s+decision",
                r"added\s+to\s+(?:formulary|preferred\s+list)",
                r"payer\s+coverage\s+(?:expand(?:ed|ing)|secured)",
            ],
            "signal_type": "REIMBURSEMENTAPPROVAL",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalyst_type": "market_access",
            "investor_lens": "OPPORTUNITY",
            "typical_timeframe": "3-6_months_revenue_impact",
            "confidence_baseline": 0.80,
        },
    }

    COMMERCIALPATTERNS = COMMERCIAL_PATTERNS  # legacy alias

    CORPORATE_PATTERNS: Dict[str, Dict[str, Any]] = {
        "acquisition": {
            "patterns": [
                r"acquir(?:ed|ing)\s+.+?\s+for\s+\$?[0-9,.]+\s*(?:million|billion)?",
                r"purchase(?:d|ing)\s+.+?\s+for\s+\$?[0-9,.]+\s*(?:million|billion)?",
                r"bought\s+.+?\s+for\s+\$?[0-9,.]+\s*(?:million|billion)?",
                r"completed\s+the\s+acquisition\s+of",
            ],
            "signaltype": "MERGERACQUISITION",
            "impact": "CRITICAL",
            "posture": "OFFENSIVE",
            "catalysttype": "inorganicgrowth",
            "investorlens": "OPPORTUNITY",  # context-dependent in Level 3–4
            "typicaltimeframe": "12-24monthsintegration",
            "balancesheetimpact": "DILUTIVESHORTTERM",
            "confidencebaseline": 0.90,
        },
        "partnership": {
            "patterns": [
                r"partnership\s+with",
                r"collaborat(?:ion|ing)\s+agreement\s+with",
                r"strategic\s+alliance\s+with",
                r"joint\s+venture\s+with",
            ],
            "signaltype": "PARTNERSHIPALLIANCE",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalysttype": "capabilityenhancement",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "12-36monthsvalue",
            "confidencebaseline": 0.82,
        },
        "licensing_in": {
            "patterns": [
                r"in[-\s]?licens(?:ed|ing)",
                r"licensing\s+agreement\s+to\s+acquire\s+.+?\s+for",
                r"acquired\s+global\s+rights\s+to",
                r"option\s+to\s+license",
            ],
            "signaltype": "LICENSINGDEAL",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",
            "catalysttype": "pipelineexpansion",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "24-48monthsvalue",
            "confidencebaseline": 0.78,
        },
        "licensing_out": {
            "patterns": [
                r"out[-\s]?licens(?:ed|ing)",
                r"grant(?:ed|ing)\s+exclusive\s+.*\s+rights\s+to",
                r"licens(?:ed|ing)\s+our\s+technology\s+to",
            ],
            "signaltype": "LICENSINGDEAL",
            "impact": "MEDIUM",
            "posture": "SUSTAINING",
            "catalysttype": "monetization",
            "investorlens": "NEUTRAL",
            "typicaltimeframe": "immediateupfront",
            "confidencebaseline": 0.80,
        },
        "divestiture": {
            "patterns": [
                r"divest(?:ed|iture|ing)",
                r"sell(?:ing|s|sold)\s+(?:our\s+|the\s+).+?(?:business|division|unit)",
                r"disposal\s+of\s+.+?(?:business|unit|asset)",
                r"exit(?:ed|ing)\s+the\s+.+?\s+business|market",
            ],
            "signaltype": "DIVESTITURE",
            "impact": "HIGH",
            "posture": "TRANSFORMATIVE",
            "catalysttype": "portfoliooptimization",
            "investorlens": "NEUTRAL",
            "typicaltimeframe": "6-12monthsclose",
            "confidencebaseline": 0.85,
        },
        "leadership_change": {
            "patterns": [
                r"appoint(?:ed|ing)\s+new\s+.*\s+(?:chief|ceo|cfo|head\s+of)",
                r"(?:ceo|cfo|president)\s+(?:transition|departure|resign(?:ed|ation)|retir(?:ed|ement))",
                r"named\s+as\s+.*\s+(?:chief|ceo|cfo)",
                r"succession\s+plan",
            ],
            "signaltype": "LEADERSHIPCHANGE",
            "impact": "MEDIUM",
            "posture": "NEUTRAL",
            "catalysttype": "managementtransition",
            "investorlens": "NEUTRAL",
            "typicaltimeframe": "3-6monthsstabilization",
            "confidencebaseline": 0.88,
        },
        "restructuring": {
            "patterns": [
                r"restructur(?:e|ing|ed)",
                r"cost[-\s]?cutting\s+(?:program|initiative)",
                r"workforce\s+reduction",
                r"streamlin(?:e|ing)\s+operations",
                r"operational\s+efficiency\s+program",
            ],
            "signaltype": "ORGANIZATIONALRESTRUCTURING",
            "impact": "MEDIUM",
            "posture": "DEFENSIVE",
            "catalysttype": "costcontrol",
            "investorlens": "RISK",
            "typicaltimeframe": "6-12monthssavings",
            "confidencebaseline": 0.80,
        },
    }

    CORPORATEPATTERNS = CORPORATE_PATTERNS  # legacy alias

    # ------------------------------------------------------------------
    # 5. FINANCIAL PATTERNS
    # ------------------------------------------------------------------

    FINANCIAL_PATTERNS: Dict[str, Dict[str, Any]] = {
        "capital_raise": {
            "patterns": [
                r"rais(?:ed|ing)\s+\$?[0-9,.]+\s*(?:million|billion)?.+?(?:equity|debt|financing|offering)",
                r"completed\s+(?:a\s+)?public\s+offering\s+of",
                r"issued\s+(?:debt|bonds|convertible)",
                r"equity\s+financing",
            ],
            "signaltype": "CAPITALRAISE",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",  # or defensive if distressed
            "catalysttype": "balancesheet",
            "investorlens": "NEUTRAL",
            "typicaltimeframe": "immediate",
            "dilutionrisk": "POTENTIAL",
            "confidencebaseline": 0.85,
        },
        "rd_investment_increase": {
            "patterns": [
                r"increas(?:ed|ing)\s+R&D\s+(?:spend|investment)",
                r"expand(?:ed|ing)\s+R&D\s+pipeline\s+investment",
                r"accelerat(?:ed|ing)\s+R&D\s+innovation\s+spend",
            ],
            "signaltype": "RDINVESTMENTINCREASE",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",
            "catalysttype": "growthinvestment",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "24-48monthspayoff",
            "confidencebaseline": 0.75,
        },
        "cost_reduction": {
            "patterns": [
                r"cost\s+(?:savings|reduction|cutting)\s+(?:program|initiative)",
                r"achiev(?:ed|ing)\s+\$?[0-9,.]+\s*(?:million|billion)?\s+in\s+savings",
                r"operational\s+efficiency\s+gains",
            ],
            "signaltype": "COSTREDUCTIONPROGRAM",
            "impact": "MEDIUM",
            "posture": "DEFENSIVE",
            "catalysttype": "marginprotection",
            "investorlens": "NEUTRAL",
            "typicaltimeframe": "6-12months",
            "confidencebaseline": 0.78,
        },
        "share_buyback": {
            "patterns": [
                r"share\s+(?:buyback|repurchase)\s+program",
                r"authorized\s+\$?[0-9,.]+\s*(?:million|billion)?\s+(?:buyback|repurchase)",
                r"return(?:ing)?\s+capital\s+to\s+shareholders",
            ],
            "signaltype": "SHAREBUYBACK",
            "impact": "MEDIUM",
            "posture": "SUSTAINING",
            "catalysttype": "capitalreturn",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "12-24months",
            "confidencebaseline": 0.82,
        },
        "dividend_increase": {
            "patterns": [
                r"increas(?:ed|ing)\s+quarterly\s+dividend",
                r"rais(?:ed|ing)\s+dividend",
                r"dividend\s+growth",
            ],
            "signaltype": "DIVIDENDCHANGE",
            "impact": "LOW",
            "posture": "SUSTAINING",
            "catalysttype": "capitalreturn",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "immediate",
            "confidencebaseline": 0.88,
        },
        "dividend_cut": {
            "patterns": [
                r"(?:cut|reduc(?:ed|ing)|suspend(?:ed|ing))\s+dividend",
                r"dividend\s+(?:suspension|reduction)",
            ],
            "signaltype": "DIVIDENDCHANGE",
            "impact": "HIGH",
            "posture": "DEFENSIVE",
            "catalysttype": "financialdistress",
            "investorlens": "RISK",
            "typicaltimeframe": "immediate",
            "confidencebaseline": 0.90,
        },
    }

    FINANCIALPATTERNS = FINANCIAL_PATTERNS  # legacy alias

    # ------------------------------------------------------------------
    # 6. ESG PATTERNS
    # ------------------------------------------------------------------

    ESG_PATTERNS: Dict[str, Dict[str, Any]] = {
        "esg_initiative": {
            "patterns": [
                r"ESG\s+initiative|ESG\s+commitment|ESG\s+program|ESG\s+strategy",
                r"environmental,\s+social,\s+and\s+governance",
                r"sustainability\s+(?:initiative|commitment|goals?)",
                r"net[-\s]?zero\s+(?:commitment|target|goal)",
            ],
            "signaltype": "ESGINITIATIVE",
            "impact": "LOW",
            "posture": "SUSTAINING",
            "catalysttype": "stakeholdermanagement",
            "investorlens": "NEUTRAL",
            "typicaltimeframe": "longterm",
            "confidencebaseline": 0.70,
        },
        "compliance_violation": {
            "patterns": [
                r"(?:compliance|regulatory)\s+violation",
                r"consent\s+decree",
                r"(?:fine|penalty)\s+of\s+\$?[0-9,.]+\s*(?:million|billion)?",
                r"(?:DOJ|department\s+of\s+justice)\s+(?:investigation|settlement)",
            ],
            "signaltype": "COMPLIANCEVIOLATION",
            "impact": "HIGH",
            "posture": "DEFENSIVE",
            "catalysttype": "legalregulatoryrisk",
            "investorlens": "RISK",
            "typicaltimeframe": "immediate",
            "financialimpact": "NEGATIVE",
            "confidencebaseline": 0.88,
        },
        "patient_access_program": {
            "patterns": [
                r"patient\s+(?:access|assistance)\s+program",
                r"expand(?:ed|ing)\s+access\s+to\s+.*patients",
                r"affordability\s+initiative",
            ],
            "signaltype": "ESGINITIATIVE",
            "impact": "LOW",
            "posture": "SUSTAINING",
            "catalysttype": "stakeholderrelations",
            "investorlens": "NEUTRAL",
            "typicaltimeframe": "mediumterm",
            "confidencebaseline": 0.72,
        },
    }

    ESGPATTERNS = ESG_PATTERNS  # legacy alias

    # ------------------------------------------------------------------
    # 7. DIGITAL / TECHNOLOGY PATTERNS
    # ------------------------------------------------------------------

    DIGITAL_PATTERNS: Dict[str, Dict[str, Any]] = {
        "digital_health": {
            "patterns": [
                r"digital\s+health\s+(?:platform|solution|tool)",
                r"mobile\s+(?:app|application)",
                r"telehealth|telemedicine\s+(?:platform|solution)",
                r"remote\s+patient\s+monitoring",
            ],
            "signaltype": "DIGITALHEALTHINITIATIVE",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",
            "catalysttype": "innovation",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "12-24months",
            "confidencebaseline": 0.75,
        },
        "aiml_adoption": {
            "patterns": [
                r"artificial\s+intelligence",
                r"machine\s+learning",
                r"\bAI\b",
                r"deep\s+learning",
            ],
            "signaltype": "AIMLADOPTION",
            "impact": "MEDIUM",
            "posture": "OFFENSIVE",
            "catalysttype": "capabilityenhancement",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "24-36months",
            "confidencebaseline": 0.70,
        },
        "precision_medicine": {
            "patterns": [
                r"precision\s+medicine",
                r"personalized\s+(?:medicine|therapy|treatment)",
                r"biomarker[-\s]driven",
                r"companion\s+diagnostic",
            ],
            "signaltype": "PRECISIONMEDICINESHIFT",
            "impact": "HIGH",
            "posture": "OFFENSIVE",
            "catalysttype": "therapeuticdifferentiation",
            "investorlens": "OPPORTUNITY",
            "typicaltimeframe": "24-48months",
            "confidencebaseline": 0.78,
        },
    }

    DIGITALPATTERNS = DIGITAL_PATTERNS  # legacy alias

    # ------------------------------------------------------------------
    # 8. COMPETITIVE PATTERNS
    # ------------------------------------------------------------------

    COMPETITIVE_PATTERNS: Dict[str, Dict[str, Any]] = {
        "competitor_launch": {
            "patterns": [
                r"competitor\s+launch(?:ed|ing)",
                r"rival\s+(?:drug|product)\s+launch|approval",
                r"competitive\s+entry\s+launch",
            ],
            "signaltype": "COMPETITIVELAUNCH",
            "impact": "HIGH",
            "posture": "DEFENSIVE",
            "catalysttype": "marketdisruption",
            "investorlens": "RISK",
            "typicaltimeframe": "immediate",
            "marketsharerisk": "HIGH",
            "confidencebaseline": 0.80,
        },
        "patent_challenge": {
            "patterns": [
                r"patent\s+(?:challenge|litigation|dispute)",
                r"intellectual\s+property\s+(?:challenge|litigation)",
                r"ANDA\s*\(abbreviated\s+new\s+drug\s+application\)\s+fil(?:ed|ing)",
                r"paragraph\s+(?:iii|iv|III|IV)\s+certification",
            ],
            "signaltype": "PATENTCHALLENGE",
            "impact": "HIGH",
            "posture": "DEFENSIVE",
            "catalysttype": "exclusivityrisk",
            "investorlens": "RISK",
            "typicaltimeframe": "12-36months",
            "confidencebaseline": 0.82,
        },
        "market_share_loss": {
            "patterns": [
                r"loss(?:t|ing)?\s+market\s+share",
                r"declin(?:e|ing)\s+in\s+market\s+share",
                r"erosion\s+of\s+market\s+position|share",
                r"competitive\s+pressure",
            ],
            "signaltype": "MARKETSHARESHIFT",
            "impact": "HIGH",
            "posture": "DEFENSIVE",
            "catalysttype": "competitiveloss",
            "investorlens": "RISK",
            "typicaltimeframe": "immediate",
            "confidencebaseline": 0.78,
        },
    }

    COMPETITIVEPATTERNS = COMPETITIVE_PATTERNS  # legacy alias

    # ------------------------------------------------------------------
    # 9. THERAPEUTIC AREA PRIORS
    # ------------------------------------------------------------------

    THERAPEUTIC_AREAS: Dict[str, Dict[str, Any]] = {
        "oncology": {
            "aliases": [
                "cancer",
                "tumor",
                "malignancy",
                "neoplasm",
                "carcinoma",
                "sarcoma",
                "lymphoma",
                "leukemia",
                "melanoma",
                "myeloma",
            ],
            "competitive_intensity": "extreme",
            "growth_rate": "high",
            "patent_cliff_risk": "medium",
            "innovation_velocity": "veryhigh",
            "pricing_power": "high",
            "regulatory_stringency": "high",
            "market_size_bn": 200,
            "cagr_2026_2030": 7.5,
            "typical_development_time_years": 8.5,
            "approval_probability": 0.05,  # overall from Phase 1
            "key_modalities": ["smallmolecule", "mab", "celltherapy", "adc"],
        },
        "immunology": {
            "aliases": [
                "autoimmune",
                "rheumatoid arthritis",
                "psoriasis",
                "crohn",
                "ulcerative colitis",
                "lupus",
                "ibd",
                "inflammatory",
            ],
            "competitive_intensity": "extreme",
            "growth_rate": "high",
            "patent_cliff_risk": "high",
            "innovation_velocity": "high",
            "pricing_power": "high",
            "regulatory_stringency": "medium",
            "market_size_bn": 150,
            "cagr_2026_2030": 6.8,
            "typical_development_time_years": 7.5,
            "approval_probability": 0.12,
            "key_modalities": ["mab", "smallmolecule", "jakinhibitors"],
        },
        "neuroscience": {
            "aliases": [
                "alzheimers",
                "parkinsons",
                "multiple sclerosis",
                "epilepsy",
                "depression",
                "schizophrenia",
                "migraine",
                "cns",
            ],
            "competitive_intensity": "high",
            "growth_rate": "high",
            "patent_cliff_risk": "medium",
            "innovation_velocity": "medium",
            "pricing_power": "medium",
            "regulatory_stringency": "veryhigh",
            "market_size_bn": 100,
            "cagr_2026_2030": 5.2,
            "typical_development_time_years": 9.5,
            "approval_probability": 0.08,
            "key_modalities": ["smallmolecule", "mab", "genetherapy"],
        },
        "cardiovascular": {
            "aliases": [
                "heart disease",
                "hypertension",
                "cholesterol",
                "anticoagulant",
                "statin",
                "heart failure",
                "afib",
                "cardiology",
            ],
            "competitive_intensity": "moderate",
            "growth_rate": "low",
            "patent_cliff_risk": "veryhigh",
            "innovation_velocity": "low",
            "pricing_power": "low",
            "regulatory_stringency": "medium",
            "market_size_bn": 80,
            "cagr_2026_2030": 2.5,
            "typical_development_time_years": 7.0,
            "approval_probability": 0.14,
            "key_modalities": ["smallmolecule"],
        },
        "metabolic": {
            "aliases": [
                "diabetes",
                "obesity",
                "metabolic syndrome",
                "glp-1",
                "insulin",
                "nash",
                "weight loss",
                "t2d",
                "type 2 diabetes",
            ],
            "competitive_intensity": "extreme",
            "growth_rate": "veryhigh",
            "patent_cliff_risk": "low",
            "innovation_velocity": "veryhigh",
            "pricing_power": "veryhigh",
            "regulatory_stringency": "medium",
            "market_size_bn": 120,
            "cagr_2026_2030": 12.5,
            "typical_development_time_years": 7.0,
            "approval_probability": 0.16,
            "key_modalities": ["glp1agonist", "smallmolecule", "insulin"],
        },
        "rare_diseases": {
            "aliases": ["orphan", "ultra-rare", "rare disease", "genetic disorder"],
            "competitive_intensity": "low",
            "growth_rate": "veryhigh",
            "patent_cliff_risk": "verylow",
            "innovation_velocity": "high",
            "pricing_power": "extreme",
            "regulatory_stringency": "low",
            "market_size_bn": 250,
            "cagr_2026_2030": 11.2,
            "typical_development_time_years": 6.5,
            "approval_probability": 0.27,
            "key_modalities": ["genetherapy", "enzymereplacement", "smallmolecule"],
        },
        "infectious_disease": {
            "aliases": [
                "hiv",
                "hepatitis",
                "covid",
                "antibiotic",
                "antiviral",
                "antimicrobial",
                "influenza",
                "rsv",
            ],
            "competitive_intensity": "medium",
            "growth_rate": "medium",
            "patent_cliff_risk": "high",
            "innovation_velocity": "medium",
            "pricing_power": "low",
            "regulatory_stringency": "high",
            "market_size_bn": 60,
            "cagr_2026_2030": 4.1,
            "typical_development_time_years": 6.0,
            "approval_probability": 0.19,
            "key_modalities": ["smallmolecule", "vaccine", "mab"],
        },
        "respiratory": {
            "aliases": [
                "asthma",
                "copd",
                "pulmonary",
                "lung disease",
                "cystic fibrosis",
            ],
            "competitive_intensity": "moderate",
            "growth_rate": "low",
            "patent_cliff_risk": "high",
            "innovation_velocity": "low",
            "pricing_power": "low",
            "regulatory_stringency": "medium",
            "market_size_bn": 45,
            "cagr_2026_2030": 3.2,
            "typical_development_time_years": 7.0,
            "approval_probability": 0.11,
            "key_modalities": ["smallmolecule", "mab", "inhaled"],
        },
    }

    THERAPEUTICAREAS = THERAPEUTIC_AREAS  # legacy alias

    # ------------------------------------------------------------------
    # 10. PHASE TIMELINES (per ClinicalPhaseEnum)
    # ------------------------------------------------------------------

    PHASE_TIMELINES: Dict[ClinicalPhaseEnum, Dict[str, Any]] = {
        ClinicalPhaseEnum.PRECLINICAL: {
            "duration_months": 36,
            "risk_weight": 0.95,
            "approval_probability": 0.10,
        },
        ClinicalPhaseEnum.PHASE1: {
            "duration_months": 18,
            "risk_weight": 0.85,
            "approval_probability": 0.10,
        },
        ClinicalPhaseEnum.PHASE2: {
            "duration_months": 24,
            "risk_weight": 0.70,
            "approval_probability": 0.29,
        },
        ClinicalPhaseEnum.PHASE3: {
            "duration_months": 36,
            "risk_weight": 0.45,
            "approval_probability": 0.58,
        },
        ClinicalPhaseEnum.PIVOTAL: {
            "duration_months": 30,
            "risk_weight": 0.30,
            "approval_probability": 0.75,
        },
        ClinicalPhaseEnum.NDA_BLA_FILED: {
            "duration_months": 12,
            "risk_weight": 0.15,
            "approval_probability": 0.90,
        },
    }

    PHASETIMELINES = PHASE_TIMELINES  # legacy alias

    # ------------------------------------------------------------------
    # 11. ESG TOPICS (materiality map)
    # ------------------------------------------------------------------

    ESGTOPICS: Dict[str, Dict[str, Any]] = {
        "drug_pricing": {
            "materiality": ESGMaterialityEnum.TIER1_CRITICAL,
            "linkage": "directregulatoryrisk",
            "investorrelevance": "high",
            "stakeholders": ["patients", "payers", "regulators"],
        },
        "access_to_medicine": {
            "materiality": ESGMaterialityEnum.TIER1_CRITICAL,
            "linkage": "reputationalrevenuerisk",
            "investorrelevance": "high",
            "stakeholders": ["patients", "ngos", "regulators"],
        },
        "clinical_trial_ethics": {
            "materiality": ESGMaterialityEnum.TIER2_IMPORTANT,
            "linkage": "regulatorycompliance",
            "investorrelevance": "medium",
            "stakeholders": ["patients", "regulators", "investigators"],
        },
        "data_privacy": {
            "materiality": ESGMaterialityEnum.TIER2_IMPORTANT,
            "linkage": "regulatoryoperationalrisk",
            "investorrelevance": "medium",
            "stakeholders": ["patients", "regulators"],
        },
        "carbon_emissions": {
            "materiality": ESGMaterialityEnum.TIER3_EMERGING,
            "linkage": "longtermoperational",
            "investorrelevance": "lowrising",
            "stakeholders": ["ngos", "investors", "regulators"],
        },
    }

    # ------------------------------------------------------------------
    # 12. STRATEGIC KEYWORDS (for Level 1 positioning/products)
    # ------------------------------------------------------------------

    STRATEGICKEYWORDS: Dict[str, Dict[str, Any]] = {
        "innovation": {"weight": 1.5, "category": "growth"},
        "breakthrough": {"weight": 2.0, "category": "differentiation"},
        "first-in-class": {"weight": 2.5, "category": "differentiation"},
        "best-in-class": {"weight": 2.0, "category": "competitiveadvantage"},
        "differentiated": {"weight": 1.8, "category": "competitiveadvantage"},
        "pipeline": {"weight": 1.5, "category": "growth"},
        "expansion": {"weight": 1.3, "category": "growth"},
        "launch": {"weight": 1.5, "category": "commercialization"},
        "approval": {"weight": 2.0, "category": "milestone"},
        "partnership": {"weight": 1.2, "category": "capability"},
    }

    STRATEGICKEYWORDS_ALIASES = STRATEGICKEYWORDS

    # ------------------------------------------------------------------
    # 13. FINANCIAL KEYWORDS (simple frequency-based signals)
    # ------------------------------------------------------------------

    FINANCIALKEYWORDS: Dict[str, Dict[str, Any]] = {
        "revenue": {
            "type": "performance",
            "signal": "NEUTRAL",
            "weight": 1.0,
        },
        "earnings": {
            "type": "performance",
            "signal": "NEUTRAL",
            "weight": 1.2,
        },
        "guidance": {
            "type": "forwardlooking",
            "signal": "NEUTRAL",
            "weight": 1.5,
        },
        "pipeline": {
            "type": "strategic",
            "signal": "POSITIVE",
            "weight": 1.3,
        },
        "innovation": {
            "type": "strategic",
            "signal": "POSITIVE",
            "weight": 1.1,
        },
        "margin": {
            "type": "efficiency",
            "signal": "NEUTRAL",
            "weight": 1.0,
        },
    }

    FINANCIAL_KEYWORDS = FINANCIALKEYWORDS  # alias for Level 2 usage


# ============================================================================
# BAYESIAN HELPERS USING CIKnowledgeBase
# ============================================================================


def infer_base_approval_prob(therapeutic_area: str, current_phase: str) -> float:
    """
    Infer a base approval probability from therapeutic area and phase,
    averaging TA-level and phase-level priors. [file:138]
    """
    ta_cfg = CIKnowledgeBase.THERAPEUTIC_AREAS.get(therapeutic_area.lower(), {})
    try:
        phase_enum = ClinicalPhaseEnum[current_phase.upper()]
    except Exception:
        phase_enum = None

    phase_cfg = CIKnowledgeBase.PHASE_TIMELINES.get(phase_enum, {})

    ta_p = float(ta_cfg.get("approval_probability", 0.10))
    phase_p = float(phase_cfg.get("approval_probability", 0.10))
    base = (ta_p + phase_p) / 2.0
    return max(0.01, min(0.99, base))


def collect_bayes_configs_from_keys(keys: List[str]) -> List[Tuple[str, BayesianConfig]]:
    """
    Given a list of KB pattern keys (regulatory/clinical), collect any
    attached BayesianConfig objects. [file:138]
    """
    cfgs: List[Tuple[str, BayesianConfig]] = []
    for key in keys:
        raw = CIKnowledgeBase.REGULATORYPATTERNS.get(key) or CIKnowledgeBase.CLINICALPATTERNS.get(key)
        if not raw:
            continue
        bayes = raw.get("bayes")
        if isinstance(bayes, BayesianConfig):
            cfgs.append((key, bayes))
    return cfgs


def update_approval_probability_from_text(
    text: str,
    therapeutic_area: str,
    current_phase: str,
) -> Dict[str, Any]:
    """
    High-level Bayesian helper.

    - Derive a base approval probability from therapeutic area & phase.
    - Detect relevant regulatory/clinical signals in the text.
    - Apply Bayesian updates sequentially. [file:138]
    """
    norm_text = normalize_text(text)

    base_prob = infer_base_approval_prob(therapeutic_area, current_phase)

    def _collect_signal_bayes() -> List[Tuple[str, BayesianConfig]]:
        cfgs: List[Tuple[str, BayesianConfig]] = []

        # Regulatory patterns
        for key, cfg in CIKnowledgeBase.REGULATORYPATTERNS.items():
            patterns = cfg.get("patterns", []) or []
            if any(re.search(p, norm_text, re.IGNORECASE) for p in patterns):
                bayes = cfg.get("bayes")
                if isinstance(bayes, BayesianConfig):
                    cfgs.append((key, bayes))

        # Clinical patterns
        for key, cfg in CIKnowledgeBase.CLINICALPATTERNS.items():
            patterns = cfg.get("patterns", []) or []
            if any(re.search(p, norm_text, re.IGNORECASE) for p in patterns):
                bayes = cfg.get("bayes")
                if isinstance(bayes, BayesianConfig):
                    cfgs.append((key, bayes))

        return cfgs

    bayes_cfgs = _collect_signal_bayes()
    if not bayes_cfgs:
        return {
            "therapeutic_area": therapeutic_area,
            "phase": current_phase,
            "base_approval_probability": base_prob,
            "final_approval_probability": base_prob,
            "signals_used": [],
            "contributions": [],
        }

    result = bayesian_update_bundle(base_prob, bayes_cfgs)

    return {
        "therapeutic_area": therapeutic_area,
        "phase": current_phase,
        "base_approval_probability": result.base_prob,
        "final_approval_probability": result.final_prob,
        "signals_used": [name for name, _ in bayes_cfgs],
        "contributions": result.contributions,
    }
# ============================================================================
# CONTENT CLEANING MIXIN
# ============================================================================


class ContentCleaningMixin:
    """
    Enterprise-grade HTML content cleaning and noise suppression.

    Designed for strategic intelligence extraction rather than naive scraping. [file:138]
    """

    # Selectors for elements to drop entirely
    NOISE_SELECTORS: List[str] = [
        # Scripts & styles
        "script",
        "style",
        "noscript",
        "link[rel=stylesheet]",
        # Navigation & footers
        "nav",
        "header",
        "footer",
        ".nav",
        ".menu",
        ".navigation",
        # Ads & promos
        ".ad",
        ".ads",
        ".advertisement",
        ".banner",
        ".promo",
        "[class*=ad-]",
        "[id*=ad-]",
        "iframe[src*=doubleclick]",
        "iframe[src*=googlesyndication]",
        # Social
        ".social",
        ".share",
        ".follow",
        ".facebook",
        ".twitter",
        ".linkedin",
        ".youtube",
        "[class*=social]",
        # Forms & comments
        "form.search",
        "form.newsletter",
        ".subscribe-form",
        ".comments",
        "[id*=comments]",
        # Cookies / GDPR
        ".cookie",
        ".gdpr",
        ".privacy-notice",
        ".cookie-banner",
        # Hidden
        ".hidden",
        ".hide",
        "[style*='display:none']",
        "[style*='visibility:hidden']",
        # Decorative SVGs
        "svg",
        "svg path",
        "svg g",
    ]

    # Tags we consider positive content containers
    POSITIVE_TAGS: Set[str] = {
        "article",
        "main",
        "section",
        "div",
        "p",
        "span",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "li",
        "table",
        "tr",
        "td",
        "th",
    }

    # Tags treated as hard noise no matter where they appear
    NEGATIVE_TAGS: Set[str] = {
        "script",
        "style",
        "meta",
        "link",
        "noscript",
        "iframe",
        "embed",
        "object",
        "svg",
    }

    def deep_clean_response(self, response: Response) -> Response:
        """
        Execute a full DOM-cleaning pipeline on a Scrapy response.

        - Drop obvious noise containers.
        - Remove inline JS handlers.
        - Keep body structure intact for CSS/XPath. [file:138]
        """
        try:
            # Remove noisy elements
            for selector in self.NOISE_SELECTORS:
                for element in response.css(selector):
                    self._safe_remove_element(element)

            # Strip inline JS handlers
            self._remove_inline_handlers(response)
            return response
        except Exception as exc:
            logger.warning("Content cleaning failed", extra={"error": str(exc)})
            return response

    def _safe_remove_element(self, element) -> None:
        """
        Safely remove a DOM element without breaking traversal. [file:138]
        """
        try:
            root = element.root
            parent = root.getparent() if root is not None else None
            if parent is not None:
                parent.remove(root)
        except Exception:
            # Best-effort; never raise inside cleaning
            pass

    def _remove_inline_handlers(self, response: Response) -> None:
        """
        Remove inline JavaScript event handlers like onclick, onload, etc. [file:138]
        """
        attributes = ["onclick", "onload", "onerror", "onmouseover"]
        try:
            xpath_expr = "//*[" + " or ".join(f"@{a}" for a in attributes) + "]"
            for node in response.xpath(xpath_expr):
                if node.root is not None:
                    for attr in attributes:
                        node.root.attrib.pop(attr, None)
        except Exception:
            # Never break the spider because of HTML quirks
            pass

    # ----------------------------------------------------------------------
    # TEXT FILTERING HELPERS
    # ----------------------------------------------------------------------

    def is_noise_content(self, text: str) -> bool:
        """
        Determine whether a text fragment represents noise.

        Filters out CSS/JS blobs, file paths, JSON chunks, extremely
        non-alphanumeric mixes, etc. [file:138]
        """
        if not text or len(text.strip()) < 5:
            return True

        noise_patterns = [
            # CSS declarations
            r"{[^}]+:[^}]+}",
            # JS functions
            r"function\s+\w+\s*\(",
            r"var\s+\w+\s*=",
            r"let\s+\w+\s*=",
            r"const\s+\w+\s*=",
            # File paths / URLs
            r"\w+/\w+\.\w+",
            r"https?://\S+",
            # JSON-like blobs
            r"\{.*?:.*?\}",
        ]

        for pattern in noise_patterns:
            if re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
                return True

        # Heuristic: if < 50% alnum, treat as noise
        alnum_ratio = sum(c.isalnum() for c in text) / max(len(text), 1)
        if alnum_ratio < 0.5:
            return True

        return False

    def extract_clean_text(self, selector, min_length: int = 15) -> List[str]:
        """
        Extract meaningful text nodes from a selector.

        - Strips whitespace.
        - Filters out obviously noisy fragments.
        - Keeps a simple list of text blocks. [file:138]
        """
        results: List[str] = []
        for raw_text in selector.css("::text").getall():
            text = raw_text.strip()
            if len(text) >= min_length and not self.is_noise_content(text):
                results.append(text)
        return results


# ============================================================================
# LEVEL 1 DOCUMENT INTELLIGENCE
# ============================================================================


@dataclass
class Level1DocumentMetadata:
    """
    Production-grade container for Level 1 document intelligence.

    This is the single structured output that upper levels consume. [file:138]
    """

    url: str
    domain: str
    path: str
    sourcetype: str  # e.g. corporatesite, news, pressrelease, investorrelations
    language: str  # ISO code, e.g. "en"
    title: Optional[str]
    publishdates: List[str]
    detectedtickers: List[str]  # reserved for future ticker detection

    strategicpositioning: Dict[str, Any]
    newsevents: Dict[str, Any]
    productsinnovation: Dict[str, Any]
    investorrelations: Dict[str, Any]
    stakeholdercontent: Dict[str, Any]

    contentcoveragescore: float  # 0–1, how much meaningful text we see
    sourceauthorityscore: float  # 0–1, heuristic authority of domain
    overallconfidence: float     # composite Level 1 confidence

    # Lightweight raw text snapshot for downstream models
    textsample: str = field(default="")


class Level1ExtractionMixin(ContentCleaningMixin):
    """
    Level 1 Intelligence – basic, high-confidence document understanding.

    Responsibilities:
    - Clean & normalize HTML content.
    - Extract core structural signals: title, dates, source type.
    - Build structured, investor-grade metadata consumed by Levels 2–5. [file:138]
    """

    # Simple URL/DOM-based source-type hints
    SOURCETYPEHINTS: Dict[str, List[str]] = {
        "news": ["newsroom", "news", "/media/"],
        "pressrelease": ["press-release", "press-releases", "/press/"],
        "investorrelations": ["investor", "investors", "/ir/", "investor-relations"],
        "pipeline": ["/pipeline", "/pipeline/"],
        "products": ["/products", "/portfolio", "our-medicines"],
        "about": ["/about", "company", "who-we-are"],
    }

    def classify_sourcetype(self, url: str, response: Response) -> str:
        """
        Heuristic classification of source type from URL + DOM structure. [file:138]
        """
        url_l = url.lower()

        for label, hints in self.SOURCETYPEHINTS.items():
            if any(h in url_l for h in hints):
                return label

        # DOM hints as fallback
        if response.css(".investor, .investors, #investor"):
            return "investorrelations"
        if response.css(".news, #news, .newsroom"):
            return "news"
        if response.css(".press, #press, .press-release"):
            return "pressrelease"

        return "corporatesite"

    def estimate_source_authority(self, domain: str) -> float:
        """
        Very simple authority heuristic:

        - ~1.0: top-tier regulators, exchanges.
        - 0.8–0.9: corporate or .gov/.edu.
        - ~0.5: generic media / unknown. [file:138]
        """
        d = domain.lower()
        high_trust_fragments = [
            "fda.gov",
            "ema.europa.eu",
            "who.int",
            "sec.gov",
            "nasdaq.com",
            "nyse.com",
        ]
        gov_edu_tlds = [".gov", ".edu", ".gov.in", ".gov.uk"]
        corp_like_tlds = [".com", ".biz", ".pharma"]

        if any(f in d for f in high_trust_fragments):
            return 0.98
        if any(d.endswith(t) for t in gov_edu_tlds):
            return 0.90
        if any(d.endswith(t) for t in corp_like_tlds):
            return 0.80

        return 0.50

    def estimate_content_coverage(self, response: Response) -> float:
        """
        Estimate how much substantive content is present.

        Uses word count after noise filtering. [file:138]
        """
        texts = self.extract_clean_text(response, min_length=20)
        total_words = sum(len(t.split()) for t in texts)
        if total_words < 50:
            return 0.10
        if total_words >= 1500:
            return 1.00
        return round(min(1.0, max(0.1, total_words / 1500.0)), 3)

    def extract_document_language(self, response: Response) -> str:
        """
        Best-effort language detection from HTML attributes.

        Real language detection can be added later. [file:138]
        """
        lang = response.css("html::attr(lang)").get()
        if lang:
            return lang.split("-")[0].lower()
        return "en"

    def compute_level1_overall_confidence(
        self,
        coverage: float,
        source_authority: float,
        subcomponent_confidences: Dict[str, float],
    ) -> float:
        """
        Robust composite confidence for Level 1.

        subcomponent_confidences keys:
        - "positioning", "news", "products", "investor", "stakeholders". [file:138]
        """
        if not subcomponent_confidences:
            sub_mean = 0.0
        else:
            sub_mean = sum(subcomponent_confidences.values()) / len(subcomponent_confidences)

        factors = {
            "pattern_match": sub_mean,
            "context_relevance": coverage,
            "source_authority": source_authority,
            "evidence_strength": min(1.0, coverage * 1.2),
            "cross_validation": 0.0,  # can be updated when cross-linking later
        }
        return calculate_confidence_score(factors)

    # ----------------------------------------------------------------------
    # Subcomponent extractors
    # ----------------------------------------------------------------------

    def extract_strategic_positioning(self, response: Response) -> Dict[str, Any]:
        """
        Extract strategic positioning and brand messaging. [file:138]
        """
        positioning: Dict[str, Any] = {
            "taglines": [],
            "missionstatements": [],
            "valuepropositions": [],
            "brandthemes": [],
        }

        try:
            # Meta descriptions
            og_desc = response.css('meta[property="og:description"]::attr(content)').get()
            meta_desc = response.css('meta[name="description"]::attr(content)').get()
            if og_desc and len(og_desc) > 30:
                positioning["missionstatements"].append(og_desc.strip())
            if meta_desc and len(meta_desc) > 30 and meta_desc != og_desc:
                positioning["valuepropositions"].append(meta_desc.strip())

            # Hero headlines
            hero_selectors = [
                ".hero h1::text",
                ".banner h1::text",
                ".jumbotron h1::text",
                ".hero .title::text",
                ".banner .title::text",
            ]
            seen_taglines: Set[str] = set()
            for selector in hero_selectors:
                taglines = response.css(selector).getall()
                for tagline in taglines:
                    cleaned = tagline.strip()
                    if cleaned and len(cleaned) > 10 and cleaned not in seen_taglines:
                        positioning["taglines"].append(cleaned)
                        seen_taglines.add(cleaned)

            # Brand themes from prominent text
            prominent_text = " ".join(
                response.css("h1::text, h2::text, .hero::text, .banner::text").getall()
            ).lower()
            for keyword in CIKnowledgeBase.STRATEGICKEYWORDS.keys():
                if keyword in prominent_text:
                    positioning["brandthemes"].append(keyword)
        except Exception as e:
            logger.error("Error extracting strategic positioning", extra={"error": str(e)})

        return positioning

    def extract_news_events_advanced(self, response: Response) -> Dict[str, Any]:
        """
        Extract high-signal news headlines and event dates. [file:138]
        """
        news: Dict[str, Any] = {
            "recentheadlines": [],
            "classifiedevents": [],
            "eventdates": [],
        }
        try:
            headline_selectors = [
                ".news h2::text",
                ".press-release h2::text",
                ".newsroom h2::text",
                "article h2::text",
                ".blog h2::text",
                ".news .title::text",
                ".press .title::text",
                "h2.headline::text",
                "h2.title::text",
            ]
            seen_headlines: Set[str] = set()
            for selector in headline_selectors:
                headlines = response.css(selector).getall()
                for headline in headlines:
                    cleaned = headline.strip()
                    if (
                        cleaned
                        and 20 <= len(cleaned) <= 200
                        and not self.is_noise_content(cleaned)
                        and cleaned not in seen_headlines
                    ):
                        news["recentheadlines"].append(cleaned)
                        seen_headlines.add(cleaned)

            news["eventdates"] = extract_dates_from_text(" ".join(news["recentheadlines"]))
        except Exception as e:
            logger.error("Error extracting news events", extra={"error": str(e)})

        return news

    def extract_products_innovation(self, response: Response) -> Dict[str, Any]:
        """
        Extract product portfolio mentions, innovation themes, and TA mentions. [file:138]
        """
        products: Dict[str, Any] = {
            "productportfolio": [],
            "innovationthemes": [],
            "therapeuticareamentions": {},
        }
        try:
            product_selectors = [
                ".product h3::text",
                ".products h3::text",
                ".product .name::text",
                ".portfolio h3::text",
                ".pipeline h3::text",
                ".pipeline .name::text",
            ]
            for selector in product_selectors:
                product_names = response.css(selector).getall()
                for name in product_names:
                    cleaned = name.strip()
                    if cleaned and 3 <= len(cleaned) <= 100:
                        products["productportfolio"].append(cleaned)

            all_text = " ".join(response.css("body ::text").getall()).lower()

            # TA mentions
            for ta_name, ta_data in CIKnowledgeBase.THERAPEUTIC_AREAS.items():
                mentions = all_text.count(ta_name)
                for alias in ta_data.get("aliases", []):
                    mentions += all_text.count(alias.lower())
                if mentions > 0:
                    products["therapeuticareamentions"][ta_name] = {
                        "mentions": mentions,
                        "competitiveintensity": ta_data.get("competitive_intensity"),
                        "growthrate": ta_data.get("growth_rate"),
                    }

            # Innovation themes via strategic keywords
            for keyword in CIKnowledgeBase.STRATEGICKEYWORDS.keys():
                if keyword in all_text:
                    products["innovationthemes"].append(keyword)
        except Exception as e:
            logger.error("Error extracting products", extra={"error": str(e)})

        return products

    def extract_investor_relations(self, response: Response) -> Dict[str, Any]:
        """
        Extract investor-relations focused content. [file:138]
        """
        investor: Dict[str, Any] = {
            "financialhighlights": [],
            "financialthemes": [],
            "earningsmentions": [],
        }
        try:
            financial_selectors = [
                ".investor h3::text",
                ".financial h3::text",
                ".investor .highlight::text",
                ".financial .highlight::text",
                ".earnings h3::text",
                ".earnings .title::text",
            ]
            for selector in financial_selectors:
                highlights = response.css(selector).getall()
                for highlight in highlights:
                    cleaned = highlight.strip()
                    if cleaned and len(cleaned) >= 10:
                        investor["financialhighlights"].append(cleaned)

            all_text = " ".join(response.css("body ::text").getall()).lower()

            # Financial keyword themes
            for keyword, metadata in CIKnowledgeBase.FINANCIALKEYWORDS.items():
                if keyword in all_text:
                    count = all_text.count(keyword)
                    investor["financialthemes"].append(
                        {
                            "keyword": keyword,
                            "frequency": count,
                            "type": metadata.get("type"),
                            "signal": metadata.get("signal"),
                            "weight": metadata.get("weight"),
                        }
                    )

            # Earnings patterns
            earnings_patterns = [
                r"Q[1-4]\s+earnings",
                r"earnings\s+call",
                r"quarterly\s+results?",
                r"annual\s+results?",
            ]
            for pattern in earnings_patterns:
                matches = re.findall(pattern, all_text, re.IGNORECASE)
                investor["earningsmentions"].extend(matches)
        except Exception as e:
            logger.error("Error extracting investor relations", extra={"error": str(e)})

        return investor

    def extract_stakeholder_content_advanced(self, response: Response) -> Dict[str, Any]:
        """
        Extract stakeholder-targeted content and compute presence weights. [file:138]
        """
        stakeholders: Dict[str, Any] = {
            "patientresources": [],
            "healthcareprovidercontent": [],
            "weightedpresence": {},
        }
        try:
            # Patient content
            patient_selectors = [
                ".patients h3::text",
                ".patient h3::text",
                "#patient h3::text",
            ]
            for selector in patient_selectors:
                resources = response.css(selector).getall()
                stakeholders["patientresources"].extend(r.strip() for r in resources if r.strip())

            # HCP content
            hcp_selectors = [
                ".hcp h3::text",
                ".physician h3::text",
                ".healthcare-provider h3::text",
            ]
            for selector in hcp_selectors:
                hcps = response.css(selector).getall()
                stakeholders["healthcareprovidercontent"].extend(r.strip() for r in hcps if r.strip())

            stakeholders["weightedpresence"] = self.calculate_weighted_stakeholder_presence(response)
        except Exception as e:
            logger.error("Error extracting stakeholder content", extra={"error": str(e)})

        return stakeholders

    def calculate_weighted_stakeholder_presence(self, response: Response) -> Dict[str, float]:
        """
        Compute normalized presence of content aimed at various stakeholders. [file:138]
        """
        all_text = " ".join(response.css("body ::text").getall()).lower()
        total_words = len(all_text.split())
        if total_words == 0:
            return {}

        stakeholder_keywords: Dict[str, List[str]] = {
            "patients": ["patient", "patients", "healthcare consumer"],
            "investors": ["investor", "shareholder", "analyst", "earnings"],
            "healthcareproviders": [
                "physician",
                "doctor",
                "hcp",
                "healthcare professional",
            ],
            "payers": ["payer", "insurance", "reimbursement"],
            "regulators": ["fda", "ema", "regulatory", "compliance"],
            "employees": ["career", "jobs", "employee", "team member"],
        }

        scores: Dict[str, float] = {}
        for stakeholder, keywords in stakeholder_keywords.items():
            content_count = sum(all_text.count(kw) for kw in keywords)
            if content_count > 0:
                normalized = min(1.0, max(0.01, (content_count / total_words) * 0.01))
            else:
                normalized = 0.0
            scores[stakeholder] = round(normalized, 3)

        return scores

    # ----------------------------------------------------------------------
    # MAIN LEVEL 1 ENTRYPOINT
    # ----------------------------------------------------------------------

    def extract_level1_intelligence(self, response: Response) -> Level1DocumentMetadata:
        """
        Single entry-point for Level 1 extraction.

        Returns a structured Level1DocumentMetadata object that upper levels
        can rely on without re-parsing the page. [file:138]
        """
        # 1) Clean response
        cleaned_response = self.deep_clean_response(response)

        # 2) URL / domain parsing
        url = cleaned_response.url
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        path = parsed.path or "/"

        # 3) Title / language
        title = cleaned_response.css("title::text").get()
        language = self.extract_document_language(cleaned_response)

        # 4) Source type / authority
        sourcetype = self.classify_sourcetype(url, cleaned_response)
        source_authority_score = self.estimate_source_authority(domain)

        # 5) Subcomponents
        strategic_positioning = self.extract_strategic_positioning(cleaned_response)
        news_events = self.extract_news_events_advanced(cleaned_response)
        products_innovation = self.extract_products_innovation(cleaned_response)
        investor_relations = self.extract_investor_relations(cleaned_response)
        stakeholder_content = self.extract_stakeholder_content_advanced(cleaned_response)

        # 6) Dates and coverage
        all_text = " ".join(cleaned_response.css("body ::text").getall())
        publish_dates = extract_dates_from_text(all_text)
        content_coverage_score = self.estimate_content_coverage(cleaned_response)

        # 7) Subcomponent confidences
        sub_conf = {
            "positioning": 1.0
            if strategic_positioning.get("taglines") or strategic_positioning.get("missionstatements")
            else 0.5,
            "news": 1.0 if news_events.get("recentheadlines") else 0.3,
            "products": 1.0 if products_innovation.get("productportfolio") else 0.4,
            "investor": 1.0
            if investor_relations.get("financialhighlights") or investor_relations.get("financialthemes")
            else 0.3,
            "stakeholders": 1.0 if stakeholder_content.get("weightedpresence") else 0.4,
        }
        overall_confidence = self.compute_level1_overall_confidence(
            coverage=content_coverage_score,
            source_authority=source_authority_score,
            subcomponent_confidences=sub_conf,
        )

        # 8) Minimal text sample for Level 3/LLMs
        sample_texts = self.extract_clean_text(cleaned_response, min_length=40)
        text_sample = " ".join(sample_texts[:10])[:2000]

        level1 = Level1DocumentMetadata(
            url=url,
            domain=domain,
            path=path,
            sourcetype=sourcetype,
            language=language,
            title=title.strip() if title else None,
            publishdates=publish_dates,
            detectedtickers=[],  # placeholder for future ticker extraction
            strategicpositioning=strategic_positioning,
            newsevents=news_events,
            productsinnovation=products_innovation,
            investorrelations=investor_relations,
            stakeholdercontent=stakeholder_content,
            contentcoveragescore=content_coverage_score,
            sourceauthorityscore=source_authority_score,
            overallconfidence=overall_confidence,
            textsample=text_sample,
        )
        return level1

@dataclass
class Level2Signal:
    """
    Structured representation of a Level 2 strategic signal.

    Canonical unit of intelligence that feeds Levels 3–5.
    """

    signalid: str
    kbkey: str                  # e.g. "fdaapproval", "phase3positive"
    signaltype: str             # logical signal type (e.g., "DRUGAPPROVAL")
    dimension: str              # "regulatory", "clinical", "corporate", "financial", "esg", etc.
    competitiveimpact: str      # CRITICAL | HIGH | MEDIUM | LOW
    strategicposture: Optional[str]   # OFFENSIVE | DEFENSIVE | SUSTAINING | TRANSFORMATIVE
    investorlens: Optional[str]       # OPPORTUNITY | RISK | NEUTRAL, etc.
    catalysttype: Optional[str]       # "regulatorymilestone", "clinicalreadout", ...
    detectedat: str                   # ISO UTC timestamp
    sourceurl: str
    extractionmethod: str             # "regex_pattern", "keyword_frequency", "heuristic"
    confidence: float                 # 0–1
    confidencefactors: Dict[str, float]
    evidencesnippets: List[str]
    rawmatches: List[str]
    impactscore: float
    metadata: Dict[str, Any] = field(default_factory=dict)


logger = logging.getLogger(__name__)


class Level2PatternRecognitionMixin(Level1ExtractionMixin):
    """
    Level 2 Intelligence – Pattern Recognition & Strategic Signal Detection.

    Responsibilities:
    - Apply CIKnowledgeBase patterns to cleaned content.
    - Emit structured Level2Signal objects with robust confidence scoring.
    - Provide hooks for Level 3+ to aggregate, contextualize, and score alpha.
    """

    MAX_SNIPPET_CHARS: int = 260

    # ----------------------------------------------------------------------
    # PUBLIC ENTRYPOINT
    # ----------------------------------------------------------------------

    def extract_level2_signals(self, response: Response) -> List[Level2Signal]:
        """
        Main Level 2 entrypoint.

        Uses full page text to detect:
        - Regulatory signals
        - Clinical signals
        - Corporate + financial signals
        - ESG & digital signals
        - Competitive signals
        """
        signals: List[Level2Signal] = []

        try:
            body_nodes = response.css("body ::text").getall()
            if not body_nodes:
                logger.warning(
                    "level2_no_body_text",
                    extra={"url": response.url},
                )
                return []

            all_text = " ".join(body_nodes)
            norm_text = normalize_text(all_text)

            # Regulatory
            signals.extend(
                self._safe_detect_group(
                    norm_text,
                    response.url,
                    "regulatory",
                    CIKnowledgeBase.REGULATORYPATTERNS,
                )
            )

            # Clinical
            signals.extend(
                self._safe_detect_group(
                    norm_text,
                    response.url,
                    "clinical",
                    CIKnowledgeBase.CLINICALPATTERNS,
                )
            )

            # Corporate
            signals.extend(
                self._safe_detect_group(
                    norm_text,
                    response.url,
                    "corporate",
                    CIKnowledgeBase.CORPORATEPATTERNS,
                )
            )

            # Financial: patterns + keyword frequencies
            signals.extend(
                self._safe_detect_group(
                    norm_text,
                    response.url,
                    "financial",
                    CIKnowledgeBase.FINANCIALPATTERNS,
                )
            )
            try:
                signals.extend(self._detect_financial_keywords(norm_text, response.url))
            except Exception as e:
                logger.error(
                    "level2_financial_keywords_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )

            # ESG topics + patterns
            try:
                signals.extend(self._detect_esg_topic_signals(norm_text, response.url))
            except Exception as e:
                logger.error(
                    "level2_esg_topic_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )

            signals.extend(
                self._safe_detect_group(
                    norm_text,
                    response.url,
                    "esg",
                    CIKnowledgeBase.ESGPATTERNS,
                )
            )

            # Digital
            signals.extend(
                self._safe_detect_group(
                    norm_text,
                    response.url,
                    "digital",
                    CIKnowledgeBase.DIGITALPATTERNS,
                )
            )

            # Competitive
            signals.extend(
                self._safe_detect_group(
                    norm_text,
                    response.url,
                    "competitive",
                    CIKnowledgeBase.COMPETITIVEPATTERNS,
                )
            )

        except Exception as e:
            logger.error(
                "level2_extraction_error_root",
                extra={
                    "url": response.url,
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                },
            )

        return signals

    # ----------------------------------------------------------------------
    # INTERNAL HELPERS
    # ----------------------------------------------------------------------

    def _safe_detect_group(
        self,
        norm_text: str,
        source_url: str,
        dimension: str,
        kb_dict: Dict[str, Dict[str, Any]],
    ) -> List[Level2Signal]:
        """
        Wrapper around _detect_kb_group_signals that never raises and logs context.
        """
        try:
            return self._detect_kb_group_signals(
                norm_text=norm_text,
                source_url=source_url,
                dimension=dimension,
                kb_dict=kb_dict,
            )
        except Exception as e:
            logger.error(
                "level2_group_detection_error",
                extra={
                    "url": source_url,
                    "dimension": dimension,
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
            return []

    def _make_snippet(self, text: str, start: int, end: int) -> str:
        """
        Generate a bounded evidence snippet around a match.
        """
        pad = 120
        s = max(0, start - pad)
        e = min(len(text), end + pad)
        snippet = text[s:e].strip()
        if len(snippet) > self.MAX_SNIPPET_CHARS:
            snippet = snippet[: self.MAX_SNIPPET_CHARS].rstrip()
        return snippet

    def _compute_signal_confidence(
        self,
        kb_entry: Dict[str, Any],
        match_strength: float,
        source_authority: float,
        context_relevance: float,
    ) -> Dict[str, Any]:
        """
        Compute a robust confidence score for a signal.

        Returns:
        - "confidence": float
        - "factors": Dict[str, float]
        """
        baseline_conf = float(
            kb_entry.get("confidencebaseline")
            or kb_entry.get("confidence_baseline")
            or 0.7
        )
        factors = {
            "pattern_match": match_strength,
            "context_relevance": context_relevance,
            "source_authority": source_authority,
            "evidence_strength": baseline_conf,
            "cross_validation": 0.0,
        }
        confidence = calculate_confidence_score(factors)
        return {"confidence": confidence, "factors": factors}

    def _estimate_impact_score(self, cfg: Dict[str, Any]) -> float:
        """
        Map qualitative impact (CRITICAL/HIGH/...) and posture to numeric 0–1.
        """
        impact = (cfg.get("impact") or cfg.get("competitiveimpact") or "MEDIUM").upper()
        posture = (cfg.get("posture") or cfg.get("strategicposture") or "").upper()
        base_map = {"CRITICAL": 1.0, "HIGH": 0.8, "MEDIUM": 0.5, "LOW": 0.3}
        base = base_map.get(impact, 0.5)
        if posture == "TRANSFORMATIVE":
            base = min(1.0, base + 0.1)
        return base

    def _estimate_source_authority(self, domain: str) -> float:
        """
        Wrapper around Level 1 authority, with safe default.
        """
        try:
            return self.estimate_source_authority(domain)
        except Exception:
            return 0.5

    # ----------------------------------------------------------------------
    # ESG MATERIALITY
    # ----------------------------------------------------------------------

    def score_esg_materiality(self, response: Response) -> Dict[str, Any]:
        """
        Investor-grade ESG materiality score.
        """
        try:
            url = response.url
            body_nodes = response.css("body ::text").getall()
            if not body_nodes:
                logger.warning(
                    "esg_materiality_no_body_text",
                    extra={"url": url},
                )
                return {
                    "overall_materiality_score": 0.0,
                    "tier1_critical_topics": [],
                    "tier2_important_topics": [],
                    "tier3_emerging_topics": [],
                    "signal_count": 0,
                }

            raw_text = " ".join(body_nodes)
            norm_text = normalize_text(raw_text)

            esg_signals: List[Level2Signal] = self.detect_esg_signals(norm_text, url)
            if not esg_signals:
                return {
                    "overall_materiality_score": 0.0,
                    "tier1_critical_topics": [],
                    "tier2_important_topics": [],
                    "tier3_emerging_topics": [],
                    "signal_count": 0,
                }

            tier1_topics: List[str] = []
            tier2_topics: List[str] = []
            tier3_topics: List[str] = []
            scores: List[float] = []

            for sig in esg_signals:
                try:
                    meta = getattr(sig, "metadata", {}) or {}
                    topic = getattr(sig, "kbkey", None) or meta.get("esg_topic") or "unknown"
                    mat = meta.get("materiality")
                    impact_score = float(getattr(sig, "impactscore", 0.0) or 0.0)
                    scores.append(impact_score)

                    try:
                        mat_val = getattr(mat, "name", None) or str(mat)
                    except Exception:
                        mat_val = str(mat)

                    mat_val = (mat_val or "").upper()
                    if "TIER1" in mat_val or "CRITICAL" in mat_val:
                        tier1_topics.append(topic)
                    elif "TIER2" in mat_val or "IMPORTANT" in mat_val:
                        tier2_topics.append(topic)
                    else:
                        tier3_topics.append(topic)
                except Exception:
                    continue

            overall_score = round(sum(scores) / max(1, len(scores)), 3)

            return {
                "overall_materiality_score": overall_score,
                "tier1_critical_topics": sorted(set(tier1_topics)),
                "tier2_important_topics": sorted(set(tier2_topics)),
                "tier3_emerging_topics": sorted(set(tier3_topics)),
                "signal_count": len(esg_signals),
            }

        except Exception as e:
            logger.error(
                "esg_materiality_scoring_failed",
                extra={
                    "url": response.url,
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
            return {
                "overall_materiality_score": 0.0,
                "tier1_critical_topics": [],
                "tier2_important_topics": [],
                "tier3_emerging_topics": [],
                "signal_count": 0,
            }

    # ----------------------------------------------------------------------
    # GENERIC KB GROUP DETECTOR
    # ----------------------------------------------------------------------

    def _detect_kb_group_signals(
        self,
        norm_text: str,
        source_url: str,
        dimension: str,
        kb_dict: Dict[str, Dict[str, Any]],
    ) -> List[Level2Signal]:
        """
        Generic KB pattern detector for regulatory/clinical/corporate/financial/ESG/digital/competitive. [file:138]
        """
        signals: List[Level2Signal] = []
        total_words = len(norm_text.split())
        context_relevance = min(1.0, max(0.1, total_words / 1500.0))

        domain = urlparse(source_url).netloc
        source_authority = self._estimate_source_authority(domain)

        for kb_key, cfg in kb_dict.items():
            patterns = cfg.get("patterns", []) or []
            raw_matches: List[str] = []
            snippets: List[str] = []

            for pattern in patterns:
                try:
                    for m in re.finditer(pattern, norm_text, re.IGNORECASE):
                        raw_matches.append(norm_text[m.start() : m.end()])
                        snippets.append(self._make_snippet(norm_text, m.start(), m.end()))
                except re.error as e:
                    logger.warning(
                        f"{dimension}_pattern_regex_error",
                        extra={"kb_key": kb_key, "error": str(e)},
                    )

            if not raw_matches:
                continue

            # Robust field access from KB (support legacy / new names)
            signal_type = (
                cfg.get("signaltype")
                or cfg.get("signal_type")
                or cfg.get("signalType")
            )
            if not signal_type:
                logger.warning(
                    "level2_missing_signal_type",
                    extra={"dimension": dimension, "kb_key": kb_key, "cfg": cfg},
                )
                continue

            impact = cfg.get("impact", "MEDIUM")

            # Match strength bounded function of number of matches
            match_strength = min(1.0, 0.4 + 0.1 * len(raw_matches))

            conf = self._compute_signal_confidence(
                kb_entry=cfg,
                match_strength=match_strength,
                source_authority=source_authority,
                context_relevance=context_relevance,
            )

            now_iso = datetime.now(timezone.utc).isoformat()
            signal = Level2Signal(
                signalid=generate_signal_id(),
                kbkey=kb_key,
                signaltype=signal_type,
                dimension=dimension,
                competitiveimpact=impact,
                strategicposture=cfg.get("posture") or cfg.get("strategic_posture"),
                investorlens=cfg.get("investorlens") or cfg.get("investor_lens"),
                catalysttype=cfg.get("catalysttype") or cfg.get("catalyst_type"),
                detectedat=now_iso,
                sourceurl=source_url,
                extractionmethod="regex_pattern",
                confidence=conf["confidence"],
                confidencefactors=conf["factors"],
                evidencesnippets=snippets[:3],
                rawmatches=raw_matches[:5],
                impactscore=self._estimate_impact_score(cfg),
                metadata={
                    "typical_timeframe": cfg.get("typicaltimeframe") or cfg.get("typical_timeframe"),
                    "revenue_impact": cfg.get("revenueimpact") or cfg.get("revenue_impact"),
                    "phase": cfg.get("phase"),
                },
            )
            signals.append(signal)

        return signals

    # ----------------------------------------------------------------------
    # FINANCIAL KEYWORD FREQUENCY SIGNALS
    # ----------------------------------------------------------------------

    def _detect_financial_keywords(self, norm_text: str, source_url: str) -> List[Level2Signal]:
        """
        Financial keyword frequency-based signals from FINANCIALKEYWORDS. [file:138]
        """
        signals: List[Level2Signal] = []
        total_words = len(norm_text.split())
        context_relevance = min(1.0, max(0.1, total_words / 1500.0))
        domain = urlparse(source_url).netloc
        source_authority = self._estimate_source_authority(domain)

        fin_dict = getattr(CIKnowledgeBase, "FINANCIALKEYWORDS", {})

        for keyword, meta in fin_dict.items():
            count = norm_text.count(keyword)
            if count == 0:
                continue

            first_idx = norm_text.find(keyword)
            snippet = self._make_snippet(norm_text, first_idx, first_idx + len(keyword))

            # Match strength based on frequency
            match_strength = min(1.0, 0.3 + 0.05 * count)

            cfg = {
                "impact": "MEDIUM",
                "confidencebaseline": 0.75,
            }

            conf = self._compute_signal_confidence(
                kb_entry=cfg,
                match_strength=match_strength,
                source_authority=source_authority,
                context_relevance=context_relevance,
            )

            now_iso = datetime.now(timezone.utc).isoformat()
            signal = Level2Signal(
                signalid=generate_signal_id(),
                kbkey=f"financial_keyword::{keyword}",
                signaltype="FINANCIALKEYWORD",
                dimension="financial",
                competitiveimpact="MEDIUM",
                strategicposture=None,
                investorlens=meta.get("signal", "NEUTRAL"),
                catalysttype="financialtheme",
                detectedat=now_iso,
                sourceurl=source_url,
                extractionmethod="keyword_frequency",
                confidence=conf["confidence"],
                confidencefactors=conf["factors"],
                evidencesnippets=[snippet],
                rawmatches=[keyword],
                impactscore=meta.get("weight", 1.0),
                metadata={"keyword_type": meta.get("type")},
            )
            signals.append(signal)

        return signals

    # ----------------------------------------------------------------------
    # ESG TOPIC (MATERIALITY) SIGNALS
    # ----------------------------------------------------------------------

    def _detect_esg_topic_signals(self, norm_text: str, source_url: str) -> List[Level2Signal]:
        """
        ESG materiality topic signals from ESGTOPICS (simple substring counts). [file:138]
        """
        signals: List[Level2Signal] = []
        total_words = len(norm_text.split())
        context_relevance = min(1.0, max(0.1, total_words / 1500.0))
        domain = urlparse(source_url).netloc
        source_authority = self._estimate_source_authority(domain)

        for topic, meta in CIKnowledgeBase.ESGTOPICS.items():
            topic_key = topic.replace("_", " ")
            count = norm_text.count(topic_key)
            if count == 0:
                continue

            first_idx = norm_text.find(topic_key)
            if first_idx == -1:
                continue

            snippet = self._make_snippet(norm_text, first_idx, first_idx + len(topic_key))
            match_strength = min(1.0, 0.3 + 0.05 * count)

            mat = meta.get("materiality")
            # Map materiality enum/string to impact
            if mat == ESGMaterialityEnum.TIER1_CRITICAL:
                impact = "CRITICAL"
            elif mat == ESGMaterialityEnum.TIER2_IMPORTANT:
                impact = "HIGH"
            else:
                impact = "MEDIUM"

            cfg = {
                "impact": impact,
                "confidencebaseline": 0.70,
            }

            conf = self._compute_signal_confidence(
                kb_entry=cfg,
                match_strength=match_strength,
                source_authority=source_authority,
                context_relevance=context_relevance,
            )

            now_iso = datetime.now(timezone.utc).isoformat()
            signal = Level2Signal(
                signalid=generate_signal_id(),
                kbkey=f"esg_topic::{topic}",
                signaltype="ESGTOPIC",
                dimension="esg",
                competitiveimpact=impact,
                strategicposture="SUSTAINING",
                investorlens=meta.get("investorrelevance", "medium"),
                catalysttype="esgmateriality",
                detectedat=now_iso,
                sourceurl=source_url,
                extractionmethod="keyword_frequency",
                confidence=conf["confidence"],
                confidencefactors=conf["factors"],
                evidencesnippets=[snippet],
                rawmatches=[topic_key],
                impactscore=self._estimate_esg_impact_score(mat),
                metadata={
                    "linkage": meta.get("linkage"),
                    "stakeholders": meta.get("stakeholders"),
                },
            )
            signals.append(signal)

        return signals

    def _estimate_esg_impact_score(self, materiality: ESGMaterialityEnum) -> float:
        """
        Map ESG materiality to numeric impact score. [file:138]
        """
        if materiality == ESGMaterialityEnum.TIER1_CRITICAL:
            return 0.9
        if materiality == ESGMaterialityEnum.TIER2_IMPORTANT:
            return 0.6
        return 0.4


# ============================================================================
# LEVEL 3 CONTEXTUAL INTELLIGENCE
# ============================================================================


@dataclass
class Level3SentimentSummary:
    overallsentiment: float                      # mean sentence score
    sentimentdistribution: Dict[str, int]        # counts: positive/neutral/negative
    toneclassification: str                      # verypositive/positive/neutral/negative/verynegative
    confidencelevel: float                       # 0–1, based on consistency
    keysentimentdrivers: List[Dict[str, Any]]    # top snippets with strong sentiment


@dataclass
class Level3NarrativeThemes:
    dominantthemes: List[Dict[str, Any]]         # theme -> prominence
    strategicnarrative: str                      # short natural-language summary
    themecoherence: float                        # 0–1, based on dominance of top themes


@dataclass
class Level3Context:
    generatedat: str
    sentiment: Level3SentimentSummary
    narratives: Level3NarrativeThemes
    qualitativerisktilt: Optional[str]          # bullish/bearish/balanced
    qualitativeriskconfidence: float


class Level3ContextualIntelligenceMixin(Level2PatternRecognitionMixin):
    """
    Level 3 Intelligence – contextual sentiment and narrative themes. [file:138]
    """

    POSITIVE_LEXICON: Dict[str, float] = {
        "strong": 0.8,
        "robust": 0.9,
        "positive": 0.7,
        "improved": 0.6,
        "beat": 0.8,
        "outperformed": 0.9,
        "breakthrough": 1.0,
        "best-in-class": 1.0,
        "first-in-class": 1.0,
    }

    NEGATIVE_LEXICON: Dict[str, float] = {
        "weak": -0.8,
        "negative": -0.7,
        "decline": -0.7,
        "missed": -0.8,
        "failed": -1.0,
        "downgrade": -0.8,
        "setback": -0.9,
        "delay": -0.6,
        "risk": -0.5,
    }

    INTENSIFIERS: Dict[str, float] = {
        "very": 1.5,
        "significantly": 1.6,
        "substantially": 1.5,
        "materially": 1.4,
        "extremely": 1.7,
    }

    NEGATIONS: Set[str] = {"not", "no", "never", "without"}

    THEME_PATTERNS: Dict[str, List[str]] = {
        "innovation": ["innovation", "breakthrough", "pipeline", "first-in-class", "best-in-class"],
        "growth": ["growth", "expansion", "double-digit", "ramp-up"],
        "risk": ["risk", "headwind", "challenge", "uncertainty", "volatility"],
        "efficiency": ["margin", "efficiency", "cost", "savings", "productivity"],
        "access": ["access", "affordability", "reimbursement", "coverage"],
        "esg": ["sustainability", "ESG", "net zero", "carbon", "diversity", "inclusion"],
    }

    # ------------------------------------------------------------------
    # PUBLIC ENTRYPOINT
    # ------------------------------------------------------------------

    def extract_level3_context(
        self,
        response: Response,
        level2_signals: Optional[List[Level2Signal]] = None,
    ) -> Level3Context:
        """
        Main Level 3 entrypoint.

        - Runs contextual sentiment.
        - Extracts narrative themes.
        - Optionally tilts qualitative risk based on L2 signals. [file:138]
        """
        all_text = " ".join(response.css("body ::text").getall())
        sentiment_summary = self.analyze_sentiment_contextual(all_text)
        narratives = self.extract_narrative_themes(all_text)
        qualitative_tilt, tilt_conf = self.derive_qualitative_risk_tilt(
            sentiment_summary,
            level2_signals or [],
        )
        return Level3Context(
            generatedat=datetime.now(timezone.utc).isoformat(),
            sentiment=sentiment_summary,
            narratives=narratives,
            qualitativerisktilt=qualitative_tilt,
            qualitativeriskconfidence=tilt_conf,
        )

    # ------------------------------------------------------------------
    # SENTENCE-LEVEL SENTIMENT
    # ------------------------------------------------------------------

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Simple sentence splitter with minimal noise filtering. [file:138]
        """
        if not text:
            return []
        parts = re.split(r"[.!?]", text)
        return [p.strip() for p in parts if len(p.strip()) >= 20]

    def score_sentence_sentiment(self, sentence: str) -> Tuple[float, List[str]]:
        """
        Score individual sentence sentiment.

        Returns (sentiment_score, contributing_words). [file:138]
        """
        words = sentence.lower().split()
        score = 0.0
        drivers: List[str] = []
        negation_active = False
        intensifier = 1.0
        window = 0

        for w in words:
            if w in self.NEGATIONS:
                negation_active = True
                window = 3
                continue
            if w in self.INTENSIFIERS:
                intensifier = self.INTENSIFIERS[w]
                continue

            word_score = 0.0
            if w in self.POSITIVE_LEXICON:
                word_score = self.POSITIVE_LEXICON[w] * intensifier
                if negation_active:
                    word_score = -word_score
                drivers.append(w)
            elif w in self.NEGATIVE_LEXICON:
                word_score = self.NEGATIVE_LEXICON[w] * intensifier
                if negation_active:
                    word_score = -word_score
                drivers.append(w)

            score += word_score

            # Decay negation window, reset intensifier
            if window > 0:
                window -= 1
            if window == 0:
                negation_active = False
                intensifier = 1.0

        return score, drivers

    def calculate_sentiment_confidence(self, scores: List[float]) -> float:
        """
        Confidence based on consistency of sentiment across sentences.

        Uses variance / coefficient of variation when NumPy is available. [file:138]
        """
        if not scores or len(scores) < 2:
            return 0.3  # low confidence with few samples

        if NUMPY_AVAILABLE:
            arr = np.array(scores, dtype=float)
            mean = float(arr.mean())
            std = float(arr.std(ddof=0))
            if abs(mean) < 1e-6:
                # Mean near zero: neutral or mixed, confidence from low std
                cv_proxy = std
            else:
                cv_proxy = abs(std / mean)
            confidence = max(0.0, min(1.0, 1.0 - cv_proxy / 3.0))
        else:
            mean = sum(scores) / len(scores)
            variance = sum((x - mean) ** 2 for x in scores) / len(scores)
            confidence = max(0.0, min(1.0, 1.0 / (1.0 + variance)))

        return round(confidence, 3)

    def analyze_sentiment_contextual(self, text: str) -> Level3SentimentSummary:
        """
        Perform contextual sentiment analysis with pharma-specific lexicons. [file:138]
        """
        sentiment_distribution = {"positive": 0, "neutral": 0, "negative": 0}
        key_drivers: List[Dict[str, Any]] = []

        sentences = self.split_into_sentences(text)
        if not sentences:
            return Level3SentimentSummary(
                overallsentiment=0.0,
                sentimentdistribution=sentiment_distribution,
                toneclassification="neutral",
                confidencelevel=0.0,
                keysentimentdrivers=[],
            )

        sentence_scores: List[float] = []
        for sentence in sentences:
            score, drivers = self.score_sentence_sentiment(sentence)
            sentence_scores.append(score)
            if abs(score) >= 1.5:
                key_drivers.append(
                    {
                        "snippet": sentence.strip()[:120],
                        "score": round(score, 2),
                        "drivers": drivers,
                    }
                )

        overall = sum(sentence_scores) / len(sentence_scores)
        overall = round(overall, 3)

        for s in sentence_scores:
            if s > 0.5:
                sentiment_distribution["positive"] += 1
            elif s < -0.5:
                sentiment_distribution["negative"] += 1
            else:
                sentiment_distribution["neutral"] += 1

        if overall >= 1.0:
            tone = "verypositive"
        elif overall >= 0.3:
            tone = "positive"
        elif overall <= -1.0:
            tone = "verynegative"
        elif overall <= -0.3:
            tone = "negative"
        else:
            tone = "neutral"

        confidence = self.calculate_sentiment_confidence(sentence_scores)
        key_drivers.sort(key=lambda x: abs(x["score"]), reverse=True)
        key_drivers = key_drivers[:5]

        return Level3SentimentSummary(
            overallsentiment=overall,
            sentimentdistribution=sentiment_distribution,
            toneclassification=tone,
            confidencelevel=confidence,
            keysentimentdrivers=key_drivers,
        )

    # ------------------------------------------------------------------
    # NARRATIVE THEMES
    # ------------------------------------------------------------------

    def extract_narrative_themes(self, text: str) -> Level3NarrativeThemes:
        """
        Extract dominant narrative themes from content. [file:138]
        """
        if not text:
            return Level3NarrativeThemes(dominantthemes=[], strategicnarrative="", themecoherence=0.0)

        lower_text = text.lower()
        theme_scores: Dict[str, int] = {}

        for theme, keywords in self.THEME_PATTERNS.items():
            score = 0
            for kw in keywords:
                score += lower_text.count(kw.lower())
            if score > 0:
                theme_scores[theme] = score

        if not theme_scores:
            return Level3NarrativeThemes(dominantthemes=[], strategicnarrative="", themecoherence=0.0)

        sorted_themes = sorted(theme_scores.items(), key=lambda x: x[1], reverse=True)
        dominant = [{"theme": name, "prominence": score} for name, score in sorted_themes[:5]]

        top_theme, top_score = sorted_themes[0]
        total_score = sum(theme_scores.values())
        coherence = min(1.0, max(0.0, (top_score / total_score) if total_score > 0 else 0.0))

        readable_top = top_theme.replace("_", " ").title()
        narrative = f"Content emphasizes {readable_top.replace('Es', 'ES')} themes."

        return Level3NarrativeThemes(
            dominantthemes=dominant,
            strategicnarrative=narrative,
            themecoherence=round(coherence, 3),
        )

    # ------------------------------------------------------------------
    # QUALITATIVE RISK TILT (L3 + L2)
    # ------------------------------------------------------------------

    def derive_qualitative_risk_tilt(
        self,
        sentiment: Level3SentimentSummary,
        signals: List[Level2Signal],
    ) -> Tuple[Optional[str], float]:
        """
        Combine Level 3 sentiment + Level 2 signal mix into a single qualitative tilt.

        Returns (tilt_label, confidence). [file:138]
        """
        if not signals:
            # Use sentiment only
            tone = sentiment.toneclassification
            conf = sentiment.confidencelevel
            if tone.startswith("very") or tone in ("positive", "negative"):
                return ("bullish" if "positive" in tone else "bearish", conf * 0.7)
            return "balanced", conf * 0.5

        # Opportunity vs risk signals
        opp = sum(1 for s in signals if (s.investorlens or "").upper().startswith("OPPORTUNITY"))
        risk = sum(1 for s in signals if (s.investorlens or "").upper().startswith("RISK"))
        total = max(1, opp + risk)
        tilt_raw = (opp - risk) / total  # -1 risk-heavy to +1 opportunity-heavy

        # Combine with sentiment
        combined_score = 0.6 * tilt_raw + 0.4 * max(-1.0, min(1.0, sentiment.overallsentiment / 2.0))
        if combined_score >= 0.25:
            label = "bullish"
        elif combined_score <= -0.25:
            label = "bearish"
        else:
            label = "balanced"

        # Confidence from signal volume + sentiment confidence
        signal_factor = min(1.0, total / 10.0)
        confidence = min(1.0, 0.5 * signal_factor + 0.5 * sentiment.confidencelevel)
        return label, round(confidence, 3)

@dataclass
class ClinicalTrialIntelligence:
    phasedistribution: Dict[str, int]
    riskscore: float                    # 0–100, higher = more risk
    approvalprobability: float          # 0–1
    competitivetrialdensity: Dict[str, Any]
    regulatoryriskflags: List[str]
    estimatedapprovaltimeline: str
    trialdesignquality: str             # STRONG | ADEQUATE | WEAK | UNKNOWN
    bayesiandetails: Optional[Dict[str, Any]] = None  # from Bayesian helper


@dataclass
class CapitalAllocationIntelligence:
    rdspendtrajectory: str              # INCREASING | STABLE | DECREASING | UNKNOWN
    rdconfidence: float                 # 0–1
    maprobability: float                # 0–1
    geographicexpansionsignals: List[Dict[str, Any]]
    portfoliopivotindicators: List[Dict[str, Any]]
    capitalefficiencyscore: float       # 0–100
    investmentthesisimpact: str         # Positive | Neutral | Negative
    cashdeploymentstrategy: str         # GROWTH | BALANCE | RETURN
    notes: List[str] = field(default_factory=list)


@dataclass
class CompetitivePressureScore:
    overallpressurescore: float         # 0–100
    therapeuticareathreats: Dict[str, Dict[str, Any]]
    pricingpowerindex: float            # 0–100, higher better pricing power
    marketsharevulnerability: str       # HIGH | MEDIUM | LOW
    defensivemoatstrength: float        # 0–100
    patentcliffrisk: float              # 0–100
    biosimilarthreatlevel: str          # HIGH | MEDIUM | LOW


class Level4PredictiveModelingMixin(Level3ContextualIntelligenceMixin):
    """
    Level 4 Intelligence – Predictive Modeling.

    Uses:
    - Level 2 pattern-mix signals.
    - Level 3 context (sentiment, narrative).
    - CIKnowledgeBase priors (phases, therapeutic areas).

    To generate:
    - Clinical development risk and approval probability.
    - Capital allocation trajectory and M&A appetite.
    - Competitive pressure in key therapeutic areas. [file:138]
    """

    # ------------------------------------------------------------------
    # CLINICAL RISK (PIPELINE-LEVEL, NON-BAYES)
    # ------------------------------------------------------------------

    def generate_clinical_risk_score(self, pipelinedata: Dict[str, Any]) -> ClinicalTrialIntelligence:
        """
        Pipeline-level clinical development risk assessment.

        Input: pipelinedata["phasedistribution"] like:
        {
            "preclinical": 5, "phase1": 3, "phase2": 4,
            "phase3": 2, "pivotal": 1, "ndablafiled": 1
        } [file:138]
        """
        phasedist = pipelinedata.get("phasedistribution") or {}
        if not phasedist:
            # Default neutral if pipeline not provided
            phasedist = {
                "preclinical": 1,
                "phase1": 1,
                "phase2": 1,
                "phase3": 1,
                "pivotal": 0,
                "ndablafiled": 0,
            }

        phaseriskweights = {
            "preclinical": 0.95,
            "phase1": 0.85,
            "phase2": 0.70,
            "phase3": 0.45,
            "pivotal": 0.30,
            "ndablafiled": 0.15,
        }
        total_programs = max(1, sum(phasedist.values()))
        weighted_risk = 0.0
        for phase, count in phasedist.items():
            w = phaseriskweights.get(phase.lower(), 0.5)
            weighted_risk += (count / total_programs) * w * 100.0
        weighted_risk = max(0.0, min(100.0, weighted_risk))

        approval_prob = max(0.0, min(1.0, 1.0 - (weighted_risk / 100.0)))

        # Estimate average timeline using CIKnowledgeBase.PHASE_TIMELINES
        avg_timeline_months = 0.0
        for phase, count in phasedist.items():
            try:
                phase_key = phase.upper().replace(" ", "").replace("-", "_")
                phase_cfg = CIKnowledgeBase.PHASE_TIMELINES.get(ClinicalPhaseEnum[phase_key], {})
                duration = phase_cfg.get("duration_months") or phase_cfg.get("durationmonths") or 24
            except Exception:
                duration = 24
            avg_timeline_months += (count / total_programs) * float(duration)

        if avg_timeline_months > 0:
            timeline_str = f"{int(round(avg_timeline_months))} months"
        else:
            timeline_str = "Unknown"

        trial_quality = self._assess_trial_quality(phasedist)

        return ClinicalTrialIntelligence(
            phasedistribution=phasedist,
            riskscore=round(weighted_risk, 2),
            approvalprobability=round(approval_prob, 3),
            competitivetrialdensity={},           # reserved for external registries later
            regulatoryriskflags=[],
            estimatedapprovaltimeline=timeline_str,
            trialdesignquality=trial_quality,
        )

    def _assess_trial_quality(self, phasedist: Dict[str, int]) -> str:
        """
        Heuristic trial design quality from phase mix.

        - STRONG: >=50% programs are Phase 3/Pivotal/NDA-BLA.
        - ADEQUATE: 30–50%.
        - WEAK: <30%. [file:138]
        """
        if not phasedist:
            return "UNKNOWN"
        total = sum(phasedist.values())
        if total == 0:
            return "UNKNOWN"

        late_stage = (
            phasedist.get("phase3", 0)
            + phasedist.get("pivotal", 0)
            + phasedist.get("ndablafiled", 0)
        )
        late_ratio = late_stage / total
        if late_ratio >= 0.5:
            return "STRONG"
        if late_ratio >= 0.3:
            return "ADEQUATE"
        return "WEAK"

    # ------------------------------------------------------------------
    # CLINICAL RISK (BAYES-INTEGRATED, OPTIONAL, PER-ASSET)
    # ------------------------------------------------------------------

    def generate_clinical_risk_score_bayesian(
        self,
        response: Response,
        therapeutic_area: str,
        current_phase: str,
    ) -> ClinicalTrialIntelligence:
        """
        Bayesian upgrade using update_approval_probability_from_text over raw page
        (TA + phase) to refine approval probability. [file:138]
        """
        try:
            all_text = " ".join(response.css("body ::text").getall())
            bayes_result = update_approval_probability_from_text(
                text=all_text,
                therapeutic_area=therapeutic_area,
                current_phase=current_phase,
            )
        except Exception as e:
            logger.error("Bayesian clinical risk failed", extra={"error": str(e)})
            bayes_result = {
                "therapeutic_area": therapeutic_area,
                "phase": current_phase,
                "base_approval_probability": 0.30,
                "final_approval_probability": 0.30,
                "signals_used": [],
                "contributions": [],
            }

        final_prob = float(bayes_result.get("final_approval_probability", 0.30))
        risk_score = 100.0 * (1.0 - final_prob)

        return ClinicalTrialIntelligence(
            phasedistribution={current_phase.lower(): 1},
            riskscore=round(risk_score, 2),
            approvalprobability=round(final_prob, 3),
            competitivetrialdensity={},
            regulatoryriskflags=bayes_result.get("signals_used", []),
            estimatedapprovaltimeline="NA",  # can be filled phase-specific if needed
            trialdesignquality="UNKNOWN",
            bayesiandetails={
                "therapeutic_area": bayes_result.get("therapeutic_area"),
                "phase": bayes_result.get("phase"),
                "baseprob": bayes_result.get("base_approval_probability"),
                "finalprob": bayes_result.get("final_approval_probability"),
                "contributions": bayes_result.get("contributions", []),
            },
        )

    # ------------------------------------------------------------------
    # CAPITAL ALLOCATION FORECAST
    # ------------------------------------------------------------------

    def forecast_capital_allocation(
        self,
        level1_investor_data: Dict[str, Any],
        level2_signals: List[Level2Signal],
    ) -> CapitalAllocationIntelligence:
        """
        Forecast capital allocation strategy using:

        - Level 1 investorrelations["financialthemes"].
        - Level 2 corporate/financial signals. [file:138]
        """
        financial_themes = level1_investor_data.get("financialthemes") or []

        # R&D trajectory from themes
        rd_keywords = ["investment", "pipeline", "innovation", "r&d", "rd"]
        rd_mentions = sum(t.get("frequency", 0) for t in financial_themes if t.get("keyword") in rd_keywords)

        if rd_mentions >= 8:
            rd_trend = "INCREASING"
            rd_conf = 0.80
        elif rd_mentions >= 3:
            rd_trend = "STABLE"
            rd_conf = 0.65
        elif rd_mentions == 0:
            rd_trend = "DECREASING"
            rd_conf = 0.55
        else:
            rd_trend = "UNKNOWN"
            rd_conf = 0.40

        # M&A probability from Level 2 signals
        ma_signals = [
            s
            for s in level2_signals
            if (s.signaltype or "").upper() in {"MERGERACQUISITION", "MERGER_ACQUISITION"}
        ]
        ma_probability = min(0.95, 0.10 + 0.15 * len(ma_signals))

        # Geographic expansion signals
        expansion_signals = [
            s
            for s in level2_signals
            if (s.kbkey or "").startswith("market_expansion")
            or ("geographic" in (s.catalysttype or "").lower())
        ]
        geo_expansion: List[Dict[str, Any]] = []
        if expansion_signals:
            geo_expansion.append({"region": "global", "confidence": 0.60})

        # Capital efficiency heuristic
        if rd_trend == "INCREASING" and ma_probability >= 0.5:
            cap_eff = 75.0
            thesis_impact = "Positive"
            cash_strategy = "GROWTH"
        elif rd_trend == "DECREASING" and ma_probability <= 0.3:
            cap_eff = 55.0
            thesis_impact = "Neutral"
            cash_strategy = "BALANCE"
        else:
            cap_eff = 65.0
            thesis_impact = "Neutral"
            cash_strategy = "BALANCE"

        notes: List[str] = []
        if ma_signals:
            notes.append(f"{len(ma_signals)} M&A-related signals detected.")
        if expansion_signals:
            notes.append("Evidence of geographic expansion initiatives.")

        return CapitalAllocationIntelligence(
            rdspendtrajectory=rd_trend,
            rdconfidence=round(rd_conf, 3),
            maprobability=round(ma_probability, 3),
            geographicexpansionsignals=geo_expansion,
            portfoliopivotindicators=[],  # can be filled from modality/TA shifts
            capitalefficiencyscore=cap_eff,
            investmentthesisimpact=thesis_impact,
            cashdeploymentstrategy=cash_strategy,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # COMPETITIVE PRESSURE
    # ------------------------------------------------------------------

    def calculate_competitive_pressure(
        self,
        tamentions: Dict[str, Any],
    ) -> CompetitivePressureScore:
        """
        Multi-dimensional competitive pressure score by therapeutic area.

        Input: tamentions from Level 1 productsinnovation["therapeuticareamentions"]. [file:138]
        """
        if not tamentions:
            return CompetitivePressureScore(
                overallpressurescore=50.0,
                therapeuticareathreats={},
                pricingpowerindex=50.0,
                marketsharevulnerability="MEDIUM",
                defensivemoatstrength=50.0,
                patentcliffrisk=60.0,
                biosimilarthreatlevel="MEDIUM",
            )

        intensity_scores = {
            "extreme": 90,
            "high": 75,
            "moderate": 50,
            "low": 30,
            "verylow": 15,
        }

        total_pressure = 0.0
        threat_count = 0
        ta_threats: Dict[str, Dict[str, Any]] = {}

        for ta_name, meta in tamentions.items():
            kb_ta = CIKnowledgeBase.THERAPEUTIC_AREAS.get(ta_name, {})
            intensity = kb_ta.get("competitive_intensity") or meta.get("competitiveintensity") or "moderate"
            score = intensity_scores.get(intensity, 50)
            total_pressure += score
            threat_count += 1
            ta_threats[ta_name] = {
                "competitiveintensity": intensity,
                "threatscore": score,
                "marketgrowth": kb_ta.get("growth_rate") or meta.get("growthrate") or "unknown",
                "pricingpower": kb_ta.get("pricing_power", "medium"),
                "marketsizebn": kb_ta.get("market_size_bn", 0),
            }

        avg_pressure = total_pressure / threat_count if threat_count > 0 else 50.0
        avg_pressure = max(0.0, min(100.0, avg_pressure))

        pricing_power_index = max(10.0, 100.0 - avg_pressure)
        moat_strength = max(10.0, 100.0 - avg_pressure)

        if avg_pressure >= 75:
            vuln = "HIGH"
            biosim = "HIGH"
        elif avg_pressure >= 50:
            vuln = "MEDIUM"
            biosim = "MEDIUM"
        else:
            vuln = "LOW"
            biosim = "MEDIUM"

        return CompetitivePressureScore(
            overallpressurescore=round(avg_pressure, 2),
            therapeuticareathreats=ta_threats,
            pricingpowerindex=round(pricing_power_index, 2),
            marketsharevulnerability=vuln,
            defensivemoatstrength=round(moat_strength, 2),
            patentcliffrisk=60.0,   # placeholder until patent data wired
            biosimilarthreatlevel=biosim,
        )


# ============================================================================
# LEVEL 5 PRESCRIPTIVE ANALYTICS (ALPHA)
# ============================================================================


class InvestmentRecommendationEnum(Enum):
    STRONGBUY = "strongbuy"
    BUY = "buy"
    ACCUMULATE = "accumulate"
    HOLD = "hold"
    REDUCE = "reduce"
    SELL = "sell"


class ConvictionLevelEnum(Enum):
    VERYHIGH = "veryhigh"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class AlphaSignals:
    recommendation: InvestmentRecommendationEnum
    convictionlevel: ConvictionLevelEnum
    opportunityscore: float          # 0–100
    riskscore: float                 # 0–100
    netalphascore: float             # opportunity - risk
    investmentdrivers: List[Dict[str, Any]]
    keyrisks: List[Dict[str, Any]]
    valuationimpact: str             # POSITIVE | NEUTRAL | NEGATIVE
    pricetargetdelta: Optional[float]  # None or % points, your convention


@dataclass
class ExecutiveDashboard:
    overallhealthscore: float        # 0–100
    scorecard: Dict[str, float]      # component -> score
    trafficlights: Dict[str, str]    # component -> GREEN/YELLOW/RED
    criticalalerts: List[Dict[str, Any]]
    strategicimperatives: List[str]
    onelinesummary: str


class Level5PrescriptiveAnalyticsMixin(Level4PredictiveModelingMixin):
    """
    Level 5 Intelligence – Prescriptive Analytics & Alpha Generation.

    Combines Levels 2–4 into:
    - Explicit buy/sell/hold recommendations.
    - Conviction and price target deltas.
    - Executive dashboard for C-suite decisioning. [file:138]
    """

    # ------------------------------------------------------------------
    # ALPHA SIGNALS
    # ------------------------------------------------------------------

    def generate_alpha_signals(
        self,
        sentiment: Level3SentimentSummary,
        clinicalrisk: ClinicalTrialIntelligence,
        capital: CapitalAllocationIntelligence,
        competitive: CompetitivePressureScore,
        signals: List[Level2Signal],
    ) -> AlphaSignals:
        """
        Generate investment-grade alpha signals.

        Returns AlphaSignals with BUY/SELL/HOLD-type recommendation. [file:138]
        """
        # Opportunity side
        strong_opp_signals = [
            s for s in signals
            if (s.investorlens or "").upper().startswith("OPPORTUNITY") and s.confidence >= 0.7
        ]
        critical_opp = [s for s in strong_opp_signals if (s.competitiveimpact or "").upper() == "CRITICAL"]
        opportunity_factors: Dict[str, float] = {}

        if strong_opp_signals:
            opportunity_factors["signal_volume"] = min(30.0, len(strong_opp_signals) * 5.0)
        if critical_opp:
            opportunity_factors["critical_catalysts"] = min(40.0, len(critical_opp) * 10.0)
        if sentiment.overallsentiment > 0.3:
            opportunity_factors["positive_tone"] = min(20.0, sentiment.overallsentiment * 10.0)
        if capital.rdspendtrajectory == "INCREASING":
            opportunity_factors["rd_investment"] = 15.0

        opportunity_score = sum(opportunity_factors.values())
        opportunity_score = max(0.0, min(100.0, opportunity_score))

        # Risk side
        strong_risk_signals = [
            s for s in signals
            if (s.investorlens or "").upper().startswith("RISK") and s.confidence >= 0.7
        ]
        critical_risk = [s for s in strong_risk_signals if (s.competitiveimpact or "").upper() == "CRITICAL"]
        risk_factors: Dict[str, float] = {}

        if strong_risk_signals:
            risk_factors["signal_volume"] = min(30.0, len(strong_risk_signals) * 5.0)
        if critical_risk:
            risk_factors["critical_catalysts"] = min(40.0, len(critical_risk) * 10.0)
        if clinicalrisk.riskscore > 60.0:
            risk_factors["clinical_risk"] = (clinicalrisk.riskscore - 60.0) * 0.8
        if competitive.overallpressurescore > 70.0:
            risk_factors["competitive_pressure"] = (competitive.overallpressurescore - 70.0) * 0.7
        if sentiment.overallsentiment < -0.3:
            risk_factors["negative_tone"] = min(20.0, abs(sentiment.overallsentiment) * 10.0)

        risk_score = sum(risk_factors.values())
        risk_score = max(0.0, min(100.0, risk_score))

        net_alpha = opportunity_score - risk_score

        # Recommendation mapping
        if net_alpha >= 30:
            recommendation = InvestmentRecommendationEnum.STRONGBUY
            conviction = ConvictionLevelEnum.VERYHIGH
        elif net_alpha >= 15:
            recommendation = InvestmentRecommendationEnum.BUY
            conviction = ConvictionLevelEnum.HIGH
        elif net_alpha >= 5:
            recommendation = InvestmentRecommendationEnum.ACCUMULATE
            conviction = ConvictionLevelEnum.MEDIUM
        elif net_alpha <= -30:
            recommendation = InvestmentRecommendationEnum.SELL
            conviction = ConvictionLevelEnum.VERYHIGH
        elif net_alpha <= -15:
            recommendation = InvestmentRecommendationEnum.REDUCE
            conviction = ConvictionLevelEnum.HIGH
        elif net_alpha <= -5:
            recommendation = InvestmentRecommendationEnum.REDUCE
            conviction = ConvictionLevelEnum.MEDIUM
        else:
            recommendation = InvestmentRecommendationEnum.HOLD
            conviction = ConvictionLevelEnum.LOW

        # Valuation impact + price target delta (simple heuristic)
        if net_alpha >= 10:
            valuation_impact = "POSITIVE"
        elif net_alpha <= -10:
            valuation_impact = "NEGATIVE"
        else:
            valuation_impact = "NEUTRAL"

        price_target_delta = round(net_alpha * 0.5, 2) if abs(net_alpha) >= 3 else None

        drivers = [
            {"factor": k, "contribution": round(v, 2)}
            for k, v in opportunity_factors.items()
            if v >= 5.0
        ]
        risks = [
            {"factor": k, "severity": round(v, 2)}
            for k, v in risk_factors.items()
            if v >= 5.0
        ]

        return AlphaSignals(
            recommendation=recommendation,
            convictionlevel=conviction,
            opportunityscore=round(opportunity_score, 2),
            riskscore=round(risk_score, 2),
            netalphascore=round(net_alpha, 2),
            investmentdrivers=drivers,
            keyrisks=risks,
            valuationimpact=valuation_impact,
            pricetargetdelta=price_target_delta,
        )

    # ------------------------------------------------------------------
    # EXECUTIVE DASHBOARD
    # ------------------------------------------------------------------

    def generate_executive_dashboard(
        self,
        sentiment: Level3SentimentSummary,
        clinicalrisk: ClinicalTrialIntelligence,
        competitive: CompetitivePressureScore,
        alpha: AlphaSignals,
    ) -> ExecutiveDashboard:
        """
        Generate C-suite executive summary dashboard. [file:138]
        """
        # Normalize sentiment from approx -3..3 -> 0..100
        sentiment_score = max(0.0, min(100.0, ((sentiment.overallsentiment + 3.0) / 6.0) * 100.0))
        clinical_score = max(0.0, min(100.0, (1.0 - clinicalrisk.riskscore / 100.0) * 100.0))
        competitive_score = max(0.0, min(100.0, 100.0 - competitive.overallpressurescore))
        alpha_score = max(0.0, min(100.0, (alpha.netalphascore + 50.0) * 100.0 / 100.0))

        health_components: Dict[str, float] = {
            "sentiment": sentiment_score,
            "clinicalpipeline": clinical_score,
            "competitiveposition": competitive_score,
            "alphapotential": alpha_score,
        }
        overall_health = sum(health_components.values()) / max(1, len(health_components))

        def _traffic_light(score: float) -> str:
            if score >= 70:
                return "GREEN"
            if score >= 40:
                return "YELLOW"
            return "RED"

        traffic_lights = {k: _traffic_light(v) for k, v in health_components.items()}

        alerts: List[Dict[str, Any]] = []
        if clinicalrisk.riskscore >= 75.0:
            alerts.append({"type": "CLINICALRISK", "severity": "HIGH", "message": "Pipeline risk above threshold."})
        if competitive.overallpressurescore >= 80.0:
            alerts.append(
                {"type": "COMPETITIVETHREAT", "severity": "CRITICAL", "message": "Extreme competitive pressure detected."}
            )

        imperatives: List[str] = []
        if alpha.recommendation in (InvestmentRecommendationEnum.STRONGBUY, InvestmentRecommendationEnum.BUY):
            imperatives.append("Accelerate growth investments in core franchises.")
        if clinicalrisk.riskscore >= 60.0:
            imperatives.append("Diversify pipeline risk and reinforce late-stage assets.")
        if competitive.overallpressurescore >= 70.0:
            imperatives.append("Strengthen competitive moat and market access strategy.")

        rec_label = alpha.recommendation.value.replace("_", " ").upper()
        conv_label = alpha.convictionlevel.value.replace("_", " ").title()
        summary = f"{rec_label} with {conv_label} conviction. Overall health ~{round(overall_health, 1)}."

        return ExecutiveDashboard(
            overallhealthscore=round(overall_health, 2),
            scorecard=health_components,
            trafficlights=traffic_lights,
            criticalalerts=alerts,
            strategicimperatives=imperatives,
            onelinesummary=summary,
        )
# ============================================================================
# LEVEL 6 AUTONOMOUS LEARNING + FINAL SPIDER
# ============================================================================
import json
import logging
import os
import traceback
from dataclasses import dataclass, field, asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


# ---------- Shared helpers (JSON-safe + clamp) ----------

def to_json_safe(obj: Any) -> Any:
    """
    Convert any nested structure to JSON-serializable types.

    - Dataclasses -> dict
    - Enums -> .value
    - Sets/tuples -> lists
    - Fallback -> repr() for non-primitive, non-None
    """
    if is_dataclass(obj):
        return {k: to_json_safe(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(v) for v in obj]
    if hasattr(obj, "value"):
        return obj.value
    if not isinstance(obj, (str, int, float, bool)) and obj is not None:
        return repr(obj)
    return obj


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def clamp100(x: float) -> float:
    return max(0.0, min(100.0, float(x)))


# ---------- Level 6 learning state ----------

@dataclass
class ExtractionStats:
    successes: int = 0
    attempts: int = 0

    @property
    def success_rate(self) -> float:
        if self.attempts == 0:
            return 0.0
        return self.successes / self.attempts


@dataclass
class MethodAdjustmentState:
    threshold_adjustments: int = 0
    current_multiplier: float = 1.0


@dataclass
class LearningState:
    """
    Persistent, lightweight learning state for Level 6.
    """
    extraction_success_rate: Dict[str, ExtractionStats] = field(default_factory=dict)
    signal_precision: Dict[str, float] = field(default_factory=dict)
    false_positive_history: List[Dict[str, Any]] = field(default_factory=list)
    extraction_adjustments: Dict[str, MethodAdjustmentState] = field(default_factory=dict)


@dataclass
class AdaptiveThresholds:
    """
    High-level knobs, which can be tuned by Level 6.
    """
    confidence_threshold: float = 0.65
    signal_strength_threshold: float = 0.70
    sentiment_sensitivity: float = 1.0


class Level6AutonomousIntelligenceMixin(Level5PrescriptiveAnalyticsMixin):
    """
    Level 6 Intelligence – Autonomous Self-Learning.
    """

    LEARNING_STATE_FILE: str = os.environ.get(
        "CI_LEARNING_STATE_FILE",
        "ci_learning_state.json",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.learning_state: LearningState = LearningState()
        self.adaptive_thresholds: AdaptiveThresholds = AdaptiveThresholds()
        self.stats: Dict[str, Any] = {
            "pages_processed": 0,
            "signals_detected": 0,
            "errors": 0,
        }
        self._load_learning_state()

    # ---------- Persistence ----------

    def _load_learning_state(self) -> None:
        if not os.path.exists(self.LEARNING_STATE_FILE):
            logger.info("LEVEL6: no existing learning state file, starting fresh")
            return
        try:
            with open(self.LEARNING_STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

            esr_raw = data.get("extraction_success_rate", {})
            adj_raw = data.get("extraction_adjustments", {})

            self.learning_state = LearningState(
                extraction_success_rate={
                    k: ExtractionStats(**v) for k, v in esr_raw.items()
                },
                signal_precision=data.get("signal_precision", {}),
                false_positive_history=data.get("false_positive_history", []),
                extraction_adjustments={
                    k: MethodAdjustmentState(**v) for k, v in adj_raw.items()
                },
            )

            atraw = data.get("adaptive_thresholds")
            if atraw:
                self.adaptive_thresholds = AdaptiveThresholds(**atraw)

            logger.info("LEVEL6: learning state loaded from %s", self.LEARNING_STATE_FILE)
        except Exception as exc:
            logger.error(
                "LEVEL6: failed to load learning state",
                extra={"error": str(exc), "traceback": traceback.format_exc()},
            )

    def _save_learning_state(self) -> None:
        try:
            payload = {
                "extraction_success_rate": {
                    k: asdict(v)
                    for k, v in self.learning_state.extraction_success_rate.items()
                },
                "signal_precision": self.learning_state.signal_precision,
                "false_positive_history": self.learning_state.false_positive_history,
                "extraction_adjustments": {
                    k: asdict(v)
                    for k, v in self.learning_state.extraction_adjustments.items()
                },
                "adaptive_thresholds": asdict(self.adaptive_thresholds),
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            with open(self.LEARNING_STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            logger.info("LEVEL6: learning state saved to %s", self.LEARNING_STATE_FILE)
        except Exception as exc:
            logger.error(
                "LEVEL6: failed to save learning state",
                extra={"error": str(exc), "traceback": traceback.format_exc()},
            )

    # ---------- Adaptive thresholds ----------

    def adjust_extraction_parameters(self, method: str, adjustment: str) -> None:
        """
        Adaptively adjust extraction parameters for a named method.
        """
        state = self.learning_state.extraction_adjustments.get(method)
        if state is None:
            state = MethodAdjustmentState()
            self.learning_state.extraction_adjustments[method] = state

        if adjustment == "lower_threshold":
            state.current_multiplier *= 0.95
            logger.info(
                "LEVEL6: lowered threshold for %s (mult=%.3f)",
                method,
                state.current_multiplier,
            )
        elif adjustment == "raise_threshold":
            state.current_multiplier *= 1.05
            logger.info(
                "LEVEL6: raised threshold for %s (mult=%.3f)",
                method,
                state.current_multiplier,
            )
        state.threshold_adjustments += 1

    def get_adaptive_threshold(self, method: str, base_threshold: float) -> float:
        """
        Get adaptive threshold for a method (e.g. confidence cutoff).
        """
        state = self.learning_state.extraction_adjustments.get(method)
        if not state:
            return base_threshold
        return clamp01(base_threshold * state.current_multiplier)

    # ---------- Simple online learning hooks ----------

    def learn_from_signal_patterns(self, signals: List["Level2Signal"]) -> None:
        """
        Lightweight Level 6 learning pass over emitted signals.
        """
        if not signals:
            return

        from collections import Counter

        types = [s.signaltype for s in signals if getattr(s, "signaltype", None)]
        counter = Counter(types)
        for sig_type, count in counter.items():
            if count >= 5:
                logger.info(
                    "LEVEL6: high-frequency signal detected: %s (%d occurrences).",
                    sig_type,
                    count,
                )

    def record_false_positive(self, signal: "Level2Signal", reason: str) -> None:
        """
        Hook for manual review pipeline to log a false positive signal.
        """
        entry = {
            "signalid": signal.signalid,
            "signaltype": signal.signaltype,
            "kbkey": signal.kbkey,
            "reason": reason,
            "detectedat": signal.detectedat,
        }
        self.learning_state.false_positive_history.append(entry)

    def update_extraction_stats(self, method: str, success: bool) -> None:
        stats = self.learning_state.extraction_success_rate.get(method)
        if stats is None:
            stats = ExtractionStats()
            self.learning_state.extraction_success_rate[method] = stats
        stats.attempts += 1
        if success:
            stats.successes += 1

        if stats.attempts >= 10:
            rate = stats.success_rate
            if rate <= 0.50:
                self.adjust_extraction_parameters(method, "lower_threshold")
            elif rate >= 0.90:
                self.adjust_extraction_parameters(method, "raise_threshold")

    # ---------- Spider lifecycle hooks ----------

    def closed(self, reason: str) -> None:
        """
        Persist learning state at spider shutdown.
        """
        logger.info("Spider closed: %s, saving Level 6 learning state.", reason)
        self._save_learning_state()
        if hasattr(super(), "closed"):
            try:
                super().closed(reason)
            except Exception as exc:
                logger.error(
                    "LEVEL6: error in super().closed",
                    extra={"error": str(exc), "traceback": traceback.format_exc()},
                )


logger = logging.getLogger(__name__)


def to_json_safe(obj: Any) -> Any:
    """Convert any nested structure to JSON-serializable types."""
    from dataclasses import is_dataclass, asdict

    if is_dataclass(obj):
        return {k: to_json_safe(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(v) for v in obj]
    if hasattr(obj, "value"):
        return obj.value
    if not isinstance(obj, (str, int, float, bool)) and obj is not None:
        return repr(obj)
    return obj


class AdvancedStrategicCISpider(Level6AutonomousIntelligenceMixin, scrapy.Spider):
    """
    Advanced Strategic Competitive Intelligence Spider.

    Thin orchestration layer over Levels 1–6. All heavy lifting lives in
    mixins and models to keep this spider maintainable and production-grade.
    """

    name = "advanced_ci_spider"

    custom_settings = {
        # Concurrency & Performance
        "CONCURRENT_REQUESTS": 16,
        "CONCURRENT_REQUESTS_PER_DOMAIN": 8,
        "DOWNLOAD_DELAY": 2.0,
        "RANDOMIZE_DOWNLOAD_DELAY": True,
        # AutoThrottle
        "AUTOTHROTTLE_ENABLED": True,
        "AUTOTHROTTLE_START_DELAY": 1.0,
        "AUTOTHROTTLE_MAX_DELAY": 10.0,
        "AUTOTHROTTLE_TARGET_CONCURRENCY": 4.0,
        # Retries & Timeouts
        "RETRY_ENABLED": True,
        "RETRY_TIMES": 3,
        "RETRY_HTTP_CODES": [500, 502, 503, 504, 408, 429],
        "DOWNLOAD_TIMEOUT": 30,
        # Compression
        "COMPRESSION_ENABLED": True,
        # Cookies
        "COOKIES_ENABLED": False,
        # Redirect
        "REDIRECT_ENABLED": True,
        "REDIRECT_MAX_TIMES": 3,
        # Depth
        "DEPTH_LIMIT": 3,
        # UA
        "USER_AGENT": (
            "Mozilla/5.0 (compatible; StrategicCIBot/1.0; "
            "+https://example.com/bot)"
        ),
        # Logging
        "LOG_LEVEL": "INFO",
        "LOG_FORMAT": "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        # Stats
        "STATS_DUMP": True,
    }

    def __init__(
        self,
        start_url: Optional[str] = None,
        extraction_profile: str = "balanced",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.stats: Dict[str, Any] = {
            "pages_processed": 0,
            "signals_detected": 0,
            "errors": 0,
        }
        self.extraction_profile: str = extraction_profile

        # Level 6 learning state from mixin
        self._load_learning_state()

        # Normalize start_urls
        if getattr(self, "start_url", None):
            self.start_urls: List[str] = [self.start_url]  # type: ignore[attr-defined]
        elif start_url:
            self.start_urls = [start_url]
        elif not getattr(self, "start_urls", []):
            self.start_urls = [
                "https://www.novartis.com",
                "https://www.pfizer.com",
            ]
        self.start_urls = [str(u) for u in self.start_urls]

        # Safe defaults used in fallback
        self.default_recommendation = InvestmentRecommendationEnum.HOLD
        self.default_conviction = ConvictionLevelEnum.MEDIUM

    # ------------------------------------------------------------------
    # Crawl entrypoints
    # ------------------------------------------------------------------

    def start_requests(self):
        """
        Generate initial requests from configured start_urls.

        Scrapy >=2.13 prefers async start(), but start_requests is still supported;
        you can later add async start() for future-proofing.
        """
        for url in self.start_urls:
            company = urlparse(url).netloc or "unknown"
            yield Request(
                url=url,
                callback=self.parse_company_intelligence,
                errback=self.handle_error,
                meta={"company_name": company},
            )

    # ------------------------------------------------------------------
    # Recommendation summary helper (aligned with your AlphaSignals)
    # ------------------------------------------------------------------

    def make_recommendation_summary(self, alpha: AlphaSignals) -> Dict[str, Any]:
        """
        Convert AlphaSignals into a compact, JSON-safe recommendation summary.

        Guarantees:
        - Never raises on missing/invalid fields.
        - Always returns a dict with stable keys.
        - Encodes rationale using top driver and risk when available.
        """
        try:
            # Core fields
            try:
                action = getattr(getattr(alpha, "recommendation", None), "value", None) \
                         or str(getattr(alpha, "recommendation", "hold"))
            except Exception:
                action = "hold"

            try:
                conviction = getattr(getattr(alpha, "convictionlevel", None), "value", None) \
                             or str(getattr(alpha, "convictionlevel", "medium"))
            except Exception:
                conviction = "medium"

            try:
                raw_score = float(getattr(alpha, "netalphascore", 0.0) or 0.0)
            except Exception:
                raw_score = 0.0

            # Rationale from drivers & risks
            rationale_parts: List[str] = []

            drivers = getattr(alpha, "investmentdrivers", None) or []
            if isinstance(drivers, list) and drivers:
                top_driver = drivers[0] or {}
                try:
                    factor = top_driver.get("factor", "unknown driver")
                    contrib = top_driver.get("contribution", "n/a")
                    rationale_parts.append(
                        f"Key driver: {factor} (contribution {contrib})"
                    )
                except Exception:
                    pass

            risks = getattr(alpha, "keyrisks", None) or []
            if isinstance(risks, list) and risks:
                top_risk = risks[0] or {}
                try:
                    factor = top_risk.get("factor", "unknown risk")
                    severity = top_risk.get("severity", "n/a")
                    rationale_parts.append(
                        f"Key risk: {factor} (severity {severity})"
                    )
                except Exception:
                    pass

            rationale = (
                " | ".join(rationale_parts)
                or "Derived from opportunity, risk mix, clinical and competitive signals."
            )

            try:
                valuation_impact = str(
                    getattr(alpha, "valuationimpact", "NEUTRAL")
                ).upper()
            except Exception:
                valuation_impact = "NEUTRAL"

            try:
                price_target_delta = getattr(alpha, "pricetargetdelta", None)
                if price_target_delta is not None:
                    price_target_delta = float(price_target_delta)
            except Exception:
                price_target_delta = None

            return {
                "action": action,
                "conviction": conviction,
                "score": round(raw_score, 2),
                "valuation_impact": valuation_impact,
                "price_target_delta": price_target_delta,
                "rationale": rationale,
                "horizon": "12M",
            }

        except Exception as e:
            self.logger.error(
                "make_recommendation_summary_failed",
                extra={"error": str(e), "traceback": traceback.format_exc()},
            )
            return {
                "action": "hold",
                "conviction": "medium",
                "score": 0.0,
                "valuation_impact": "NEUTRAL",
                "price_target_delta": None,
                "rationale": "Fallback summary due to internal error.",
                "horizon": "12M",
            }

    # ------------------------------------------------------------------
    # MAIN CI PIPELINE
    # ------------------------------------------------------------------

    def parse_company_intelligence(self, response: Response):
        """Main parsing method – orchestrates all intelligence levels end-to-end."""
        self.logger.info(f"Processing: {response.url}")
        self.stats["pages_processed"] += 1

        intelligence: Dict[str, Any] = {
            "metadata": {
                "url": response.url,
                "company": response.meta.get("company_name", "unknown"),
                "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
                "intelligence_level": "level_1_to_6",
                "spider_version": "11.0.0",
            },
            "level_1_basic": {},
            "level_2_patterns": {},
            "level_3_contextual": {},
            "level_4_predictive": {},
            "level_5_prescriptive": {},
            "level_6_adaptive": {},
        }

        level1_doc = None
        level2_signals: List[Level2Signal] = []
        level3_ctx = None
        pipeline_intelligence: Dict[str, Any] = {}
        esg_materiality: Dict[str, Any] = {}
        clinical_risk: Dict[str, Any] = {}
        capital_allocation: Dict[str, Any] = {}
        competitive_pressure: Dict[str, Any] = {}
        alpha_signals: Optional[AlphaSignals] = None

        try:
            # LEVEL 1 – structured document metadata
            try:
                self.logger.info("Level 1: Basic extraction...")
                level1_doc = self.extract_level1_intelligence(response)
                intelligence["level_1_basic"] = {
                    "document_metadata": to_json_safe(level1_doc),
                }
            except Exception as e:
                self.stats["errors"] += 1
                self.logger.error(
                    "level1_extraction_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )
                intelligence["level_1_basic"] = {
                    "document_metadata": {},
                    "error": "Level 1 extraction failed",
                }

            # LEVEL 2 – pattern recognition (Level2Signal dataclasses)
            try:
                self.logger.info("Level 2: Pattern recognition...")
                raw_signals = self.extract_level2_signals(response) or []

                level2_signals = []
                for s in raw_signals:
                    try:
                        signal_type = getattr(s, "signaltype", None) or getattr(
                            s, "signal_type", None
                        )
                        if not signal_type:
                            self.logger.warning(
                                "level2_missing_signal_type",
                                extra={"url": response.url,
                                       "raw_signal": to_json_safe(s)},
                            )
                            continue
                        level2_signals.append(s)
                    except Exception as sig_exc:
                        self.logger.error(
                            "level2_signal_normalization_error",
                            extra={
                                "url": response.url,
                                "error": str(sig_exc),
                                "raw_signal": to_json_safe(s),
                                "traceback": traceback.format_exc(),
                            },
                        )
                        continue

                self.stats["signals_detected"] += len(level2_signals)

                try:
                    pipeline_intelligence = {}  # plug real pipeline logic later
                except Exception as pipe_exc:
                    self.logger.warning(
                        "pipeline_intelligence_error",
                        extra={"url": response.url, "error": str(pipe_exc)},
                    )
                    pipeline_intelligence = {}

                try:
                    esg_materiality = self.score_esg_materiality(response) or {}
                except Exception as esg_exc:
                    self.logger.warning(
                        "esg_materiality_error",
                        extra={"url": response.url, "error": str(esg_exc)},
                    )
                    esg_materiality = {}

                intelligence["level_2_patterns"] = {
                    "strategic_signals": [to_json_safe(s) for s in level2_signals],
                    "pipeline_intelligence": to_json_safe(pipeline_intelligence),
                    "esg_materiality": to_json_safe(esg_materiality),
                }
            except Exception as e:
                self.stats["errors"] += 1
                self.logger.error(
                    "level2_extraction_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )
                intelligence["level_2_patterns"] = {
                    "strategic_signals": [],
                    "pipeline_intelligence": {},
                    "esg_materiality": {},
                    "error": "Level 2 extraction failed",
                }

            # LEVEL 3 – contextual intelligence
            try:
                self.logger.info("Level 3: Contextual intelligence...")
                level3_ctx = self.extract_level3_context(response, level2_signals)
                intelligence["level_3_contextual"] = {
                    "sentiment_analysis": to_json_safe(level3_ctx.sentiment),
                    "narrative_themes": to_json_safe(level3_ctx.narratives),
                    "qualitative_tilt": {
                        "tilt": getattr(level3_ctx, "qualitativerisktilt", "neutral"),
                        "confidence": getattr(level3_ctx, "qualitativeriskconfidence", 0.0),
                    },
                }
            except Exception as e:
                self.stats["errors"] += 1
                self.logger.error(
                    "level3_extraction_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )
                intelligence["level_3_contextual"] = {
                    "sentiment_analysis": {},
                    "narrative_themes": [],
                    "qualitative_tilt": {"tilt": "unknown", "confidence": 0.0},
                    "error": "Level 3 extraction failed",
                }

            # LEVEL 4 – predictive modeling
            try:
                self.logger.info("Level 4: Predictive modeling...")

                try:
                    clinical_risk = self.generate_clinical_risk_score(
                        pipeline_intelligence or {}
                    ) or {}
                except Exception as cr_exc:
                    self.logger.error(
                        "clinical_risk_error",
                        extra={"url": response.url, "error": str(cr_exc),
                               "traceback": traceback.format_exc()},
                    )
                    clinical_risk = {}

                try:
                    investor_relations = getattr(
                        level1_doc, "investorrelations", {}
                    ) if level1_doc else {}
                    capital_allocation = self.forecast_capital_allocation(
                        investor_relations,
                        level2_signals,
                    ) or {}
                except Exception as ca_exc:
                    self.logger.error(
                        "capital_allocation_error",
                        extra={"url": response.url, "error": str(ca_exc),
                               "traceback": traceback.format_exc()},
                    )
                    capital_allocation = {}

                try:
                    products_innov = getattr(
                        level1_doc, "productsinnovation", {}
                    ) if level1_doc else {}
                    therapeutic_mentions = products_innov.get(
                        "therapeuticareamentions", {}
                    )
                    competitive_pressure = self.calculate_competitive_pressure(
                        therapeutic_mentions
                    ) or {}
                except Exception as cp_exc:
                    self.logger.error(
                        "competitive_pressure_error",
                        extra={"url": response.url, "error": str(cp_exc),
                               "traceback": traceback.format_exc()},
                    )
                    competitive_pressure = {}

                intelligence["level_4_predictive"] = {
                    "clinical_risk": to_json_safe(clinical_risk),
                    "capital_allocation": to_json_safe(capital_allocation),
                    "competitive_pressure": to_json_safe(competitive_pressure),
                }
            except Exception as e:
                self.stats["errors"] += 1
                self.logger.error(
                    "level4_extraction_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )
                intelligence["level_4_predictive"] = {
                    "clinical_risk": {},
                    "capital_allocation": {},
                    "competitive_pressure": {},
                    "error": "Level 4 extraction failed",
                }

            # LEVEL 5 – prescriptive analytics / alpha
            try:
                self.logger.info("Level 5: Prescriptive analytics...")
                sentiment = getattr(level3_ctx, "sentiment", None) if level3_ctx else None
                alpha_signals = self.generate_alpha_signals(
                    sentiment,
                    clinical_risk,
                    capital_allocation,
                    competitive_pressure,
                    level2_signals,
                )
                executive_dashboard = self.generate_executive_dashboard(
                    sentiment,
                    clinical_risk,
                    competitive_pressure,
                    alpha_signals,
                )

                intelligence["level_5_prescriptive"] = {
                    "alpha_signals": to_json_safe(alpha_signals),
                    "executive_dashboard": to_json_safe(executive_dashboard),
                }
            except Exception as e:
                self.stats["errors"] += 1
                self.logger.error(
                    "level5_extraction_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )
                alpha_signals = None
                intelligence["level_5_prescriptive"] = {
                    "alpha_signals": {},
                    "executive_dashboard": {},
                    "error": "Level 5 extraction failed",
                }

            # LEVEL 6 – autonomous learning
            try:
                self.logger.info("Level 6: Autonomous learning...")
                try:
                    strategic = getattr(
                        level1_doc, "strategicpositioning", {}
                    ) if level1_doc else {}
                    taglines = strategic.get("taglines", []) \
                        if isinstance(strategic, dict) else []
                except Exception:
                    taglines = []

                has_taglines = len(taglines) > 0

                try:
                    self.record_extraction_outcome(
                        "extract_strategic_positioning",
                        has_taglines,
                        {"taglines_count": len(taglines)},
                    )
                except Exception as rec_exc:
                    self.logger.warning(
                        "level6_record_outcome_error",
                        extra={"url": response.url, "error": str(rec_exc)},
                    )

                try:
                    self.learn_from_signal_patterns(level2_signals)
                except Exception as learn_exc:
                    self.logger.warning(
                        "level6_learning_error",
                        extra={"url": response.url, "error": str(learn_exc)},
                    )

                intelligence["level_6_adaptive"] = {
                    "learning_state_summary": {
                        "total_methods_tracked": len(
                            self.learning_state.extraction_success_rate
                        ),
                        "adaptive_adjustments": len(
                            self.learning_state.extraction_adjustments
                        ),
                    }
                }
            except Exception as e:
                self.stats["errors"] += 1
                self.logger.error(
                    "level6_extraction_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )
                intelligence["level_6_adaptive"] = {
                    "learning_state_summary": {},
                    "error": "Level 6 extraction failed",
                }

            # Recommendation summary
            try:
                if alpha_signals is None:
                    dummy_alpha = AlphaSignals(
                        recommendation=self.default_recommendation,
                        convictionlevel=self.default_conviction,
                        opportunityscore=0.0,
                        riskscore=0.0,
                        netalphascore=0.0,
                        valuationimpact="NEUTRAL",
                        pricetargetdelta=0.0,
                        investmentdrivers=[],
                        keyrisks=[],
                    )
                    rec_summary = self.make_recommendation_summary(dummy_alpha)
                else:
                    rec_summary = self.make_recommendation_summary(alpha_signals)
            except Exception as e:
                self.logger.error(
                    "recommendation_summary_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )
                rec_summary = {
                    "action": "hold",
                    "conviction": "low",
                    "score": 0.0,
                    "valuation_impact": "NEUTRAL",
                    "price_target_delta": None,
                    "rationale": "Fallback recommendation due to upstream errors.",
                    "horizon": "12M",
                }

            # Final item
            try:
                item: Dict[str, Any] = {
                    "metadata": to_json_safe(intelligence["metadata"]),
                    "level_1_basic": to_json_safe(intelligence["level_1_basic"]),
                    "level_2_patterns": to_json_safe(intelligence["level_2_patterns"]),
                    "level_3_contextual": to_json_safe(intelligence["level_3_contextual"]),
                    "level_4_predictive": to_json_safe(intelligence["level_4_predictive"]),
                    "level_5_prescriptive": to_json_safe(intelligence["level_5_prescriptive"]),
                    "level_6_adaptive": to_json_safe(intelligence["level_6_adaptive"]),
                    "investment_recommendation": rec_summary,
                    "recommendation_summary": to_json_safe(rec_summary),
                    "quality": {
                        "raw_signal_count": len(level2_signals),
                        "extraction_confidence": getattr(
                            getattr(level3_ctx, "sentiment", None),
                            "confidencelevel",
                            0.0,
                        ),
                        "error_count": self.stats["errors"],
                    },
                }

                self.logger.info(
                    f"YIELDING ITEM {json.dumps(item, default=str)[:500]}"
                )
                yield item

                self.logger.info(
                    f"✓ Processed {response.url} | "
                    f"Signals: {len(level2_signals)} | "
                    f"Recommendation: {rec_summary['action'].upper()} "
                    f"({rec_summary['conviction']}, score={rec_summary['score']})"
                )
            except Exception as e:
                self.stats["errors"] += 1
                self.logger.error(
                    "item_build_or_yield_error",
                    extra={"url": response.url, "error": str(e),
                           "traceback": traceback.format_exc()},
                )

        except Exception as e:
            self.stats["errors"] += 1
            self.logger.error(
                "company_intelligence_unhandled_error",
                extra={"url": response.url, "error": str(e),
                       "traceback": traceback.format_exc()},
            )

    # ------------------------------------------------------------------
    # Request-level error handler
    # ------------------------------------------------------------------

    def handle_error(self, failure) -> None:
        """
        Handle request-level failures in a production-safe way.
        """
        try:
            url = getattr(failure.request, "url", "unknown")
        except Exception:
            url = "unknown"

        try:
            err_str = repr(getattr(failure, "value", failure))
        except Exception:
            err_str = "unknown_error"

        self.logger.error(
            "request_failed",
            extra={
                "url": url,
                "error": err_str,
            },
        )
        self.stats["errors"] += 1
