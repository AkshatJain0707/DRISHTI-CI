# Scrapy settings for pharma_scraper project

import os
from datetime import timedelta

# ---------------------------------------------------------------------------
# Core project settings
# ---------------------------------------------------------------------------

BOT_NAME = "pharma_scraper"

SPIDER_MODULES = ["pharma_scraper.spiders"]
NEWSPIDER_MODULE = "pharma_scraper.spiders"

# Make environment‑driven tuning easy
ENV = os.getenv(".venv", "development").lower()

# ---------------------------------------------------------------------------
# Crawl etiquette & concurrency
# ---------------------------------------------------------------------------

# Be nice by default; you can override per‑run via env vars if needed
ROBOTSTXT_OBEY = True

# Global concurrency (Scrapy default is 16)
CONCURRENT_REQUESTS = int(os.getenv("SCRAPY_CONCURRENT_REQUESTS", "8"))

# Per‑domain concurrency
CONCURRENT_REQUESTS_PER_DOMAIN = int(
    os.getenv("SCRAPY_CONCURRENT_REQUESTS_PER_DOMAIN", "2")
)

# Base delay between requests (seconds)
DOWNLOAD_DELAY = float(os.getenv("SCRAPY_DOWNLOAD_DELAY", "1.0"))

# Randomize delay a bit to look less botty
RANDOMIZE_DOWNLOAD_DELAY = True

# Timeout for slow pharma sites (seconds)
DOWNLOAD_TIMEOUT = int(os.getenv("SCRAPY_DOWNLOAD_TIMEOUT", "45"))

# Retries for transient errors
RETRY_ENABLED = True
RETRY_TIMES = int(os.getenv("SCRAPY_RETRY_TIMES", "3"))
RETRY_HTTP_CODES = [500, 502, 503, 504, 522, 524, 408, 429]

# ---------------------------------------------------------------------------
# AutoThrottle (adaptive politeness)
# ---------------------------------------------------------------------------

AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = float(os.getenv("SCRAPY_AUTOTHROTTLE_START_DELAY", "1.0"))
AUTOTHROTTLE_MAX_DELAY = float(os.getenv("SCRAPY_AUTOTHROTTLE_MAX_DELAY", "10.0"))
AUTOTHROTTLE_TARGET_CONCURRENCY = float(
    os.getenv("SCRAPY_AUTOTHROTTLE_TARGET_CONCURRENCY", "1.0")
)
AUTOTHROTTLE_DEBUG = False  # set True only when tuning

# ---------------------------------------------------------------------------
# Cookies, redirects & robots
# ---------------------------------------------------------------------------

COOKIES_ENABLED = False
REDIRECT_ENABLED = True
HTTPERROR_ALLOW_ALL = False

# ---------------------------------------------------------------------------
# User‑Agent & headers
# ---------------------------------------------------------------------------

DEFAULT_REQUEST_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en",
}

USER_AGENT = os.getenv(
    "SCRAPY_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/121.0 Safari/537.36 PharmaStrategicCI/1.0",
)

# ---------------------------------------------------------------------------
# Pipelines & middlewares
# ---------------------------------------------------------------------------

SPIDER_MIDDLEWARES = {
    # "pharma_scraper.middlewares.PharmascraperSpiderMiddleware": 543,
}

DOWNLOADER_MIDDLEWARES = {
    # Playwright handler is inserted below if enabled
    "scrapy.downloadermiddlewares.useragent.UserAgentMiddleware": 400,
    "scrapy.downloadermiddlewares.retry.RetryMiddleware": 550,
    "scrapy.downloadermiddlewares.redirect.RedirectMiddleware": 600,
}

ITEM_PIPELINES = {  "pharma_scraper.pipelines.CIIntelligenceNormalizationPipeline": 300,
    "pharma_scraper.pipelines.StripRecommendationPipeline": 800,
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL = os.getenv("SCRAPY_LOG_LEVEL", "INFO")
LOG_STDOUT = False
LOG_FORMAT = "%(asctime)s [%(name)s] [%(levelname)s] %(message)s"
LOG_DATEFORMAT = "%Y-%m-%d %H:%M:%S"

# Optional file logging
LOG_FILE = os.getenv("SCRAPY_LOG_FILE")  # e.g. "logs/pharma_scraper.log"

# ---------------------------------------------------------------------------
# Cache (for local dev / debugging)
# ---------------------------------------------------------------------------

HTTPCACHE_ENABLED = os.getenv("SCRAPY_HTTP_CACHE", "false").lower() == "true"
HTTPCACHE_EXPIRATION_SECS = int(
    os.getenv("SCRAPY_HTTP_CACHE_EXPIRATION_SECS", str(int(timedelta(hours=1).total_seconds())))
)
HTTPCACHE_DIR = "httpcache"
HTTPCACHE_IGNORE_HTTP_CODES = [500, 502, 503, 504, 522, 524, 408]
HTTPCACHE_STORAGE = "scrapy.extensions.httpcache.FilesystemCacheStorage"

# ---------------------------------------------------------------------------
# Playwright integration (optional)
# ---------------------------------------------------------------------------

USE_PLAYWRIGHT = os.getenv("SCRAPY_USE_PLAYWRIGHT", "true").lower() == "true"

if USE_PLAYWRIGHT:
    DOWNLOAD_HANDLERS = {
        "http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
        "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
    }

    TWISTED_REACTOR = "twisted.internet.asyncioreactor.AsyncioSelectorReactor"

    PLAYWRIGHT_BROWSER_TYPE = os.getenv("SCRAPY_PLAYWRIGHT_BROWSER", "chromium")
    PLAYWRIGHT_LAUNCH_OPTIONS = {
        "headless": os.getenv("SCRAPY_PLAYWRIGHT_HEADLESS", "true").lower() == "true",
        "timeout": int(os.getenv("SCRAPY_PLAYWRIGHT_LAUNCH_TIMEOUT_MS", "60000")),
    }

    PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT = int(
        os.getenv("SCRAPY_PLAYWRIGHT_NAV_TIMEOUT_MS", "45000")
    )

# ---------------------------------------------------------------------------
# Environment‑specific overrides
# ---------------------------------------------------------------------------

if ENV == "production":
    ROBOTSTXT_OBEY = True
    CONCURRENT_REQUESTS = int(os.getenv("SCRAPY_CONCURRENT_REQUESTS", "16"))
    CONCURRENT_REQUESTS_PER_DOMAIN = int(
        os.getenv("SCRAPY_CONCURRENT_REQUESTS_PER_DOMAIN", "4")
    )
    DOWNLOAD_DELAY = float(os.getenv("SCRAPY_DOWNLOAD_DELAY", "0.5"))
elif ENV == "staging":
    CONCURRENT_REQUESTS = 8
    CONCURRENT_REQUESTS_PER_DOMAIN = 2
    DOWNLOAD_DELAY = 1.0
else:  # development
    CONCURRENT_REQUESTS = 4
    CONCURRENT_REQUESTS_PER_DOMAIN = 1
    DOWNLOAD_DELAY = 1.5
    HTTPCACHE_ENABLED = False
