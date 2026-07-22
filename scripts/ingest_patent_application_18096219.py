#!/usr/bin/env python3
"""
Ingest one USPTO patent-application file wrapper into an Open WebUI knowledge base.

WHY THIS SCRIPT EXISTS
----------------------
The freestone patent PDFs are scanned *image-only* documents (no text layer), so they
must be OCR'd. Open WebUI can call Docling to OCR on upload, but it uses Docling's
*synchronous* endpoint, which times out after 120s -- and the big Specifications and
Office Actions take longer than that. Bulk uploads therefore die on the first large file.

This script uses the "Path C" flow, which sidesteps that limit while keeping the
original PDF viewable in Open WebUI (so chat citations click through to the real PDF):

    1. Upload the ORIGINAL PDF with ?process=false      -> PDF is stored, Docling is NOT called
    2. OCR the PDF via Docling's ASYNC API (no 120s cap) -> Markdown text (cached to disk)
    3. Inject that text via /retrieval/process/file      -> Open WebUI embeds OUR text
    4. Add the file to the knowledge base                -> reuses our text, still no Docling

The result: a knowledge base named for the patent, every file embedded with real OCR text,
and every citation linking back to the original PDF.

USAGE
-----
    # 1. Put your Open WebUI API key in the repo-root .env file (already gitignored):
    #        OPENWEBUI_API_KEY=sk-...
    #    (Get one in Open WebUI: Settings -> Account -> API Keys.)

    # 2. Run it -- no other setup needed:
    python ingest_patent_application_18096219.py

Progress is logged to the console AND to scripts/logs/ with a timestamp.
Re-running is safe: OCR results are cached, and files already present in the knowledge
base are skipped.

REQUIREMENTS
------------
    pip install requests
    (python-dotenv is optional; if installed, the .env file is loaded via it)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def _load_env_files() -> None:
    """
    Load KEY=VALUE pairs from a .env file (repo root, or next to this script) into the
    environment so OPENWEBUI_API_KEY et al. are available. Uses python-dotenv when present,
    otherwise a tiny built-in parser. Existing environment variables are never overwritten.
    """
    candidates = [
        Path(__file__).resolve().parent.parent / ".env",  # repo root  (di-solutions-webui/.env)
        Path(__file__).resolve().parent / ".env",          # scripts/.env
    ]
    try:
        from dotenv import load_dotenv

        for path in candidates:
            if path.is_file():
                load_dotenv(path, override=False)
        return
    except ImportError:
        pass

    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_files()


# ─────────────────────────────────────────────────────────────────────────────
# Configuration  (override any of these with an environment variable)
# ─────────────────────────────────────────────────────────────────────────────

OPENWEBUI_URL = os.environ.get("OPENWEBUI_URL", "http://localhost:3000").rstrip("/")
DOCLING_URL = os.environ.get("DOCLING_URL", "http://localhost:5001").rstrip("/")
API_KEY = os.environ.get("OPENWEBUI_API_KEY", "")

# Which application folder to ingest, by default. Relative paths resolve from this script.
DEFAULT_PATENT_DIR = (
    Path(__file__).resolve().parent.parent
    / "freestone"
    / "18096219_DETECTOR_WITH_SYNCHRONOUS_EVENT_DRIVEN_READOUT_OF_PIXELS_FOR"
)

# Where OCR'd Markdown is cached (also reusable by later embedding-comparison scripts).
OCR_CACHE_DIR = Path(__file__).resolve().parent / "ocr_cache"

# Where run logs are written.
LOG_DIR = Path(__file__).resolve().parent / "logs"

# Acronyms to keep upper-cased when prettifying the folder name into a title.
ACRONYMS = {"LIDAR", "ADS", "IDS", "RGB", "USPTO"}

# Timeouts / polling. OCR of a 40-page image Specification can take a few minutes.
OCR_MAX_WAIT_SECONDS = 1800      # give up on a single file's OCR after this long
OCR_POLL_WAIT_SECONDS = 20       # Docling long-polls up to this many seconds per request

# Open WebUI request timeout as (connect, read). The read budget is deliberately generous:
# the FIRST embedding call can take ~90s while Ollama cold-loads bge-m3 into VRAM, and
# embedding a large document produces many chunks.
OPENWEBUI_TIMEOUT = (10, 600)

log = logging.getLogger("ingest")


# ─────────────────────────────────────────────────────────────────────────────
# Setup: logging + a retrying HTTP session
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging() -> Path:
    """Configure console + file logging. Returns the log file path."""
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"ingest_18096219_{datetime.now():%Y%m%d_%H%M%S}.log"

    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    log.addHandler(console)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    log.addHandler(file_handler)

    return log_path


def make_session() -> requests.Session:
    """An HTTP session that auto-retries transient network/5xx errors."""
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {API_KEY}"})
    retry = Retry(
        total=3,
        connect=3,
        backoff_factor=2.0,               # 0s, 2s, 4s, 8s between attempts
        status_forcelist=(502, 503, 504),
        allowed_methods=None,             # retry POSTs too (our calls are idempotent enough)
        raise_on_status=False,
    )
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


HTTP = make_session()


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────

def die(message: str) -> None:
    """Log an error and exit non-zero."""
    log.error(message)
    sys.exit(1)


def knowledge_base_name_from_folder(folder_name: str) -> str:
    """
    Turn '18096219_DETECTOR_WITH_SYNCHRONOUS_...' into
    '18096219 - Detector With Synchronous ...' for a clean, human-readable KB name.
    """
    app_number, *title_words = folder_name.split("_")
    pretty_words = [
        word.upper() if word.upper() in ACRONYMS else word.capitalize()
        for word in title_words
        if word
    ]
    return f"{app_number} - {' '.join(pretty_words)}"


# ─────────────────────────────────────────────────────────────────────────────
# Docling: OCR a PDF via the ASYNC API (not bound by the 120s sync limit)
# ─────────────────────────────────────────────────────────────────────────────

def ocr_pdf_to_markdown(pdf_path: Path, cache_path: Path) -> str:
    """
    OCR a single PDF into Markdown using Docling's async endpoint, with on-disk caching.
    Returns the Markdown text (may be empty string if Docling extracted nothing).
    """
    if cache_path.exists():
        markdown = cache_path.read_text(encoding="utf-8")
        log.info("    OCR   : loaded from cache (%s chars)", f"{len(markdown):,}")
        return markdown

    # 1. Submit the async conversion job.
    log.info("    OCR   : submitting to Docling (async)...")
    with pdf_path.open("rb") as f:
        submit = requests.post(
            f"{DOCLING_URL}/v1/convert/file/async",
            files={"files": (pdf_path.name, f, "application/pdf")},
            timeout=(10, 60),
        )
    submit.raise_for_status()
    task_id = submit.json()["task_id"]
    log.info("    OCR   : task %s accepted, polling...", task_id[:8])

    # 2. Poll until the job succeeds or fails (or we hit OCR_MAX_WAIT_SECONDS).
    started = time.monotonic()
    last_status = None
    while True:
        poll = requests.get(
            f"{DOCLING_URL}/v1/status/poll/{task_id}",
            params={"wait": OCR_POLL_WAIT_SECONDS},
            timeout=(10, OCR_POLL_WAIT_SECONDS + 15),
        )
        poll.raise_for_status()
        status = poll.json().get("task_status")
        elapsed = int(time.monotonic() - started)

        if status != last_status:
            log.info("    OCR   : status=%s (%ds)", status, elapsed)
            last_status = status
        else:
            log.info("    OCR   : still %s (%ds)", status, elapsed)

        if status == "success":
            break
        if status == "failure":
            raise RuntimeError(f"Docling reported failure for {pdf_path.name}")
        if elapsed > OCR_MAX_WAIT_SECONDS:
            raise TimeoutError(f"OCR exceeded {OCR_MAX_WAIT_SECONDS}s for {pdf_path.name}")

    # 3. Fetch the result and cache the Markdown.
    result = requests.get(f"{DOCLING_URL}/v1/result/{task_id}", timeout=(10, 120))
    result.raise_for_status()
    markdown = (result.json().get("document") or {}).get("md_content") or ""

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(markdown, encoding="utf-8")
    log.info("    OCR   : done (%s chars) -> cached", f"{len(markdown):,}")
    return markdown


# ─────────────────────────────────────────────────────────────────────────────
# Open WebUI: knowledge base + Path C upload/inject/link
# ─────────────────────────────────────────────────────────────────────────────

def get_or_create_knowledge_base(name: str, description: str) -> tuple[str, set[str]]:
    """
    Return (knowledge_base_id, set_of_existing_filenames).
    Reuses a KB with the same name if it already exists, so re-runs don't duplicate it.
    """
    log.info("Looking up knowledge base: %r", name)
    resp = HTTP.get(f"{OPENWEBUI_URL}/api/v1/knowledge/", timeout=OPENWEBUI_TIMEOUT)
    resp.raise_for_status()
    payload = resp.json()
    existing = payload if isinstance(payload, list) else payload.get("items", payload.get("data", []))

    for kb in existing:
        if isinstance(kb, dict) and kb.get("name") == name:
            filenames = {
                (f.get("meta") or {}).get("name") or f.get("filename")
                for f in (kb.get("files") or [])
            }
            filenames = {n for n in filenames if n}
            log.info("Reusing existing KB (id=%s, %d file(s) already ingested)", kb["id"], len(filenames))
            return kb["id"], filenames

    log.info("Not found -- creating it (first embedding call may take ~90s while bge-m3 loads)...")
    resp = HTTP.post(
        f"{OPENWEBUI_URL}/api/v1/knowledge/create",
        json={"name": name, "description": description},
        timeout=OPENWEBUI_TIMEOUT,
    )
    resp.raise_for_status()
    kb_id = resp.json()["id"]
    log.info("Created knowledge base (id=%s)", kb_id)
    return kb_id, set()


def upload_pdf_without_processing(pdf_path: Path) -> str:
    """Upload the original PDF but tell Open WebUI NOT to extract it (process=false)."""
    with pdf_path.open("rb") as f:
        resp = HTTP.post(
            f"{OPENWEBUI_URL}/api/v1/files/",
            params={"process": "false"},
            files={"file": (pdf_path.name, f, "application/pdf")},
            timeout=OPENWEBUI_TIMEOUT,
        )
    resp.raise_for_status()
    return resp.json()["id"]


def inject_text_content(file_id: str, markdown: str) -> None:
    """Give Open WebUI our OCR'd text to embed (bypasses its own Docling call)."""
    resp = HTTP.post(
        f"{OPENWEBUI_URL}/api/v1/retrieval/process/file",
        json={"file_id": file_id, "content": markdown},
        timeout=OPENWEBUI_TIMEOUT,
    )
    resp.raise_for_status()


def add_file_to_knowledge_base(kb_id: str, file_id: str) -> None:
    """Link the file to the KB; Open WebUI reuses the text we injected (no re-OCR)."""
    resp = HTTP.post(
        f"{OPENWEBUI_URL}/api/v1/knowledge/{kb_id}/file/add",
        json={"file_id": file_id},
        timeout=OPENWEBUI_TIMEOUT,
    )
    resp.raise_for_status()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a patent application folder into Open WebUI.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_PATENT_DIR,
        help="Path to the patent application folder to ingest.",
    )
    args = parser.parse_args()

    log_path = setup_logging()
    patent_dir: Path = args.dir.resolve()

    # Preflight checks with friendly messages.
    if not API_KEY:
        die("OPENWEBUI_API_KEY is not set. Add it to the repo-root .env "
            "(OPENWEBUI_API_KEY=sk-...), from Open WebUI: Settings -> Account -> API Keys.")
    if not patent_dir.is_dir():
        die(f"Patent folder not found: {patent_dir}")

    pdf_files = sorted(patent_dir.glob("*.pdf"))
    if not pdf_files:
        die(f"No PDF files found in {patent_dir}")

    kb_name = knowledge_base_name_from_folder(patent_dir.name)
    cache_subdir = OCR_CACHE_DIR / patent_dir.name

    log.info("=" * 74)
    log.info("Ingesting patent application into Open WebUI")
    log.info("  Source folder : %s", patent_dir)
    log.info("  Knowledge base: %s", kb_name)
    log.info("  Files         : %d PDF(s)", len(pdf_files))
    log.info("  Open WebUI    : %s", OPENWEBUI_URL)
    log.info("  Docling       : %s", DOCLING_URL)
    log.info("  Log file      : %s", log_path)
    log.info("=" * 74)

    kb_id, already_ingested = get_or_create_knowledge_base(
        kb_name,
        description=f"USPTO file wrapper for application {patent_dir.name.split('_')[0]}. "
                    f"Ingested from {patent_dir.name}.",
    )

    ingested, skipped, failed = 0, 0, 0
    run_started = time.monotonic()

    for index, pdf_path in enumerate(pdf_files, start=1):
        size_kb = pdf_path.stat().st_size / 1024
        log.info("-" * 74)
        log.info("[%d/%d] %s (%.0f KB)", index, len(pdf_files), pdf_path.name, size_kb)

        if pdf_path.name in already_ingested:
            log.info("    SKIP  : already in knowledge base")
            skipped += 1
            continue

        file_started = time.monotonic()
        try:
            # Step 2 (OCR) first, so a failure here costs no Open WebUI state.
            markdown = ocr_pdf_to_markdown(pdf_path, cache_subdir / f"{pdf_path.stem}.md")
            if not markdown.strip():
                log.warning("    OCR   : produced NO text (graphic-only page?) -- ingesting anyway")

            # Step 1: store the original PDF (no Docling call).
            log.info("    UPLOAD: storing original PDF (process=false)...")
            file_id = upload_pdf_without_processing(pdf_path)
            log.info("    UPLOAD: stored (file_id=%s)", file_id[:8])

            # Step 3: embed our OCR text.
            log.info("    EMBED : injecting %s chars of OCR text into vector DB...", f"{len(markdown):,}")
            inject_text_content(file_id, markdown)
            log.info("    EMBED : done")

            # Step 4: link into the knowledge base (reuses our text).
            log.info("    LINK  : adding file to knowledge base...")
            add_file_to_knowledge_base(kb_id, file_id)
            log.info("    LINK  : done  (file total %.0fs)", time.monotonic() - file_started)
            ingested += 1

        except Exception as exc:  # keep going; one bad file shouldn't stop the run
            log.error("    FAILED: %s", exc)
            failed += 1

    log.info("=" * 74)
    log.info("Done in %.0fs.  Ingested: %d   Skipped: %d   Failed: %d",
             time.monotonic() - run_started, ingested, skipped, failed)
    log.info("Knowledge base %r is ready to test in Open WebUI.", kb_name)
    log.info("Full log saved to: %s", log_path)
    log.info("=" * 74)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
