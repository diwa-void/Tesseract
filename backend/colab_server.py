"""
TESSERACT backend: single-file version for Google Colab.

Paste this whole file into ONE cell on a T4 runtime and run it (or `%run colab_server.py`).

What it does:
  1. Installs any missing packages (including num2words, which SmolVLM2 needs)
  2. Loads HuggingFaceTB/SmolVLM2-2.2B-Instruct for images, and a text model for
     plain questions (TESSERACT_TEXT_MODEL, empty string reuses the vision model)
  3. Starts FastAPI in a background thread
  4. Opens a Cloudflare quick tunnel and prints the public URL
  5. Returns, so the cell finishes while the server keeps serving

Re-running the cell is safe: an existing server on the port is reused instead of
loading a second copy of the model into VRAM.

Optional environment knobs (set before running the cell):
  TESSERACT_TOKEN       shared secret. When set, /chat and /search require the
                        X-TESSERACT-Token header (the app has a matching field)
  TESSERACT_TEXT_MODEL  text model id, default Qwen/Qwen2.5-3B-Instruct.
                        Set to "" to answer text with the vision model instead
  TESSERACT_EMBED_MODEL sentence-embedding model used to index attached
                        documents, default sentence-transformers/all-MiniLM-L6-v2.
                        Set to "" to rank documents by keywords only
  TESSERACT_FAKE_MODEL  =1 skips the GPU and returns canned text (UI testing)
  TESSERACT_SKIP_LOAD   =1 imports the app without loading models or starting it
  PORT                  default 8000
"""

import importlib.util
import os
import subprocess
import sys


def _load_env_file(path: str) -> None:
    """Read KEY=VALUE pairs from a dotenv file without overriding real env vars.

    `neon deploy` writes .env.local at the repository root; loading it here means
    the Colab cell and a local run both pick up the same service credentials.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip().strip('"').strip("'")


# The unit tests stay offline and hermetic, so they skip the file.
if os.environ.get("TESSERACT_SKIP_LOAD") != "1":
    _load_env_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env.local"))

# ----------------------------------------------------------------------------
# 1. Dependencies (only installs what is missing)
# ----------------------------------------------------------------------------
_REQUIRED = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "pydantic": "pydantic",
    "PIL": "pillow",
    "accelerate": "accelerate",
    "num2words": "num2words",
    "transformers": "transformers>=4.50.0",
}

# SmolVLM2's image turn depends on the processor's tiling matching the model's
# placeholder count exactly. Later transformers releases changed that and the
# image path dies with a reshape error, so install the build it was written
# against instead of accepting whatever pip resolves.
_PINS = {"transformers": "4.50.3"}


def _installed(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return ""


def _dependency_plan() -> list:
    plan = []
    for module, spec in _REQUIRED.items():
        base = spec.split(">=")[0].split("==")[0].strip()
        pin = _PINS.get(base)
        if importlib.util.find_spec(module) is None:
            plan.append(f"{base}=={pin}" if pin else spec)
        elif pin and _installed(base) != pin:
            plan.append(f"{base}=={pin}")
    return plan


_installs = _dependency_plan()
_NEEDS_DEPS = os.environ.get("TESSERACT_SKIP_LOAD") != "1" and os.environ.get("TESSERACT_FAKE_MODEL") != "1"

# The Postgres driver is only installed when a database is actually configured.
_DB_URL_ENV = (
    os.environ.get("TESSERACT_DATABASE_URL", "").strip()
    or os.environ.get("DATABASE_URL", "").strip()
)
if _DB_URL_ENV and os.environ.get("TESSERACT_SKIP_LOAD") != "1":
    if importlib.util.find_spec("psycopg") is None:
        print("Installing packages: psycopg[binary]", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "psycopg[binary]"], check=True)

# Same rule for the S3 client the object-storage routes use.
if (
    os.environ.get("AWS_ENDPOINT_URL_S3", "").strip()
    and os.environ.get("TESSERACT_SKIP_LOAD") != "1"
    and importlib.util.find_spec("boto3") is None
):
    print("Installing packages: boto3", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "boto3"], check=True)
if _installs and _NEEDS_DEPS:
    print("Installing packages:", " ".join(_installs), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_installs], check=True)
    if "transformers" in sys.modules:
        print(
            "transformers was replaced in this running kernel. Restart the session, "
            "then run this cell again so the pinned build is the one that loads.",
            flush=True,
        )

# ----------------------------------------------------------------------------
# 2. Imports (stdlib + web layer only; torch is imported when a model loads)
# ----------------------------------------------------------------------------
import base64
import gzip
import hashlib
import hmac
import html as html_lib
import io
import json
import re
import secrets
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Iterator, List, Optional

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

# ----------------------------------------------------------------------------
# 3. Config
# ----------------------------------------------------------------------------
MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
TEXT_MODEL_ID = os.environ.get("TESSERACT_TEXT_MODEL", "Qwen/Qwen2.5-3B-Instruct").strip()
FAKE_MODEL = os.environ.get("TESSERACT_FAKE_MODEL") == "1"
TOKEN = os.environ.get("TESSERACT_TOKEN", "").strip()
PORT = int(os.environ.get("PORT", "8000"))

MAX_CONTEXT_CHARS = 7000       # oldest turns are dropped past this
MAX_MESSAGE_CHARS = 4000       # per-message guard against a giant paste
SEARCH_RESULTS = 4
SEARCH_TTL_SEC = 600

# Document retrieval. The app sends a document's chunks here once, keeps the
# vectors itself, and embeds each question on the way in.
EMBED_MODEL_ID = os.environ.get(
    "TESSERACT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
EMBED_MAX_TEXTS = 64           # per request (the frontend sends 48)
EMBED_MAX_CHARS = 4000         # per text
EMBED_MAX_TOTAL = 64000        # per request, roughly one batch of chunks

# Chat history in Postgres, optional. When a connection string is set the app
# keeps its threads in the database as well as in the browser, so a cleared
# cache or a second device still finds them. Unset: browser storage only.
DATABASE_URL = (
    os.environ.get("TESSERACT_DATABASE_URL", "").strip()
    or os.environ.get("DATABASE_URL", "").strip()
)
HISTORY_TABLE = "chat_sessions"
HISTORY_MAX_SESSIONS = 200             # one save is a full rewrite of the list
HISTORY_MAX_BYTES = 4 * 1024 * 1024    # per save request, after JSON encoding
HISTORY_TIMEOUT_SEC = 10               # connect timeout; Colab networks are slow

# Accounts: a user ID and password stored in the same database. A sign-in
# returns an opaque bearer token; only its SHA-256 hash is stored, so tokens in
# a database dump cannot be replayed. Chats belong to the account that saved
# them, and each token expires on its own.
ACCOUNT_TABLE = "accounts"
ACCOUNT_TOKEN_TABLE = "account_tokens"
ACCOUNT_HISTORY_TABLE = "account_sessions"
ACCOUNT_USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{3,32}$")
ACCOUNT_PASSWORD_MIN = 8
ACCOUNT_PASSWORD_MAX = 200
ACCOUNT_TOKEN_DAYS = 30
ACCOUNT_FAIL_LIMIT = 8          # wrong passwords per user ID ...
ACCOUNT_FAIL_WINDOW = 300       # ... inside this many seconds
PBKDF2_ITERATIONS = 240_000

# The other Neon services, all optional and all server-side: their tokens must
# never reach the browser, so the routes below are the only way the app uses
# them. Missing values simply turn a feature off.
S3_ENDPOINT = os.environ.get("AWS_ENDPOINT_URL_S3", "").strip()
S3_REGION = os.environ.get("AWS_REGION", "").strip() or "us-east-1"
S3_KEY = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
S3_SECRET = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
S3_BUCKET = os.environ.get("TESSERACT_BUCKET", "uploads").strip() or "uploads"
STORAGE_READY = bool(S3_ENDPOINT and S3_KEY and S3_SECRET)

AI_GATEWAY_URL = os.environ.get("NEON_AI_GATEWAY_BASE_URL", "").strip().rstrip("/")
AI_GATEWAY_TOKEN = os.environ.get("NEON_AI_GATEWAY_TOKEN", "").strip()
AI_GATEWAY_READY = bool(AI_GATEWAY_URL and AI_GATEWAY_TOKEN)

AUTH_BASE_URL = os.environ.get("NEON_AUTH_BASE_URL", "").strip().rstrip("/")
AUTH_JWKS_URL = os.environ.get("NEON_AUTH_JWKS_URL", "").strip()

REALTIME_URL = os.environ.get("NEON_REALTIME_URL", "").strip()
REALTIME_READY = bool(REALTIME_URL and os.environ.get("NEON_REALTIME_SECRET", "").strip())

FUNCTION_SUFFIX = os.environ.get("NEON_FUNCTION_HOST_SUFFIX", "").strip().lstrip(".")
BRANCH_ID = os.environ.get("NEON_BRANCH_ID", "").strip()


STORAGE_MAX_BYTES = 25 * 1024 * 1024   # per upload


def _s3():
    import boto3  # imported lazily: only the storage routes need it

    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_KEY,
        aws_secret_access_key=S3_SECRET,
        region_name=S3_REGION,
    )


def function_url(slug: str) -> str:
    """Public URL of a deployed Neon Function on this branch."""
    if not (FUNCTION_SUFFIX and BRANCH_ID):
        return ""
    return f"https://{BRANCH_ID}-{slug}.{FUNCTION_SUFFIX}/"

SYSTEM_PROMPT = (
    "You are TESSERACT, a helpful, accurate assistant. "
    "Answer in clear, connected prose paragraphs, the way a knowledgeable person would speak. "
    "Open with a direct answer, then add only the detail that helps. "
    "Use bullet points only when the user asks for a list, steps, or options. "
    "Never restate the question, never pad the answer, and never say you are an AI. "
    "Two to five sentences is usually enough. "
    "If web search results are provided, use them and mention the source numbers you relied on."
)

app = FastAPI(title="TESSERACT SmolVLM2 Backend", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------------
# 4. Schemas
# ----------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    app_name: str = "default"
    model: Optional[str] = "auto"
    messages: List[ChatMessage]
    image_base64: Optional[str] = None
    image_name: Optional[str] = None
    max_new_tokens: int = Field(default=384, ge=32, le=1024)
    stream: bool = False
    search: Optional[bool] = None   # None = decide automatically


class ChatResponse(BaseModel):
    reply: str
    model: str
    latency_sec: float
    sources: List["SearchResult"] = Field(default_factory=list)


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    domain: str


class SearchResponse(BaseModel):
    query: str
    provider: str
    results: List[SearchResult]


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=EMBED_MAX_TEXTS)


class EmbedResponse(BaseModel):
    model: str
    dim: int
    vectors: List[List[float]]


def require_token(x_tesseract_token: str = Header(default="")) -> None:
    if TOKEN and not secrets.compare_digest(x_tesseract_token, TOKEN):
        raise HTTPException(status_code=401, detail="Missing or invalid access token")


# ----------------------------------------------------------------------------
# 5. Helpers: text, images, prompt building
# ----------------------------------------------------------------------------
def decode_image(image_base64: Optional[str]):
    if not image_base64:
        return None
    from PIL import Image

    raw = re.sub(r"^data:image/[^;]+;base64,", "", image_base64.strip())
    try:
        img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}")
    img.thumbnail((1024, 1024))
    return img


def _clean_messages(messages: List[ChatMessage]) -> List[dict]:
    cleaned = []
    for m in messages:
        role = (m.role or "").strip().lower()
        content = (m.content or "").strip()
        if not content or role not in ("user", "assistant"):
            continue
        cleaned.append({"role": role, "content": content[:MAX_MESSAGE_CHARS]})
    return cleaned


def budget_messages(messages: List[dict], max_chars: int = MAX_CONTEXT_CHARS) -> List[dict]:
    """Keep the newest turns that fit, always keeping the final user message."""
    if not messages:
        return []
    kept: List[dict] = []
    used = 0
    for msg in reversed(messages):
        cost = len(msg["content"]) + 16
        if kept and used + cost > max_chars:
            break
        kept.append(msg)
        used += cost
    return list(reversed(kept))


def build_chat_messages(messages: List[ChatMessage], image) -> List[dict]:
    """OpenAI-style message list with the image on the newest user turn."""
    cleaned = budget_messages(_clean_messages(messages))
    if not cleaned:
        cleaned = [{"role": "user", "content": "Describe this image." if image else "Hello."}]

    payload: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    last_user = max((i for i, m in enumerate(cleaned) if m["role"] == "user"), default=-1)

    for idx, msg in enumerate(cleaned):
        if idx == last_user and image is not None:
            payload.append({
                "role": "user",
                "content": [{"type": "image", "image": image},
                            {"type": "text", "text": msg["content"]}],
            })
        else:
            payload.append({"role": msg["role"], "content": msg["content"]})
    return payload


def plain_messages(payload: List[dict]) -> List[dict]:
    """Collapse the vision payload into plain text turns for a text-only model."""
    out = []
    for msg in payload:
        content = msg["content"]
        if isinstance(content, list):
            text = " ".join(b.get("text", "") for b in content if b.get("type") == "text")
            out.append({"role": msg["role"], "content": text.strip()})
        else:
            out.append({"role": msg["role"], "content": content})
    return out


# ----------------------------------------------------------------------------
# 6. Search (keyless; first provider with results wins)
# ----------------------------------------------------------------------------
SEARCH_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
# Wikimedia rejects browser-shaped UAs (HTTP 429) and asks for a descriptive one.
WIKI_UA = "TESSERACT/3.0 (self-hosted chat backend) python-urllib"
_ANCHOR = re.compile(r"<a\b[^>]*>(.*?)</a>", re.S | re.I)
_HREF = re.compile(r"href=[\"']([^\"']+)[\"']", re.I)
_SNIPPET = re.compile(
    r"<(a|td|div)\b[^>]*class=[\"'][^\"']*(?:result__snippet|result-snippet)[^\"']*[\"'][^>]*>(.*?)</\1>",
    re.S | re.I,
)
_SEARCH_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def _strip_tags(fragment: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _unwrap_ddg_link(href: str) -> str:
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = urllib.parse.parse_qs(parsed.query).get("uddg")
        if target:
            return urllib.parse.unquote(target[0])
    return href


def _fetch(url: str, data: Optional[bytes] = None, accept: str = "text/html", ua: str = SEARCH_UA) -> str:
    request = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": ua, "Accept-Language": "en-US,en;q=0.9", "Accept": accept},
    )
    with urllib.request.urlopen(request, timeout=12) as response:
        body = response.read()
        if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
            body = gzip.decompress(body)
        return body.decode("utf-8", "replace")


def _parse_anchors(page: str, class_name: str, limit: int) -> List[SearchResult]:
    snippets = [_strip_tags(m.group(2)) for m in _SNIPPET.finditer(page)]
    pattern = re.compile(r"class=[\"'][^\"']*\b%s\b" % re.escape(class_name), re.I)
    results: List[SearchResult] = []
    for match in _ANCHOR.finditer(page):
        tag, inner = match.group(0), match.group(1)
        if not pattern.search(tag):
            continue
        href = _HREF.search(tag)
        if not href:
            continue
        url = _unwrap_ddg_link(href.group(1))
        if not url.startswith("http"):
            continue
        domain = urllib.parse.urlparse(url).netloc.replace("www.", "")
        index = len(results)
        results.append(SearchResult(
            title=(_strip_tags(inner) or domain or url)[:160],
            url=url,
            snippet=(snippets[index] if index < len(snippets) else "")[:500],
            domain=domain,
        ))
        if len(results) >= limit:
            break
    return results


def _search_ddg_html(query: str, limit: int) -> List[SearchResult]:
    body = urllib.parse.urlencode({"q": query, "kl": "us-en"}).encode()
    return _parse_anchors(_fetch("https://html.duckduckgo.com/html/", data=body), "result__a", limit)


def _search_ddg_lite(query: str, limit: int) -> List[SearchResult]:
    page = _fetch("https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": query}))
    return _parse_anchors(page, "result-link", limit)


def _search_wikipedia(query: str, limit: int) -> List[SearchResult]:
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": limit, "srprop": "snippet", "format": "json", "utf8": 1,
    })
    payload = json.loads(_fetch(url, accept="application/json", ua=WIKI_UA))
    results: List[SearchResult] = []
    for item in payload.get("query", {}).get("search", []):
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        results.append(SearchResult(
            title=title[:160],
            url="https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            snippet=_strip_tags(str(item.get("snippet", "")))[:500],
            domain="en.wikipedia.org",
        ))
    return results


_BING_TEXT = re.compile(r"<p[^>]*>(.*?)</p>", re.S | re.I)
_BING_LINK = re.compile(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S | re.I)


def _unwrap_bing_link(href: str) -> str:
    """Bing wraps every result in /ck/a?...&u=a1<base64url of the real URL>."""
    href = html_lib.unescape(href)
    if "bing.com/ck/a" not in href:
        return href
    token = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("u", [""])[0]
    if token.startswith("a1"):
        token = token[2:]
    try:
        padded = token + "=" * (-len(token) % 4)
        return base64.urlsafe_b64decode(padded).decode("utf-8", "replace")
    except Exception:
        return ""


def _bing_blocks(page: str) -> List[str]:
    return [chunk[:8000] for chunk in re.split(r'<li class="b_algo"', page, flags=re.I)[1:]]


def _parse_bing(page: str, limit: int) -> List[SearchResult]:
    results: List[SearchResult] = []
    for block in _bing_blocks(page):
        link = _BING_LINK.search(block)
        if not link:
            continue
        url = _unwrap_bing_link(link.group(1))
        if not url.startswith("http"):
            continue
        snippet = ""
        for para in _BING_TEXT.finditer(block):
            snippet = _strip_tags(para.group(1))
            if snippet:
                break
        domain = urllib.parse.urlparse(url).netloc.replace("www.", "")
        results.append(SearchResult(
            title=(_strip_tags(link.group(2)) or domain or url)[:160],
            url=url,
            snippet=snippet[:500],
            domain=domain,
        ))
        if len(results) >= limit:
            break
    return results


def _search_bing(query: str, limit: int) -> List[SearchResult]:
    url = "https://www.bing.com/search?" + urllib.parse.urlencode({
        "q": query, "count": max(10, limit), "setlang": "en", "mkt": "en-US", "cc": "US",
    })
    return _parse_bing(_fetch(url), limit)


def _parse_stackexchange(payload: dict, limit: int) -> List[SearchResult]:
    results: List[SearchResult] = []
    for item in payload.get("items", []):
        title = _strip_tags(str(item.get("title", ""))).strip()
        link = str(item.get("link", "")).strip()
        if not title or not link.startswith("http"):
            continue
        meta = ["Stack Overflow"]
        score = item.get("score")
        if isinstance(score, int):
            meta.append(f"{score} votes")
        tags = [str(t) for t in item.get("tags", [])][:3]
        if tags:
            meta.append(", ".join(tags))
        results.append(SearchResult(
            title=title[:160],
            url=link,
            snippet=" · ".join(meta)[:500],
            domain=urllib.parse.urlparse(link).netloc.replace("www.", ""),
        ))
        if len(results) >= limit:
            break
    return results


def _search_stackexchange(query: str, limit: int) -> List[SearchResult]:
    url = "https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode({
        "order": "desc", "sort": "relevance", "q": query,
        "site": "stackoverflow", "pagesize": limit,
    })
    return _parse_stackexchange(json.loads(_fetch(url, accept="application/json", ua=WIKI_UA)), limit)


_WORD = re.compile(r"[a-z0-9]{3,}")
# Function words only: the gate has to keep enough of the query to notice that a
# result is unrelated, so content words stay in.
_REL_STOPWORDS = frozenset(
    """the and for with that this from are was were you your have has had not but can could
    would should what which when where who how why does did into about than then there their
    them they his her she him its our out all any one two use using used please tell give
    show make get let also just like more most some such only over under between each other
    these those been being will shall may might must""".split()
)


def _query_terms(query: str) -> set:
    return {w for w in _WORD.findall((query or "").lower()) if w not in _REL_STOPWORDS}


def _relevance_hits(result: SearchResult, terms) -> int:
    """How many of the query's content words appear in one result."""
    if not terms:
        return 0
    haystack = f"{result.title} {result.snippet} {result.url}".lower()
    return sum(1 for term in terms if term in haystack)


def only_relevant(results: List[SearchResult], query: str, keep_ratio: float = 0.5) -> List[SearchResult]:
    """Drop results that share almost nothing with the query.

    Keyless engines sometimes answer a query with a trending page instead of
    real results, especially from datacenter IPs. Passing those through makes
    the model cite irrelevant sources, so a provider that cannot produce
    matching results is reported as a failure and the next one is tried.
    """
    rows = list(results or [])
    terms = _query_terms(query)
    if not terms or not rows:
        return rows
    need = max(1, int(len(terms) * keep_ratio + 0.5))
    return [row for row in rows if _relevance_hits(row, terms) >= need]


def rank_by_relevance(results: List[SearchResult], query: str) -> List[SearchResult]:
    """Best first, for the fallback when no provider clears the gate."""
    rows = list(results or [])
    terms = _query_terms(query)
    if not terms:
        return rows
    order = sorted(enumerate(rows), key=lambda pair: (-_relevance_hits(pair[1], terms), pair[0]))
    return [row for _, row in order]


SEARCH_PROVIDERS = (
    ("duckduckgo-html", _search_ddg_html),
    ("duckduckgo-lite", _search_ddg_lite),
    ("stackoverflow", _search_stackexchange),
    ("bing", _search_bing),
    ("wikipedia", _search_wikipedia),
)

_SKIP_OPENING = re.compile(r"^\s*(hi|hey|hello|thanks|thank you|ok|okay|yes|no|sure|cool)\b", re.I)
_TIME_SENSITIVE = re.compile(
    r"\b(latest|current|currently|today|tonight|now|news|price|cost|release|released|"
    r"version|update|weather|score|stock|who is|what is|when is|how much|compare|"
    r"best|2024|2025|2026|trending|election|rate)\b",
    re.I,
)


def should_search(text: str) -> bool:
    """Cheap rule for 'does this question need the live web?'."""
    t = (text or "").strip()
    if len(t) < 12 or "```" in t:
        return False
    if _SKIP_OPENING.match(t):
        return False
    if _TIME_SENSITIVE.search(t):
        return True
    return t.endswith("?")


def web_search(query: str, limit: int = SEARCH_RESULTS) -> tuple[str, List[SearchResult]]:
    query = (query or "").strip()
    if len(query) < 2:
        raise HTTPException(status_code=400, detail="Search query is too short")
    limit = max(1, min(int(limit), 8))

    key = f"{query.lower()}::{limit}"
    now = time.time()
    with _CACHE_LOCK:
        hit = _SEARCH_CACHE.get(key)
        if hit and now - hit[0] < SEARCH_TTL_SEC:
            return hit[1], hit[2]

    failures = []
    terms = _query_terms(query)
    best_unfiltered: Optional[tuple] = None
    best_score = -1
    for name, provider in SEARCH_PROVIDERS:
        try:
            results = provider(query, limit)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}")
            continue
        if not results:
            failures.append(f"{name}: no results")
            continue
        relevant = only_relevant(results, query)
        if relevant:
            with _CACHE_LOCK:
                _SEARCH_CACHE[key] = (now, name, relevant)
            return name, relevant
        # A trending page or unrelated filler: a later provider may answer, but
        # remember the closest set so a weak answer can still cite something.
        failures.append(f"{name}: {len(results)} unrelated")
        score = sum(_relevance_hits(result, terms) for result in results)
        if best_unfiltered is None or score > best_score:
            best_unfiltered = (name, rank_by_relevance(results, query))
            best_score = score

    if best_unfiltered is not None:
        # Nothing passed the gate, but returning no sources at all is worse than
        # returning the closest matches: the answer can still cite and the user
        # can see where they came from.
        name, ranked = best_unfiltered
        print(
            f"Search: nothing passed the relevance gate, falling back to unfiltered {name} results",
            flush=True,
        )
        with _CACHE_LOCK:
            _SEARCH_CACHE[key] = (now, name, ranked)
        return name, ranked

    raise HTTPException(status_code=502, detail="Search unavailable (" + "; ".join(failures) + ")")


def ground_with_sources(prompt: str, sources: List[SearchResult]) -> str:
    block = "\n\n".join(
        f"[{i + 1}] {s.title} ({s.domain or s.url})\n{s.snippet or '(no excerpt)'}\n{s.url}"
        for i, s in enumerate(sources)
    )
    return (
        f"{prompt}\n\n--- Web search results ---\n{block}\n--- end of results ---\n"
        "Use these if they help, and cite them as [1], [2] and so on."
    )


# ----------------------------------------------------------------------------
# 7. Models: loaded once, lazily, one answer at a time
# ----------------------------------------------------------------------------


class _Stopped(Exception):
    """Raised when the client asked the running answer to stop."""


class _FakeEngine:
    """No-GPU stand-in so the UI can be exercised end to end."""

    def __init__(self):
        self.vision_name = "fake-vision"
        self.text_name = "fake-text"

    def reply(self, payload: List[dict], image, max_new_tokens: int) -> Iterator[str]:
        last = ""
        for msg in reversed(payload):
            if msg["role"] == "user":
                content = msg["content"]
                if isinstance(content, list):
                    last = " ".join(b.get("text", "") for b in content if b.get("type") == "text")
                else:
                    last = content
                break
        words = (
            "This is a test answer from the TESSERACT backend. "
            "It confirms that streaming, the source chips below, and the connection all work. "
            f"You asked: {last[:120]}"
        ).split(" ")
        for word in words:
            time.sleep(0.01)
            yield word + " "

    def abort(self) -> None:
        """Nothing to stop: the fake engine has no model thread."""


class _Engine:
    def __init__(self):
        self.processor = None
        self.vlm = None
        self.text_tokenizer = None
        self.text_model = None
        self.device = "cpu"
        self.dtype = None
        self.vision_name = MODEL_ID
        self.text_name = TEXT_MODEL_ID or MODEL_ID
        self._load_lock = threading.Lock()
        # Held from the start of an answer until its model thread has ended, so
        # two answers can never decode on the same model at once.
        self._busy = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._streamer_obj = None

    def _pick_device(self):
        import torch

        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            self.device = "cuda"
            self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32
            print("WARNING: no GPU found. Runtime > Change runtime type > T4 GPU.")

    def load_vision(self):
        with self._load_lock:
            if self.vlm is not None:
                return
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self._pick_device()
            print(f"Loading {MODEL_ID} on {self.device} ({self.dtype})...")
            self.processor = AutoProcessor.from_pretrained(MODEL_ID)
            self.vlm = AutoModelForImageTextToText.from_pretrained(
                MODEL_ID, torch_dtype=self.dtype
            ).to(self.device)
            self.vlm.eval()
            print("SmolVLM2 ready.")

    def load_text(self):
        with self._load_lock:
            if self.text_model is not None or not TEXT_MODEL_ID:
                return
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self._pick_device()
                print(f"Loading {TEXT_MODEL_ID} on {self.device} ({self.dtype})...")
                self.text_tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
                self.text_model = AutoModelForCausalLM.from_pretrained(
                    TEXT_MODEL_ID, torch_dtype=self.dtype
                ).to(self.device)
                self.text_model.eval()
                print(f"{TEXT_MODEL_ID} ready.")
            except Exception as exc:
                # Vision model still answers text if the second model fails to fit.
                print(f"Text model unavailable ({type(exc).__name__}: {exc}). Using the vision model.")
                self.text_model = None
                self.text_name = MODEL_ID

    def _streamer(self, tokenizer, kwargs):
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        stop_event = self._stop
        stop_event.clear()

        class _StopRequested(StoppingCriteria):
            """Ends generate() at its next step after /stop or a disconnect."""

            def __call__(self, input_ids, scores, **kw):
                return stop_event.is_set()

        model = kwargs.pop("_model")
        failure: List[BaseException] = []
        try:
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            kwargs["streamer"] = streamer
            kwargs["stopping_criteria"] = StoppingCriteriaList([_StopRequested()])

            def _generate():
                # torch.inference_mode() is thread-local, so it has to be entered
                # in this thread: from the request thread it would be ignored and
                # the whole answer would be generated with autograd enabled.
                import torch

                try:
                    with torch.inference_mode():
                        model.generate(**kwargs)
                except BaseException as exc:  # surfaced in the consuming thread
                    failure.append(exc)
                finally:
                    # Always close the queue, or a crashed generate() leaves the
                    # reader blocked forever instead of reporting the failure. The
                    # slot is freed here, not by the request: a client that stops
                    # or disappears never closes this generator, and only this
                    # thread knows the model has really stopped.
                    streamer.end()
                    self._busy.release()

            thread = threading.Thread(target=_generate, daemon=True)
            self._thread, self._streamer_obj = thread, streamer
            thread.start()
        except BaseException:
            self._thread = self._streamer_obj = None
            self._busy.release()
            raise

        stopped = False
        try:
            for chunk in streamer:
                yield chunk
            stopped = stop_event.is_set()
        finally:
            # Never return while the model is still decoding: ask generate() to
            # stop at its next step, then wait for the thread to exit.
            stop_event.set()
            thread.join()
            self._thread = self._streamer_obj = None

        if failure:
            raise RuntimeError(f"generation failed: {failure[0]}") from failure[0]
        if stopped:
            raise _Stopped()

    def reply(self, payload: List[dict], image, max_new_tokens: int) -> Iterator[str]:
        model, tokenizer, inputs = self._prepare(payload, image)
        # One answer at a time: wait for the previous model thread to finish.
        self._busy.acquire()
        kwargs = dict(
            **inputs,
            _model=model,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.12,
        )
        yield from self._streamer(tokenizer, kwargs)

    def _vision_inputs(self, payload: List[dict], image):
        """Tokenize a vision turn the way SmolVLM2 documents it.

        The template carries a bare {"type": "image"} placeholder and the
        processor does the tiling when the picture arrives as `images=[...]`.
        The older route (tokenising through the template with the PIL object
        still in the message) is kept as a fallback, because a transformers
        build that cannot take `images=` is what raised a TypeError here.
        """
        if image is None:
            inputs = self.processor.apply_chat_template(
                payload, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
        else:
            try:
                prompt = self.processor.apply_chat_template(
                    payload, add_generation_prompt=True, tokenize=False
                )
                inputs = self.processor(
                    text=prompt, images=[image], return_dict=True, return_tensors="pt"
                )
            except (TypeError, KeyError, ValueError) as exc:
                print(f"Image prompt fallback ({type(exc).__name__}: {exc})")
                inputs = self.processor.apply_chat_template(
                    payload, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt",
                )
        moved = {}
        for key, value in inputs.items():
            if not hasattr(value, "to"):
                moved[key] = value
                continue
            try:
                moved[key] = value.to(self.device) if not value.is_floating_point() else value.to(
                    self.device, dtype=self.dtype
                )
            except TypeError:
                moved[key] = value.to(self.device)
        return moved

    def _prepare(self, payload: List[dict], image):
        """Pick the model and tokenize the turn, before waiting for the slot."""
        if image is not None or not TEXT_MODEL_ID:
            self.load_vision()
            return self.vlm, self.processor.tokenizer, self._vision_inputs(payload, image)

        self.load_text()
        if self.text_model is not None:
            messages = plain_messages(payload)
            inputs = self.text_tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            return self.text_model, self.text_tokenizer, inputs

        self.load_vision()
        messages = plain_messages(payload)
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        )
        inputs = {
            k: (v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device))
            for k, v in inputs.items()
        }
        return self.vlm, self.processor.tokenizer, inputs

    def abort(self) -> None:
        """Stop the model now and wait until its thread has exited.

        Starlette never closes a sync streaming generator when the client
        disconnects, so the client also POSTs /stop: this is the deterministic
        way to free the model when someone presses stop.
        """
        self._stop.set()
        streamer = self._streamer_obj
        if streamer is not None:
            try:
                streamer.end()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        self._thread = self._streamer_obj = None

    @property
    def active_name(self) -> str:
        return self.vision_name


class _FakeEmbedder:
    """Deterministic stand-in vectors so /embed works without a GPU."""

    name = "fake-embed"
    dim = 96

    def encode(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            vector = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9_+#]{3,}", text.lower()):
                vector[zlib.crc32(word.encode()) % self.dim] += 1.0
            norm = sum(v * v for v in vector) ** 0.5
            out.append([v / norm for v in vector] if norm else [1.0] + [0.0] * (self.dim - 1))
        return out


class _Embedder:
    """Sentence embeddings from a small transformer, loaded on first use."""

    name = EMBED_MODEL_ID or "disabled"

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.device = "cpu"
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self.model is not None:
                return
            if not EMBED_MODEL_ID:
                raise RuntimeError("embeddings are disabled (TESSERACT_EMBED_MODEL is empty)")
            import torch
            from transformers import AutoModel, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading {EMBED_MODEL_ID} on {self.device}...", flush=True)
            self.tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
            self.model = AutoModel.from_pretrained(EMBED_MODEL_ID).to(self.device)
            self.model.eval()
            print("Embeddings ready.", flush=True)

    def encode(self, texts: List[str]) -> List[List[float]]:
        self.load()
        import torch

        vectors: List[List[float]] = []
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            encoded = self.tokenizer(
                batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state
            # Mean pooling over real tokens, then unit length, so a plain dot
            # product on the client is the cosine similarity.
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(pooled.float().cpu().tolist())
        return vectors


ENGINE = _FakeEngine() if FAKE_MODEL else _Engine()
EMBEDDER = _FakeEmbedder() if FAKE_MODEL else _Embedder()


def _load_models_if_needed():
    if isinstance(ENGINE, _FakeEngine):
        return
    ENGINE.load_vision()
    if TEXT_MODEL_ID:
        ENGINE.load_text()


# ----------------------------------------------------------------------------
# 8. Routes
# ----------------------------------------------------------------------------
@app.get("/health")
def health():
    cuda = False
    if not FAKE_MODEL:
        try:
            import torch as _torch

            cuda = bool(_torch.cuda.is_available())
        except Exception:
            cuda = False
    return {
        "status": "ok",
        "model": ENGINE.vision_name if FAKE_MODEL else MODEL_ID,
        "text_model": (ENGINE.text_name if not FAKE_MODEL else "fake-text"),
        "vision": True,
        "cuda": cuda,
        "search": [name for name, _ in SEARCH_PROVIDERS],
        "embeddings": getattr(EMBEDDER, "name", ""),
        "database": HISTORY.enabled,
        "accounts": ACCOUNTS.enabled,
        "token_required": bool(TOKEN),
        "streaming": True,
    }


@app.get("/search", response_model=SearchResponse)
def search(q: str, limit: int = SEARCH_RESULTS, _: None = Depends(require_token)):
    provider, results = web_search(q, limit)
    return SearchResponse(query=q.strip(), provider=provider, results=results)


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest, _: None = Depends(require_token)):
    """Unit vectors for document chunks and questions, used for retrieval."""
    texts = [(text or "").strip() for text in req.texts]
    if any(not text for text in texts):
        raise HTTPException(status_code=422, detail="Every text must be non-empty")
    if any(len(text) > EMBED_MAX_CHARS for text in texts):
        raise HTTPException(
            status_code=413, detail=f"Each text must be at most {EMBED_MAX_CHARS} characters"
        )
    if sum(len(text) for text in texts) > EMBED_MAX_TOTAL:
        raise HTTPException(
            status_code=413, detail=f"A request may carry at most {EMBED_MAX_TOTAL} characters"
        )
    try:
        vectors = EMBEDDER.encode(texts)
    except Exception as exc:
        # The app treats this as "no embeddings" and ranks by keywords instead.
        raise HTTPException(status_code=503, detail=f"Embeddings unavailable ({type(exc).__name__})")
    return EmbedResponse(
        model=getattr(EMBEDDER, "name", ""),
        dim=len(vectors[0]) if vectors else 0,
        vectors=vectors,
    )


def _reply_stream(req: ChatRequest) -> Iterator[dict]:
    t0 = time.perf_counter()
    image = decode_image(req.image_base64)
    payload = build_chat_messages(req.messages, image)

    # Ground the newest user turn, never "whatever happens to be last": a client
    # can end on an assistant message, and rewriting that would corrupt history.
    user_idx = -1
    for idx in range(len(payload) - 1, -1, -1):
        if payload[idx].get("role") == "user":
            user_idx = idx
            break

    last_user = ""
    if user_idx >= 0:
        content = payload[user_idx]["content"]
        last_user = content if isinstance(content, str) else " ".join(
            b.get("text", "") for b in content if b.get("type") == "text"
        )

    sources: List[SearchResult] = []
    want_search = req.search
    if want_search is None:
        want_search = image is None and should_search(last_user)
    if want_search and user_idx >= 0 and len(last_user.strip()) >= 8:
        yield {"type": "step", "label": "Searching the web"}
        try:
            provider, sources = web_search(last_user)
            yield {"type": "step", "label": f"Read {len(sources)} results from {provider}"}
            yield {"type": "sources", "sources": [s.model_dump() for s in sources]}
            if isinstance(payload[user_idx]["content"], str):
                payload[user_idx] = {
                    "role": "user",
                    "content": ground_with_sources(payload[user_idx]["content"], sources),
                }
        except HTTPException as exc:
            yield {"type": "step", "label": str(exc.detail)}
        except Exception as exc:
            yield {"type": "step", "label": f"Search unavailable ({type(exc).__name__})"}

    model_name = ENGINE.vision_name if image is not None else ENGINE.text_name
    pieces: List[str] = []
    try:
        for chunk in ENGINE.reply(payload, image, req.max_new_tokens):
            if chunk:
                pieces.append(chunk)
                yield {"type": "delta", "text": chunk}
    except _Stopped:
        yield {"type": "stopped"}
        return
    except Exception as exc:
        yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
        return
    finally:
        # The engine serialises answers and frees the model only once its thread
        # has really ended, so a client that stops or vanishes cannot let the
        # next answer overlap this one.
        ENGINE.abort()

    if not "".join(pieces).strip():
        # An empty run is a failed stream, not an answer: report it as an error so
        # the client cannot render nothing as a finished reply.
        yield {"type": "error", "message": "The model stopped before finishing its answer. Please try again."}
        return

    yield {
        "type": "done",
        "complete": True,
        "latency_sec": round(time.perf_counter() - t0, 2),
        "model": model_name,
        "sources": [s.model_dump() for s in sources],
    }


@app.post("/chat")
def chat(req: ChatRequest, _: None = Depends(require_token)):
    if not req.stream:
        text, done = [], {}
        for event in _reply_stream(req):
            if event["type"] == "delta":
                text.append(event["text"])
            elif event["type"] in ("done", "error"):
                done = event
        if done.get("type") == "error":
            raise HTTPException(status_code=503, detail=done["message"])
        return ChatResponse(
            reply=("".join(text).strip() or "(No response generated)"),
            model=done.get("model", ENGINE.vision_name),
            latency_sec=done.get("latency_sec", 0.0),
            sources=[SearchResult(**s) for s in done.get("sources", [])],
        )

    def ndjson() -> Iterator[str]:
        for event in _reply_stream(req):
            yield json.dumps(event) + "\n"

    return StreamingResponse(ndjson(), media_type="application/x-ndjson")


@app.post("/stop")
def stop(_: None = Depends(require_token)):
    """Stop the answer that is running, so the GPU is free for the next one."""
    ENGINE.abort()
    return {"status": "stopped"}


# ----------------------------------------------------------------------------
# 9. Cloudflare tunnel
# ----------------------------------------------------------------------------
TUNNEL_URL: Optional[str] = None
_tunnel_ready = threading.Event()


def ensure_cloudflared() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing
    local_bin = "/usr/local/bin/cloudflared"
    if os.path.exists(local_bin):
        return local_bin
    print("Installing cloudflared...")
    subprocess.run(
        ["wget", "-q",
         "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
         "-O", local_bin],
        check=True,
    )
    os.chmod(local_bin, 0o755)
    return local_bin


def _run_tunnel(port: int):
    global TUNNEL_URL
    bin_path = ensure_cloudflared()
    proc = subprocess.Popen(
        [bin_path, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for line in proc.stdout:
        if TUNNEL_URL is None:
            match = url_pattern.search(line)
            if match:
                TUNNEL_URL = match.group(0)
                _tunnel_ready.set()
    print("Tunnel closed. Re-run the cell to open a new one.", flush=True)


# ----------------------------------------------------------------------------
# 8b. Chat history in Postgres (optional)
# ----------------------------------------------------------------------------
class _HistoryStore:
    """Chat threads kept in Postgres, one row per session.

    The row holds the session exactly as the app builds it, so a restore is a
    JSON round trip and a change to the session shape in the UI never needs a
    schema migration. Connections are opened per call: a Colab runtime sleeps
    and drops sockets, and a pooled dead connection would fail the next save.
    """

    def __init__(self, url: str):
        self.url = url
        self._lock = threading.Lock()   # one connection at a time, never shared

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def _connect(self):
        import psycopg  # imported lazily: not needed when no database is set

        return psycopg.connect(self.url, connect_timeout=HISTORY_TIMEOUT_SEC)

    def _schema(self, conn) -> None:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {HISTORY_TABLE} (
                id         text PRIMARY KEY,
                title      text   NOT NULL DEFAULT '',
                updated_at bigint NOT NULL DEFAULT 0,
                payload    jsonb  NOT NULL
            )
            """
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {HISTORY_TABLE}_updated_idx"
            f" ON {HISTORY_TABLE} (updated_at DESC)"
        )

    def list_sessions(self) -> List[dict]:
        with self._lock, self._connect() as conn:
            self._schema(conn)
            rows = conn.execute(
                f"SELECT payload FROM {HISTORY_TABLE} ORDER BY updated_at DESC"
            ).fetchall()
        return [row[0] for row in rows]

    def replace_sessions(self, sessions: List[dict]) -> int:
        """Upsert every session and drop the ones no longer in the list."""
        ids = [str(item["id"]) for item in sessions]
        with self._lock, self._connect() as conn:
            self._schema(conn)
            for item in sessions:
                conn.execute(
                    f"INSERT INTO {HISTORY_TABLE} (id, title, updated_at, payload)"
                    " VALUES (%s, %s, %s, %s::jsonb)"
                    " ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title,"
                    " updated_at = EXCLUDED.updated_at, payload = EXCLUDED.payload",
                    (
                        str(item["id"]),
                        str(item.get("title") or ""),
                        int(item.get("updatedAt") or 0),
                        json.dumps(item),
                    ),
                )
            # Deleting a thread in the app means it is absent from the list.
            conn.execute(
                f"DELETE FROM {HISTORY_TABLE} WHERE NOT (id = ANY(%s))", (ids,)
            )
        return len(sessions)


HISTORY = _HistoryStore(DATABASE_URL)


# ----------------------------------------------------------------------------
# 8b2. Accounts: user ID + password, and the history each one owns
# ----------------------------------------------------------------------------
class _UsernameTaken(Exception):
    """The user ID is already registered."""


def _new_account_id() -> str:
    return "acct_" + secrets.token_hex(8)


def _hash_password(password: str) -> str:
    """PBKDF2-HMAC-SHA256 with a per-account salt; the password is not kept."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return "pbkdf2_sha256${}${}${}".format(
        PBKDF2_ITERATIONS,
        base64.b64encode(salt).decode("ascii"),
        base64.b64encode(digest).decode("ascii"),
    )


def _verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_b64, digest_b64 = (stored or "").split("$")
        if scheme != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
    except Exception:
        return False
    return hmac.compare_digest(actual, expected)


def _token_hash(token: str) -> str:
    """Only the hash is stored, so a database dump cannot replay sessions."""
    return hashlib.sha256((token or "").encode("utf-8")).hexdigest()


def _password_problem(password: str) -> str:
    if len(password or "") < ACCOUNT_PASSWORD_MIN:
        return f"Use at least {ACCOUNT_PASSWORD_MIN} characters"
    if len(password or "") > ACCOUNT_PASSWORD_MAX:
        return f"Use at most {ACCOUNT_PASSWORD_MAX} characters"
    return ""


class _AccountStore:
    """Accounts, sign-in tokens and per-account chat history.

    History rows are keyed by (account_id, thread id), so two accounts may use
    the same thread id without seeing each other's chats. Connections are
    opened per call for the same reason as _HistoryStore.
    """

    def __init__(self, url: str):
        self.url = url
        self._lock = threading.Lock()   # one connection at a time, never shared

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def _connect(self):
        import psycopg  # imported lazily: not needed when no database is set

        return psycopg.connect(self.url, connect_timeout=HISTORY_TIMEOUT_SEC)

    def _schema(self, conn) -> None:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {ACCOUNT_TABLE} (
                id             text PRIMARY KEY,
                username       text   NOT NULL,
                username_lower text   NOT NULL UNIQUE,
                password_hash  text   NOT NULL,
                created_at     bigint NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {ACCOUNT_TOKEN_TABLE} (
                token_hash text PRIMARY KEY,
                account_id text   NOT NULL REFERENCES {ACCOUNT_TABLE}(id) ON DELETE CASCADE,
                created_at bigint NOT NULL DEFAULT 0,
                expires_at bigint NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {ACCOUNT_TOKEN_TABLE}_account_idx"
            f" ON {ACCOUNT_TOKEN_TABLE} (account_id)"
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {ACCOUNT_HISTORY_TABLE} (
                account_id text   NOT NULL,
                id         text   NOT NULL,
                title      text   NOT NULL DEFAULT '',
                updated_at bigint NOT NULL DEFAULT 0,
                payload    jsonb  NOT NULL,
                PRIMARY KEY (account_id, id)
            )
            """
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {ACCOUNT_HISTORY_TABLE}_updated_idx"
            f" ON {ACCOUNT_HISTORY_TABLE} (account_id, updated_at DESC)"
        )

    def create(self, username: str, password: str) -> dict:
        """Create one account; raises _UsernameTaken when the ID is used."""
        account_id, now = _new_account_id(), int(time.time())
        hashed = _hash_password(password)
        with self._lock, self._connect() as conn:
            self._schema(conn)
            taken = conn.execute(
                f"SELECT 1 FROM {ACCOUNT_TABLE} WHERE username_lower = %s",
                (username.lower(),),
            ).fetchone()
            if taken:
                raise _UsernameTaken()
            conn.execute(
                f"INSERT INTO {ACCOUNT_TABLE}"
                " (id, username, username_lower, password_hash, created_at)"
                " VALUES (%s, %s, %s, %s, %s)",
                (account_id, username, username.lower(), hashed, now),
            )
        return {"id": account_id, "username": username}

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        with self._lock, self._connect() as conn:
            self._schema(conn)
            row = conn.execute(
                f"SELECT id, username, password_hash FROM {ACCOUNT_TABLE}"
                " WHERE username_lower = %s",
                (username.lower(),),
            ).fetchone()
        if not row or not _verify_password(password, row[2]):
            return None
        return {"id": row[0], "username": row[1]}

    def issue_token(self, account_id: str) -> str:
        token, now = secrets.token_urlsafe(32), int(time.time())
        with self._lock, self._connect() as conn:
            self._schema(conn)
            conn.execute(
                f"DELETE FROM {ACCOUNT_TOKEN_TABLE} WHERE expires_at < %s", (now,)
            )
            conn.execute(
                f"INSERT INTO {ACCOUNT_TOKEN_TABLE}"
                " (token_hash, account_id, created_at, expires_at) VALUES (%s, %s, %s, %s)",
                (_token_hash(token), account_id, now, now + ACCOUNT_TOKEN_DAYS * 86400),
            )
        return token

    def account_for_token(self, token: str) -> Optional[dict]:
        if not token:
            return None
        with self._lock, self._connect() as conn:
            self._schema(conn)
            row = conn.execute(
                f"SELECT a.id, a.username FROM {ACCOUNT_TOKEN_TABLE} t"
                f" JOIN {ACCOUNT_TABLE} a ON a.id = t.account_id"
                " WHERE t.token_hash = %s AND t.expires_at > %s",
                (_token_hash(token), int(time.time())),
            ).fetchone()
        return {"id": row[0], "username": row[1]} if row else None

    def revoke_token(self, token: str) -> None:
        if not token:
            return
        with self._lock, self._connect() as conn:
            self._schema(conn)
            conn.execute(
                f"DELETE FROM {ACCOUNT_TOKEN_TABLE} WHERE token_hash = %s",
                (_token_hash(token),),
            )

    def list_sessions(self, account_id: str) -> List[dict]:
        with self._lock, self._connect() as conn:
            self._schema(conn)
            rows = conn.execute(
                f"SELECT payload FROM {ACCOUNT_HISTORY_TABLE}"
                " WHERE account_id = %s ORDER BY updated_at DESC",
                (account_id,),
            ).fetchall()
        return [row[0] for row in rows]

    def replace_sessions(self, account_id: str, sessions: List[dict]) -> int:
        """Upsert every thread and drop the ones this account deleted."""
        ids = [str(item["id"]) for item in sessions]
        with self._lock, self._connect() as conn:
            self._schema(conn)
            for item in sessions:
                conn.execute(
                    f"INSERT INTO {ACCOUNT_HISTORY_TABLE}"
                    " (account_id, id, title, updated_at, payload)"
                    " VALUES (%s, %s, %s, %s, %s::jsonb)"
                    " ON CONFLICT (account_id, id) DO UPDATE SET title = EXCLUDED.title,"
                    " updated_at = EXCLUDED.updated_at, payload = EXCLUDED.payload",
                    (
                        account_id,
                        str(item["id"]),
                        str(item.get("title") or ""),
                        int(item.get("updatedAt") or 0),
                        json.dumps(item),
                    ),
                )
            conn.execute(
                f"DELETE FROM {ACCOUNT_HISTORY_TABLE}"
                " WHERE account_id = %s AND NOT (id = ANY(%s))",
                (account_id, ids),
            )
        return len(sessions)


ACCOUNTS = _AccountStore(DATABASE_URL)
_LOGIN_FAILS: dict = {}
_LOGIN_LOCK = threading.Lock()


def _throttled(username: str) -> bool:
    now = time.time()
    with _LOGIN_LOCK:
        hits = [t for t in _LOGIN_FAILS.get(username, []) if now - t < ACCOUNT_FAIL_WINDOW]
        _LOGIN_FAILS[username] = hits
        return len(hits) >= ACCOUNT_FAIL_LIMIT


def _note_login_failure(username: str) -> None:
    with _LOGIN_LOCK:
        _LOGIN_FAILS.setdefault(username, []).append(time.time())


def _clear_login_failures(username: str) -> None:
    with _LOGIN_LOCK:
        _LOGIN_FAILS.pop(username, None)


def _bearer_token(authorization: str) -> str:
    scheme, _, token = (authorization or "").strip().partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def optional_account(authorization: str = Header(default="")) -> Optional[dict]:
    """The signed-in account, or None for a guest.

    A token that is present but no longer valid is a 401: quietly treating it
    as a guest would let a signed-out client read the shared guest history.
    """
    token = _bearer_token(authorization)
    if not token:
        return None
    if not ACCOUNTS.enabled:
        raise _history_disabled()
    try:
        account = ACCOUNTS.account_for_token(token)
    except Exception as exc:
        print(f"Account lookup failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unavailable ({type(exc).__name__})")
    if not account:
        raise HTTPException(status_code=401, detail="Signed out. Sign in again.")
    return account


def require_account(authorization: str = Header(default="")) -> dict:
    account = optional_account(authorization)
    if account is None:
        raise HTTPException(status_code=401, detail="Sign in to continue")
    return account


class HistorySession(BaseModel):
    """One thread, as the app stores it. Anything extra is kept verbatim."""

    id: str = Field(min_length=1, max_length=120)
    title: str = ""
    updatedAt: int = 0
    messages: List[dict] = Field(default_factory=list)
    model_config = ConfigDict(extra="allow")


class HistoryRequest(BaseModel):
    sessions: List[HistorySession] = Field(default_factory=list)


def _history_disabled() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail="No database configured. Set TESSERACT_DATABASE_URL before running the cell.",
    )


def _history_payload(req: HistoryRequest) -> List[dict]:
    """Validate one save and return its threads as plain dicts."""
    if len(req.sessions) > HISTORY_MAX_SESSIONS:
        raise HTTPException(
            status_code=413, detail=f"At most {HISTORY_MAX_SESSIONS} threads per save"
        )
    sessions = [item.model_dump() for item in req.sessions]
    if len(json.dumps(sessions).encode("utf-8")) > HISTORY_MAX_BYTES:
        raise HTTPException(
            status_code=413, detail=f"History over {HISTORY_MAX_BYTES // 1024} KB"
        )
    return sessions


def _account_history(account: dict, sessions: Optional[List[dict]] = None) -> dict:
    """Read this account's threads, or replace them when sessions is given."""
    if not ACCOUNTS.enabled:
        raise _history_disabled()
    try:
        if sessions is None:
            return {
                "database": True,
                "account": account["username"],
                "sessions": ACCOUNTS.list_sessions(account["id"]),
            }
        saved = ACCOUNTS.replace_sessions(account["id"], sessions)
    except Exception as exc:
        action = "read" if sessions is None else "write"
        print(f"Account history {action} failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unavailable ({type(exc).__name__})")
    return {"database": True, "account": account["username"], "saved": saved}


@app.get("/history")
def get_history(
    account: Optional[dict] = Depends(optional_account),
    _: None = Depends(require_token),
):
    """Every stored chat thread, newest first. 503 when no database is set.

    Signed in, the list holds only that account's threads. A guest still gets
    the shared list, so the app works before anyone creates an account.
    """
    if account is not None:
        return _account_history(account)
    if not HISTORY.enabled:
        raise _history_disabled()
    try:
        return {"database": True, "sessions": HISTORY.list_sessions()}
    except Exception as exc:
        print(f"History read failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unavailable ({type(exc).__name__})")


@app.put("/history")
def put_history(
    req: HistoryRequest,
    account: Optional[dict] = Depends(optional_account),
    _: None = Depends(require_token),
):
    """Replace the stored threads with this list; the app saves its whole state."""
    sessions = _history_payload(req)
    if account is not None:
        return _account_history(account, sessions)
    if not HISTORY.enabled:
        raise _history_disabled()
    try:
        saved = HISTORY.replace_sessions(sessions)
    except Exception as exc:
        print(f"History write failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unavailable ({type(exc).__name__})")
    return {"database": True, "saved": saved}


# ----------------------------------------------------------------------------
# 8d. Sign up, sign in, sign out
# ----------------------------------------------------------------------------
class AccountRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=1, max_length=ACCOUNT_PASSWORD_MAX)


class AccountInfo(BaseModel):
    id: str
    username: str


class AuthResponse(BaseModel):
    account: AccountInfo
    token: str


@app.post("/auth/signup", response_model=AuthResponse, status_code=201)
def signup(req: AccountRequest):
    """Create one account, then sign it in. The user ID is unique, ignoring case."""
    if not ACCOUNTS.enabled:
        raise _history_disabled()
    username = (req.username or "").strip()
    if not ACCOUNT_USERNAME_RE.match(username):
        raise HTTPException(
            status_code=422,
            detail="Use 3-32 letters, numbers, dots, dashes or underscores",
        )
    problem = _password_problem(req.password)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    try:
        account = ACCOUNTS.create(username, req.password)
        token = ACCOUNTS.issue_token(account["id"])
    except _UsernameTaken:
        raise HTTPException(status_code=409, detail="That user ID is already taken")
    except Exception as exc:
        print(f"Signup failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unavailable ({type(exc).__name__})")
    return {"account": account, "token": token}


@app.post("/auth/login", response_model=AuthResponse)
def login(req: AccountRequest):
    """Sign in with a user ID and password; the reply carries a bearer token."""
    if not ACCOUNTS.enabled:
        raise _history_disabled()
    username = (req.username or "").strip()
    key = username.lower()
    if _throttled(key):
        raise HTTPException(
            status_code=429, detail="Too many attempts. Try again in a few minutes."
        )
    try:
        account = ACCOUNTS.authenticate(username, req.password)
        if not account:
            _note_login_failure(key)
            raise HTTPException(status_code=401, detail="Wrong user ID or password")
        _clear_login_failures(key)
        token = ACCOUNTS.issue_token(account["id"])
    except HTTPException:
        raise
    except Exception as exc:
        print(f"Login failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unavailable ({type(exc).__name__})")
    return {"account": account, "token": token}


@app.get("/auth/me", response_model=AccountInfo)
def whoami(account: dict = Depends(require_account)):
    """Which account the bearer token belongs to."""
    return account


@app.post("/auth/logout")
def logout(
    account: dict = Depends(require_account),
    authorization: str = Header(default=""),
):
    """Revoke this token. Other devices stay signed in."""
    try:
        ACCOUNTS.revoke_token(_bearer_token(authorization))
    except Exception as exc:
        print(f"Logout failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unavailable ({type(exc).__name__})")
    return {"signed_out": True, "account": account["username"]}


# ----------------------------------------------------------------------------
# 8c. Other Neon services, server-side only
# ----------------------------------------------------------------------------
class StorageUpload(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    content_base64: str
    content_type: str = "application/octet-stream"


class AiRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    model: str = ""
    max_tokens: int = Field(default=256, ge=1, le=2048)


def _service_missing(what: str) -> HTTPException:
    return HTTPException(status_code=503, detail=f"{what} is not configured")


def _safe_key(name: str) -> str:
    """A storage key that cannot climb out of the bucket or look absolute."""
    keep = re.sub(r"[^A-Za-z0-9._/-]+", "-", name or "").strip()
    keep = keep.lstrip("./").strip("/")   # no ../, no leading slash
    return keep[:200] or "file"


@app.get("/services")
def services():
    """Which Neon services this process can use. URLs only, never credentials."""
    return {
        "postgres": {"ready": bool(DATABASE_URL)},
        "accounts": {"ready": ACCOUNTS.enabled},
        "storage": {"ready": STORAGE_READY, "bucket": S3_BUCKET, "endpoint": S3_ENDPOINT},
        "functions": {"hello": function_url("hello")},
        "ai_gateway": {"ready": AI_GATEWAY_READY, "url": AI_GATEWAY_URL},
        "auth": {"base_url": AUTH_BASE_URL, "jwks_url": AUTH_JWKS_URL},
        "realtime": {"ready": REALTIME_READY, "url": REALTIME_URL},
    }


@app.post("/storage/upload")
def storage_upload(req: StorageUpload, _: None = Depends(require_token)):
    """Put one attachment into the branch's object-storage bucket."""
    if not STORAGE_READY:
        raise _service_missing("Object storage")
    try:
        body = base64.b64decode(req.content_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=422, detail="content_base64 is not valid base64")
    if not body:
        raise HTTPException(status_code=422, detail="The file is empty")
    if len(body) > STORAGE_MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"Files are limited to {STORAGE_MAX_BYTES // (1024 * 1024)} MB")
    key = _safe_key(req.name)
    try:
        _s3().put_object(
            Bucket=S3_BUCKET, Key=key, Body=body, ContentType=req.content_type or "application/octet-stream"
        )
    except Exception as exc:
        print(f"Storage upload failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=502, detail=f"Storage upload failed ({type(exc).__name__})")
    return {"bucket": S3_BUCKET, "key": key, "bytes": len(body)}


@app.get("/storage/files")
def storage_files(limit: int = 50, _: None = Depends(require_token)):
    if not STORAGE_READY:
        raise _service_missing("Object storage")
    try:
        listing = _s3().list_objects_v2(Bucket=S3_BUCKET, MaxKeys=max(1, min(limit, 200)))
    except Exception as exc:
        print(f"Storage list failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=502, detail=f"Storage list failed ({type(exc).__name__})")
    return {
        "bucket": S3_BUCKET,
        "files": [
            {
                "key": item["Key"],
                "bytes": item["Size"],
                "modified": item["LastModified"].isoformat(),
            }
            for item in listing.get("Contents", [])
        ],
    }


@app.get("/storage/file")
def storage_file(key: str, _: None = Depends(require_token)):
    if not STORAGE_READY:
        raise _service_missing("Object storage")
    try:
        obj = _s3().get_object(Bucket=S3_BUCKET, Key=key)
    except Exception as exc:
        print(f"Storage read failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=404, detail=f"No such object ({type(exc).__name__})")

    def chunks() -> Iterator[bytes]:
        body = obj["Body"]
        while True:
            piece = body.read(64 * 1024)
            if not piece:
                break
            yield piece

    return StreamingResponse(
        chunks(), media_type=obj.get("ContentType") or "application/octet-stream"
    )


@app.post("/functions/{slug}")
def call_function(slug: str, _: None = Depends(require_token)):
    """Call a deployed Neon Function through the backend, so the browser has no CORS issue."""
    url = function_url(slug)
    if not url:
        raise _service_missing("Neon Functions")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return {
                "slug": slug,
                "status": resp.status,
                "body": resp.read().decode("utf-8", "replace")[:2000],
            }
    except urllib.error.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Function {slug} returned {exc.code}")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Function {slug} unreachable ({type(exc).__name__})")


def _gateway_headers() -> dict:
    return {
        "Authorization": f"Bearer {AI_GATEWAY_TOKEN}",
        "Content-Type": "application/json",
    }


def _first_gateway_model() -> str:
    """The account's first available model; the gateway needs an explicit id."""
    request = urllib.request.Request(f"{AI_GATEWAY_URL}/v1/models", headers=_gateway_headers())
    with urllib.request.urlopen(request, timeout=30) as resp:
        listing = json.loads(resp.read().decode("utf-8"))
    for item in listing.get("data", []):
        if item.get("id"):
            return str(item["id"])
    return ""


@app.post("/ai/generate")
def ai_generate(req: AiRequest, _: None = Depends(require_token)):
    """One OpenAI-compatible call through the Neon AI Gateway."""
    if not AI_GATEWAY_READY:
        raise _service_missing("AI Gateway")
    model = req.model
    if not model:
        try:
            model = _first_gateway_model()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"AI Gateway model list failed ({type(exc).__name__})")
        if not model:
            raise HTTPException(status_code=502, detail="AI Gateway lists no models for this account")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": req.prompt}],
        "max_tokens": req.max_tokens,
    }
    request = urllib.request.Request(
        f"{AI_GATEWAY_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=_gateway_headers(),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as resp:
            return {"status": resp.status, "model": model, "reply": json.loads(resp.read().decode("utf-8"))}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise HTTPException(status_code=502, detail=f"AI Gateway returned {exc.code}: {detail}")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI Gateway unreachable ({type(exc).__name__})")


# ----------------------------------------------------------------------------
# 10. Startup (idempotent: safe to re-run the cell)
# ----------------------------------------------------------------------------
_STATE = {"started": False}


def _server_ready(port: int, timeout: int = 2) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout):
            return True
    except Exception:
        return False


def main():
    if _STATE["started"]:
        print(f"TESSERACT is already running at {TUNNEL_URL or 'the URL above'}.", flush=True)
        return
    if _server_ready(PORT):
        print(f"A server is already listening on port {PORT}; reusing it.", flush=True)
        _STATE["started"] = True
        if TUNNEL_URL:
            print(f"Tunnel URL: {TUNNEL_URL}", flush=True)
        return

    _STATE["started"] = True
    _load_models_if_needed()

    config = uvicorn.Config(app, host="0.0.0.0", port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True, name="uvicorn").start()

    deadline = time.time() + 120
    while time.time() < deadline and not _server_ready(PORT):
        time.sleep(1)

    if os.environ.get("TESSERACT_NO_TUNNEL") == "1" or sys.platform != "linux":
        print(f"Local server up on http://127.0.0.1:{PORT} (no tunnel outside Colab).", flush=True)
        return

    print(f"Local server up on port {PORT}. Opening tunnel...", flush=True)
    threading.Thread(target=_run_tunnel, args=(PORT,), daemon=True, name="tunnel").start()

    if _tunnel_ready.wait(timeout=90):
        print("\n" + "=" * 64)
        print("TESSERACT TUNNEL URL:")
        print(TUNNEL_URL)
        print("Test:", f"{TUNNEL_URL}/health")
        if TOKEN:
            print("Access token required (TESSERACT_TOKEN is set).")
        print("=" * 64 + "\n", flush=True)
    else:
        print("Tunnel URL not found after 90s. Re-run this cell to retry.", flush=True)


if __name__ == "__main__" and os.environ.get("TESSERACT_SKIP_LOAD") != "1":
    main()
    if "get_ipython" not in globals():
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
