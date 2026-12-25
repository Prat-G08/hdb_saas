import logging
import os
import threading
import time
import uuid

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

from app.logging_config import configure_logging
from app.ml.predictor import predictor
from app.orchestration import graph as orchestration
from app.rag import pipeline
from app.rag.pipeline import answer_policy_question

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="HDB SaaS backend")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = round((time.monotonic() - start) * 1000, 1)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request",
        extra={"extra_fields": {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
            "client_ip": get_remote_address(request),
        }},
    )
    return response

# In-memory, per-process rate limiting, keyed by client IP (the shared API key is the
# same for every legitimate caller, so it can't distinguish one heavy user from
# another - see require_api_key below and spec/SPEC-rate-limiting.md). Correct for
# this app's current single-process deployment; the counters are NOT shared across
# multiple uvicorn workers or instances, so this would silently stop being a real
# limit if this ever runs that way without a shared store (Redis etc.) - a known,
# explicitly out-of-scope gap, not an oversight.
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


def _warm_up_blocking() -> None:
    """Loads the price model and the RAG embedder/index. Best-effort on missing
    files: a model or doc file genuinely absent is reported the same way it
    always was, on the request that needs it (predictor/pipeline both lazily
    load on first real use regardless, via their own module-level caches).

    Logged at each stage, not just on failure: on a host where this
    unexpectedly hangs or dies with no traceback (e.g. an OOM kill), these
    lines show exactly which stage it got stuck in, since nothing after the
    stuck stage will ever print."""
    logger.info("warm_up: loading price model...")
    try:
        predictor.warm_up()
        logger.info("warm_up: price model loaded.")
    except FileNotFoundError:
        logger.warning("Price model not found at startup - will retry on first request.")

    logger.info("warm_up: loading RAG embedder (downloads ~130MB on first run if not cached)...")
    try:
        pipeline.warm_up()
        logger.info("warm_up: RAG embedder + index loaded.")
    except FileNotFoundError:
        logger.warning("RAG index not found at startup - will retry on first request.")


@app.on_event("startup")
def _warm_up() -> None:
    """Kicks off _warm_up_blocking() in a background thread instead of awaiting
    it - uvicorn doesn't open its listening port until this handler returns,
    so blocking here means the port stays closed for however long warm-up
    takes. On Render's free tier (0.1 vCPU), `import sentence_transformers`
    alone (it pulls in torch) can take minutes instead of the ~40s measured
    on a normal dev machine - comfortably past Render's 5-minute port-scan
    timeout, which kills the deploy before the port ever opens. Backgrounding
    it trades a slow, unpredictable first /ask or /ask-policy request (if one
    lands before warm-up finishes) for the service actually coming up at all."""
    threading.Thread(target=_warm_up_blocking, daemon=True).start()

# Defaults to local dev only. In production, set ALLOWED_ORIGIN_REGEX (in
# Render's dashboard) to the deployed frontend's own origin, e.g.
# r"https://your-app\.vercel\.app" - without it, the deployed frontend's
# requests are blocked by the browser's CORS check.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"(http://localhost:\d+|https://.*\.vercel\.app)",
    allow_methods=["*"],
    allow_headers=["*"],
)

API_SHARED_KEY = os.environ.get("API_SHARED_KEY")


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Gates every endpoint below that costs real quota (LLM generation,
    OneMap geocoding) behind a shared secret the frontend sends on every
    call - stops anonymous scripts/scrapers that never load the frontend at
    all from burning that quota directly. A no-op when API_SHARED_KEY isn't
    set, matching every other optional credential in .env.example (GEMINI_
    API_KEY, ONEMAP_EMAIL, etc.) - absence degrades gracefully rather than
    locking out local dev that hasn't configured it. NOT a substitute for
    real user auth: this app has no accounts or database, and a key sent by
    client-side JS is visible to anyone inspecting the deployed frontend's
    own network requests - see spec/SPEC-api-key-access-control.md."""
    if API_SHARED_KEY and x_api_key != API_SHARED_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


class PricePredictRequest(BaseModel):
    postal_code: str
    flat_type: str
    storey: str
    town: str | None = None
    floor_area_sqm: float | None = None
    remaining_lease: str | float | None = None
    flat_model: str | None = None
    latitude: str | float | None = None
    longitude: str | float | None = None
    asking_price: float | None = None


class PricePredictResponse(BaseModel):
    estimated_price: float
    price_low: float
    price_high: float
    address: str | None = None
    town: str
    flat_type: str
    flat_model: str
    floor_area_sqm: float
    storey_range: str
    remaining_lease_years: int
    latitude: float
    longitude: float
    nearby: dict[str, int]
    warnings: list[str] = []
    verdict: str | None = None


@app.post("/predict-price", response_model=PricePredictResponse, dependencies=[Depends(require_api_key)])
@limiter.limit("20/minute; 200/day")
def predict_price(request: Request, req: PricePredictRequest) -> PricePredictResponse:
    # Raising HTTPException (vs. letting the exception propagate) matters here:
    # an unhandled exception's 500 response bypasses CORSMiddleware, so the
    # browser reports it as a CORS error instead of showing the real message.
    try:
        result = predictor.predict(req.model_dump())
    except FileNotFoundError as e:
        logger.error("predict_price_failed", extra={"extra_fields": {"error": str(e)}})
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        logger.warning("predict_price_invalid", extra={"extra_fields": {"error": str(e)}})
        raise HTTPException(status_code=422, detail=str(e))
    return PricePredictResponse(**result)


@app.get("/postal-code/{postal_code}", dependencies=[Depends(require_api_key)])
@limiter.limit("20/minute; 200/day")
def lookup_postal_code(request: Request, postal_code: str) -> dict:
    try:
        block = predictor.lookup_postal_code(postal_code)
    except FileNotFoundError as e:
        logger.error("postal_code_lookup_failed", extra={"extra_fields": {"error": str(e)}})
        raise HTTPException(status_code=503, detail=str(e))
    if block is None:
        raise HTTPException(status_code=404, detail=f"Postal code {postal_code} is not in our sales data.")
    return block


class AskPolicyRequest(BaseModel):
    question: str


class Source(BaseModel):
    title: str
    url: str | None = None


class AskPolicyResponse(BaseModel):
    answer: str
    sources: list[Source]
    source: str = "hdb"


@app.post("/ask-policy", response_model=AskPolicyResponse, dependencies=[Depends(require_api_key)])
@limiter.limit("10/minute; 50/day")
def ask_policy(request: Request, req: AskPolicyRequest) -> AskPolicyResponse:
    try:
        result = answer_policy_question(req.question)
    except FileNotFoundError as e:
        logger.error("ask_policy_failed", extra={"extra_fields": {"error": str(e)}})
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        logger.error("ask_policy_failed", extra={"extra_fields": {"error": str(e)}})
        raise HTTPException(status_code=503, detail=str(e))
    return AskPolicyResponse(**result)


class ChatMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    history: list[ChatMessage] = []


class ResumeRequest(BaseModel):
    session_id: str
    answers: dict[str, str | float]


@app.post("/ask", dependencies=[Depends(require_api_key)])
@limiter.limit("10/minute; 50/day")
def ask(request: Request, req: AskRequest) -> dict:
    thread_id = str(uuid.uuid4())
    try:
        result = orchestration.start(
            req.question, thread_id, [m.model_dump() for m in req.history]
        )
    except RuntimeError as e:
        logger.error("ask_failed", extra={"extra_fields": {"error": str(e)}})
        raise HTTPException(status_code=503, detail=str(e))
    result["session_id"] = thread_id
    return result


@app.post("/ask/resume", dependencies=[Depends(require_api_key)])
@limiter.limit("10/minute; 50/day")
def ask_resume(request: Request, req: ResumeRequest) -> dict:
    try:
        result = orchestration.resume(req.session_id, req.answers)
    except orchestration.SessionExpiredError as e:
        logger.warning("ask_resume_expired", extra={"extra_fields": {"session_id": req.session_id}})
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        logger.error("ask_resume_failed", extra={"extra_fields": {"error": str(e)}})
        raise HTTPException(status_code=503, detail=str(e))
    result["session_id"] = req.session_id
    return result
