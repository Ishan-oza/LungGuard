"""LungGuard API + Auth + SQLite Scan History + Static Frontend.  Run:  python app.py"""
import base64
import io
import json
import os
import secrets
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import db
from inference import WEIGHTS, Engine

ROOT = Path(__file__).resolve().parent
FRONT = ROOT.parent / "frontend"
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 10 * 1024 * 1024


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            os.environ.setdefault(k, v)


_load_dotenv(ROOT / ".env")
db.init_db()

engine = Engine()


@asynccontextmanager
async def lifespan(app):
    engine.load()
    print(f"[lungguard] device={engine.device} loaded={list(engine.models)} missing={engine.missing}")
    yield


app = FastAPI(title="LungGuard API", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    ct = response.headers.get("content-type", "")
    if "text/html" in ct or "javascript" in ct or "css" in ct:
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")


# ============================================================
# AUTH HELPERS & MODELS
# ============================================================

class FirebaseAuthPayload(BaseModel):
    id_token: str = Field(..., min_length=10)
    name: Optional[str] = Field(None, max_length=80)
    avatar_variant: str = "bauhaus"
    avatar_shape: str = "circle"
    avatar_palette: str = "lungguard"


class OtpRequestPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)


class OtpVerifyPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    code: str = Field(..., min_length=4, max_length=12)
    name: Optional[str] = Field(None, max_length=80)
    avatar_variant: str = "bauhaus"
    avatar_shape: str = "circle"
    avatar_palette: str = "lungguard"


class ProfileUpdatePayload(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=80)
    avatar_variant: Optional[str] = None
    avatar_shape: Optional[str] = None
    avatar_palette: Optional[str] = None


def _firebase_public_config() -> dict:
    api_key = os.getenv("FIREBASE_API_KEY", "").strip()
    auth_domain = os.getenv("FIREBASE_AUTH_DOMAIN", "").strip()
    project_id = os.getenv("FIREBASE_PROJECT_ID", "").strip()
    app_id = os.getenv("FIREBASE_APP_ID", "").strip()
    configured = bool(
        api_key
        and auth_domain
        and project_id
        and app_id
        and "YOUR_" not in api_key
        and "YOUR_" not in project_id
    )
    return {
        "firebaseConfigured": configured,
        "firebase": (
            {
                "apiKey": api_key,
                "authDomain": auth_domain,
                "projectId": project_id,
                "appId": app_id,
            }
            if configured
            else None
        ),
    }


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip() or None
    return None


def require_user(authorization: Optional[str] = Header(default=None)) -> dict:
    token = _extract_bearer(authorization)
    user = db.get_user_by_token(token) if token else None
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


def _verify_firebase_token(id_token: str) -> dict:
    api_key = os.getenv("FIREBASE_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="Firebase Auth is not configured on this server.")
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps({"idToken": id_token}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 401, 403):
            raise HTTPException(status_code=401, detail="Invalid or expired Firebase ID token.")
        raise HTTPException(status_code=502, detail=f"Firebase verification failed (HTTP {exc.code}).")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Firebase Auth: {type(exc).__name__}")
    users = data.get("users") or []
    if not users:
        raise HTTPException(status_code=401, detail="Firebase token did not match any user.")
    return users[0]


def _save_upload_files(data: bytes, orig_filename: str, heatmap_data_uri: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    stem = secrets.token_hex(8)
    ext = Path(orig_filename or "xray.png").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        ext = ".png"
    image_url = None
    heatmap_url = None
    try:
        orig_path = UPLOADS / f"{stem}_original{ext}"
        orig_path.write_bytes(data)
        image_url = f"/uploads/{orig_path.name}"
    except Exception as exc:
        print(f"[lungguard] could not save original image: {exc}")

    if isinstance(heatmap_data_uri, str) and heatmap_data_uri.startswith("data:image/") and "," in heatmap_data_uri:
        try:
            header, b64 = heatmap_data_uri.split(",", 1)
            h_ext = ".jpg" if "jpeg" in header else ".png"
            heat_path = UPLOADS / f"{stem}_heatmap{h_ext}"
            heat_path.write_bytes(base64.b64decode(b64))
            heatmap_url = f"/uploads/{heat_path.name}"
        except Exception as exc:
            print(f"[lungguard] could not save heatmap: {exc}")
    return image_url, heatmap_url


# ============================================================
# PUBLIC & AUTH ENDPOINTS
# ============================================================

@app.get("/api/config")
def public_config():
    return _firebase_public_config()


@app.get("/api/health")
def health():
    return engine.info()


@app.get("/api/metrics")
def metrics():
    return json.loads((ROOT / "data" / "metrics.json").read_text())


@app.post("/api/auth/firebase")
def auth_firebase(payload: FirebaseAuthPayload):
    fb_user = _verify_firebase_token(payload.id_token)
    email = (fb_user.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="Firebase account has no verified email address.")
    resolved_name = (payload.name or "").strip() or str(fb_user.get("displayName") or "").strip() or None
    user, is_new = db.get_or_create_user(
        email=email,
        name=resolved_name,
        avatar_variant=payload.avatar_variant,
        avatar_shape=payload.avatar_shape,
        avatar_palette=payload.avatar_palette,
    )
    token = db.create_session(user["id"])
    return {"success": True, "token": token, "user": user, "is_new_user": is_new}


@app.post("/api/auth/otp/request")
def auth_otp_request(payload: OtpRequestPayload):
    try:
        email = db.normalize_email(payload.email)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    code = db.generate_otp_code()
    meta = db.create_otp(email, code)
    existing = db.get_user_by_email(email)
    print(f"\n[LUNGGUARD DEV OTP] To: {email} -> {code} (expires in 5m)\n")
    return {
        "success": True,
        "email": email,
        "masked_email": db.mask_email(email),
        "expires_in_sec": meta["expires_in_sec"],
        "is_existing_user": existing is not None,
        "dev_otp": code,
    }


@app.post("/api/auth/otp/verify")
def auth_otp_verify(payload: OtpVerifyPayload):
    try:
        email = db.normalize_email(payload.email)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    ok, reason = db.verify_otp(email, payload.code)
    if not ok:
        raise HTTPException(status_code=401, detail=reason)
    user, is_new = db.get_or_create_user(
        email=email,
        name=payload.name,
        avatar_variant=payload.avatar_variant,
        avatar_shape=payload.avatar_shape,
        avatar_palette=payload.avatar_palette,
    )
    token = db.create_session(user["id"])
    return {"success": True, "token": token, "user": user, "is_new_user": is_new}


@app.post("/api/auth/logout")
def auth_logout(authorization: Optional[str] = Header(default=None)):
    token = _extract_bearer(authorization)
    if token:
        db.delete_session(token)
    return {"success": True}


@app.get("/api/auth/me")
def auth_me(user: dict = Depends(require_user)):
    return {"success": True, "user": user}


@app.patch("/api/auth/profile")
def auth_update_profile(payload: ProfileUpdatePayload, user: dict = Depends(require_user)):
    try:
        updated = db.update_user_profile(
            user_id=user["id"],
            name=payload.name,
            avatar_variant=payload.avatar_variant,
            avatar_shape=payload.avatar_shape,
            avatar_palette=payload.avatar_palette,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not updated:
        raise HTTPException(status_code=404, detail="User not found.")
    return {"success": True, "user": updated}


# ============================================================
# SAVED SCANS HISTORY
# ============================================================

@app.get("/api/history")
def history_list(user: dict = Depends(require_user)):
    return {"success": True, "items": db.list_scans(user["id"])}


@app.get("/api/history/{scan_id}")
def history_detail(scan_id: int, user: dict = Depends(require_user)):
    item = db.get_scan(user["id"], scan_id)
    if not item:
        raise HTTPException(status_code=404, detail="Saved scan not found.")
    return {"success": True, "item": item}


@app.delete("/api/history/{scan_id}")
def history_delete(scan_id: int, user: dict = Depends(require_user)):
    if not db.delete_scan(user["id"], scan_id):
        raise HTTPException(status_code=404, detail="Saved scan not found.")
    return {"success": True, "deleted_id": scan_id}


# ============================================================
# PROTECTED X-RAY PREDICTION (Auto-saves to SQLite)
# ============================================================

@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Form("ensemble"),
    explain: bool = Form(True),
    user: dict = Depends(require_user),
):
    if not engine.ready:
        raise HTTPException(
            503,
            "No model weights found. Put resnet50.pth, vgg19.pth, efficientnet_b1.pth and "
            "mobilenet_v2.pth in a 'models' folder or set LUNGGUARD_MODELS.",
        )
    if model != "ensemble" and model not in WEIGHTS:
        raise HTTPException(400, f"Unknown model '{model}'.")
    if model != "ensemble" and model not in engine.models:
        raise HTTPException(400, f"Weights for '{model}' are not loaded.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Exception):
        raise HTTPException(415, "That file could not be read as an image. Use JPG, PNG, BMP or WebP.")
    if min(img.size) < 32:
        raise HTTPException(422, "Image is too small to analyse.")

    result = await run_in_threadpool(engine.predict, img, model, explain)

    if result.get("is_valid_xray") is not False:
        try:
            image_url, heatmap_url = _save_upload_files(data, file.filename or "xray.png", result.get("heatmap"))
            saved = db.save_scan(
                user_id=user["id"],
                filename=file.filename or "xray.png",
                result=result,
                image_url=image_url,
                heatmap_url=heatmap_url,
            )
            result["saved_id"] = saved["id"]
            result["image_url"] = image_url
        except Exception as exc:
            print(f"[lungguard] warning: could not save scan history: {exc}")

    return result


# ============================================================
# CLEAN URL ROUTES
# ============================================================

@app.get("/")
def route_index():
    return FileResponse(FRONT / "index.html")

@app.get("/index.html")
def route_index_html():
    return FileResponse(FRONT / "index.html")

@app.get("/analyze")
def route_analyze():
    return FileResponse(FRONT / "analyze.html")

@app.get("/analyze.html")
def route_analyze_html():
    return FileResponse(FRONT / "analyze.html")

@app.get("/models")
def route_models():
    return FileResponse(FRONT / "models.html")

@app.get("/models.html")
def route_models_html():
    return FileResponse(FRONT / "models.html")

@app.get("/results")
def route_results():
    return FileResponse(FRONT / "results.html")

@app.get("/results.html")
def route_results_html():
    return FileResponse(FRONT / "results.html")

@app.get("/method")
def route_method():
    return FileResponse(FRONT / "method.html")

@app.get("/method.html")
def route_method_html():
    return FileResponse(FRONT / "method.html")

@app.get("/login")
def route_login():
    return FileResponse(FRONT / "login.html")

@app.get("/login.html")
def route_login_html():
    return FileResponse(FRONT / "login.html")

@app.get("/account")
def route_account():
    return FileResponse(FRONT / "account.html")

@app.get("/account.html")
def route_account_html():
    return FileResponse(FRONT / "account.html")


app.mount("/", StaticFiles(directory=FRONT, html=True), name="site")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"\n  LungGuard running at http://localhost:{port}\n")
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=port)
