"""
tests/test_api.py
-----------------
Automated tests for the BDT Detection REST API.

Run against a live server (local or Docker):
    python tests/test_api.py --url http://localhost:8000

Or with pytest (install httpx first: pip install httpx pytest):
    pytest tests/test_api.py -v
"""

import argparse
import json
import os
import sys
import io
import time
from pathlib import Path
from typing import Optional

# ── Try httpx first (async-capable), fall back to requests ───────────────────
try:
    import httpx as _http_lib
    _USE_HTTPX = True
except ImportError:
    import requests as _http_lib   # type: ignore
    _USE_HTTPX = False

# ── Colour helpers for terminal output ───────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):  print(f"  {GREEN}✔{RESET}  {msg}")
def fail(msg): print(f"  {RED}✘{RESET}  {msg}")
def info(msg): print(f"  {YELLOW}ℹ{RESET}  {msg}")


# ── Tiny synthetic image generator (no test files needed) ────────────────────
def make_jpeg_bytes(color=(120, 80, 40), size=(640, 480)) -> bytes:
    """Create a minimal in-memory JPEG for testing without real test images."""
    from PIL import Image as PILImage
    img = PILImage.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()

def make_png_bytes(color=(50, 150, 200), size=(320, 240)) -> bytes:
    """Create a minimal in-memory PNG for testing."""
    from PIL import Image as PILImage
    img = PILImage.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── HTTP helpers ──────────────────────────────────────────────────────────────
def post_image(url: str, image_bytes: bytes, filename: str, content_type: str):
    """POST an image to /predict and return (status_code, json_body)."""
    if _USE_HTTPX:
        with _http_lib.Client(timeout=60) as client:
            resp = client.post(
                url,
                files={"file": (filename, image_bytes, content_type)},
            )
    else:
        resp = _http_lib.post(
            url,
            files={"file": (filename, image_bytes, content_type)},
            timeout=60,
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw": resp.text}
    return resp.status_code, body


def get(url: str):
    if _USE_HTTPX:
        with _http_lib.Client(timeout=10) as client:
            resp = client.get(url)
    else:
        resp = _http_lib.get(url, timeout=10)
    return resp.status_code, resp.json()


# ── Test cases ────────────────────────────────────────────────────────────────
def run_tests(base_url: str) -> int:
    """
    Run all test cases. Returns number of failures.
    """
    predict_url = f"{base_url}/predict"
    failures = 0

    print(f"\n{BOLD}{'─'*60}{RESET}")
    print(f"{BOLD}BDT Detection API — Test Suite{RESET}")
    print(f"Target: {base_url}")
    print(f"{'─'*60}{RESET}\n")

    # ── Test 1: Health check ──────────────────────────────────────────────
    print(f"{BOLD}[1] Health check  GET /health{RESET}")
    code, body = get(f"{base_url}/health")
    if code == 200 and body.get("status") == "ok":
        ok(f"200 OK — {body}")
    else:
        fail(f"Expected 200 {{status:ok}}, got {code} {body}")
        failures += 1

    # ── Test 2: Root endpoint ─────────────────────────────────────────────
    print(f"\n{BOLD}[2] Root endpoint  GET /{RESET}")
    code, body = get(f"{base_url}/")
    if code == 200 and "endpoints" in body:
        ok(f"200 OK — endpoints listed")
    else:
        fail(f"Got {code} {body}")
        failures += 1

    # ── Test 3: Valid JPEG image ───────────────────────────────────────────
    print(f"\n{BOLD}[3] Valid JPEG upload  POST /predict{RESET}")
    img = make_jpeg_bytes(color=(180, 120, 50))
    code, body = post_image(predict_url, img, "test_taka.jpg", "image/jpeg")
    if code == 200:
        det_count = body.get("total_detected", -1)
        lat = body.get("inference_time_ms", "?")
        ok(f"200 OK — {det_count} detection(s) in {lat} ms")
        _validate_predict_schema(body, failures)
    else:
        fail(f"Got {code}: {body.get('detail', body)}")
        failures += 1

    # ── Test 4: Valid PNG image ────────────────────────────────────────────
    print(f"\n{BOLD}[4] Valid PNG upload  POST /predict{RESET}")
    img = make_png_bytes(color=(80, 160, 200))
    code, body = post_image(predict_url, img, "test_note.png", "image/png")
    if code == 200:
        ok(f"200 OK — {body.get('total_detected')} detection(s)")
    else:
        fail(f"Got {code}: {body.get('detail', body)}")
        failures += 1

    # ── Test 5: Wrong file type (should return 400) ───────────────────────
    print(f"\n{BOLD}[5] Invalid file type (PDF)  → expect 400{RESET}")
    dummy_pdf = b"%PDF-1.4 fake content"
    code, body = post_image(predict_url, dummy_pdf, "document.pdf", "application/pdf")
    if code == 400:
        ok(f"400 Bad Request — {body.get('detail', '')[:80]}")
    else:
        fail(f"Expected 400, got {code}")
        failures += 1

    # ── Test 6: Empty file (should return 400) ────────────────────────────
    print(f"\n{BOLD}[6] Empty file  → expect 400{RESET}")
    code, body = post_image(predict_url, b"", "empty.jpg", "image/jpeg")
    if code == 400:
        ok(f"400 Bad Request — {body.get('detail', '')[:80]}")
    else:
        fail(f"Expected 400, got {code}")
        failures += 1

    # ── Test 7: Custom conf threshold ─────────────────────────────────────
    print(f"\n{BOLD}[7] Custom conf=0.5  POST /predict?conf=0.5{RESET}")
    img = make_jpeg_bytes(color=(200, 170, 100))
    if _USE_HTTPX:
        with _http_lib.Client(timeout=60) as client:
            resp = client.post(
                f"{predict_url}?conf=0.5",
                files={"file": ("taka_high_conf.jpg", img, "image/jpeg")},
            )
    else:
        resp = _http_lib.post(
            f"{predict_url}?conf=0.5",
            files={"file": ("taka_high_conf.jpg", img, "image/jpeg")},
            timeout=60,
        )
    code = resp.status_code
    body = resp.json()
    if code == 200:
        ok(f"200 OK — {body.get('total_detected')} detection(s) at conf≥0.5")
    else:
        fail(f"Got {code}: {body.get('detail', body)}")
        failures += 1

    # ── Test 8: Load test images from disk (if present) ───────────────────
    test_image_dir = Path(__file__).parent / "test_images"
    disk_images = sorted(test_image_dir.glob("*.jpg")) + sorted(test_image_dir.glob("*.png"))
    if disk_images:
        print(f"\n{BOLD}[8] Disk test images ({len(disk_images)} found){RESET}")
        for img_path in disk_images[:5]:   # cap at 5
            with open(img_path, "rb") as f:
                raw = f.read()
            ct = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            code, body = post_image(predict_url, raw, img_path.name, ct)
            if code == 200:
                dets = body.get("detections", [])
                classes = [d.get("class", d.get("class_name", "?")) for d in dets]
                ok(f"{img_path.name}: {len(dets)} detection(s) — {classes}")
            else:
                fail(f"{img_path.name}: {code} — {body.get('detail', body)}")
                failures += 1
    else:
        info("No images in tests/test_images/. Add real Taka note images for full validation.")

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    if failures == 0:
        print(f"{GREEN}{BOLD}All tests passed ✔{RESET}")
    else:
        print(f"{RED}{BOLD}{failures} test(s) failed ✘{RESET}")
    print(f"{'─'*60}\n")

    return failures


def _validate_predict_schema(body: dict, failures: int) -> int:
    """Spot-check the /predict response schema."""
    required = {"status", "filename", "detections", "total_detected", "inference_time_ms"}
    missing = required - body.keys()
    if missing:
        fail(f"Response missing fields: {missing}")
        failures += 1
    for det in body.get("detections", []):
        det_required = {"class_name", "confidence", "bbox"}
        det_missing = det_required - det.keys()
        if det_missing:
            fail(f"Detection missing fields: {det_missing}")
            failures += 1
            break
    return failures


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the BDT Detection API")
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL of the API")
    args = parser.parse_args()

    fails = run_tests(args.url)
    sys.exit(0 if fails == 0 else 1)
