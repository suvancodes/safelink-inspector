"""Vercel entry point for the SafeLink Inspector API and web UI."""

from __future__ import annotations

import ipaddress
import socket
import sys
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
from flask import Flask, jsonify, request

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from feature_extractor import FEATURES, extract_features_from_url, normalize_input_url
from NetworkSecurity.utils.ml_utils.model.estimator import NetworkModel


app = Flask(__name__)
MODEL_PATH = ROOT_DIR / "final_model" / "model.pkl"
PREPROCESSOR_PATH = ROOT_DIR / "final_model" / "preprocessor.pkl"


@lru_cache(maxsize=1)
def load_model() -> NetworkModel:
    """Load the model once per warm Vercel function instance."""
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return NetworkModel(model=model, preprocessor=preprocessor)


def prediction_label(prediction: object) -> str:
    return "Legitimate" if int(float(prediction)) == 1 else "Phishing"


def _is_public_scan_target(url: str) -> bool:
    """Reject local/private targets before the public URL scanner fetches them."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.hostname.lower() in {"localhost", "localhost.localdomain"}:
        return False

    try:
        addresses = {
            result[4][0]
            for result in socket.getaddrinfo(parsed.hostname, parsed.port or 443)
        }
        return bool(addresses) and all(not ipaddress.ip_address(address).is_private for address in addresses)
    except (OSError, ValueError):
        return False


def _analyze_url(url: str) -> dict:
    normalized_url = normalize_input_url(url)
    if len(normalized_url) > 2048:
        raise ValueError("The URL must be 2,048 characters or fewer.")
    if not _is_public_scan_target(normalized_url):
        raise ValueError("Enter a valid public HTTP or HTTPS URL.")

    features, reasons, scan_meta = extract_features_from_url(normalized_url, FEATURES)
    frame = pd.DataFrame([features], columns=FEATURES)
    prediction = load_model().predict(frame)[0]
    label = prediction_label(prediction)

    return {
        "label": label,
        "prediction": int(prediction),
        "features": features,
        "reasons": reasons,
        "scan": scan_meta,
    }


@app.get("/api/health")
def health() -> tuple[dict, int]:
    return {"status": "ok", "service": "safelink-inspector"}, 200


@app.post("/api/analyze")
def analyze() -> tuple[dict, int]:
    body = request.get_json(silent=True) or {}
    url = body.get("url")
    if not isinstance(url, str) or not url.strip():
        return {"error": "Send a JSON body containing a non-empty 'url' string."}, 400

    try:
        return jsonify(_analyze_url(url)), 200
    except ValueError as error:
        return {"error": str(error)}, 400
    except Exception:
        app.logger.exception("URL analysis failed")
        return {"error": "Analysis failed. Check the URL and try again."}, 500


@app.get("/")
def home():
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SafeLink Inspector</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; }
    body { max-width: 760px; margin: 0 auto; padding: 48px 20px; background: #080d1b; color: #eef4ff; }
    main { padding: 32px; border: 1px solid #29436d; border-radius: 20px; background: #111a2e; box-shadow: 0 20px 60px #0006; }
    h1 { margin-top: 0; }
    p { color: #b8c7e3; }
    form { display: flex; gap: 10px; margin: 28px 0; }
    input { flex: 1; min-width: 0; padding: 13px; border: 1px solid #49658f; border-radius: 10px; background: #0b1324; color: inherit; }
    button { padding: 13px 18px; border: 0; border-radius: 10px; background: #4f8bf9; color: white; font-weight: 700; cursor: pointer; }
    pre { white-space: pre-wrap; padding: 16px; border-radius: 10px; background: #080d1b; overflow: auto; }
    @media (max-width: 600px) { form { flex-direction: column; } }
  </style>
</head>
<body>
  <main>
    <h1>🛡️ SafeLink Inspector</h1>
    <p>Enter a public URL to inspect phishing-related signals.</p>
    <form id="scan-form">
      <input id="url" type="url" placeholder="https://example.com" required>
      <button type="submit">Analyze URL</button>
    </form>
    <pre id="result">Results will appear here.</pre>
  </main>
  <script>
    const form = document.querySelector('#scan-form');
    const result = document.querySelector('#result');
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      result.textContent = 'Analyzing...';
      try {
        const response = await fetch('/api/analyze', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({url: document.querySelector('#url').value})
        });
        const data = await response.json();
        result.textContent = JSON.stringify(data, null, 2);
      } catch (error) {
        result.textContent = `Request failed: ${error.message}`;
      }
    });
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
