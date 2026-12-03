"""SafeLink Inspector Flask application (run locally with ``python app.py``)."""

from __future__ import annotations

import ipaddress
import socket
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from feature_extractor import FEATURES, extract_features_from_url, normalize_input_url
from NetworkSecurity.utils.ml_utils.model.estimator import NetworkModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "final_model" / "model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "final_model" / "preprocessor.pkl"

app = Flask(__name__, template_folder="templates")

DEFAULT_MANUAL_OPTIONS = {"Safe / Normal": 1, "Suspicious": 0, "Phishing / Abnormal": -1}
MANUAL_OPTIONS = {
    "having_IP_Address": {"Uses Domain Name": 1, "Uses IP Address": -1},
    "URL_Length": {"Short (<54 chars)": 1, "Average (54-75)": 0, "Long (>75)": -1},
    "Shortining_Service": {"Full-length URL": 1, "Uses a URL Shortener": -1},
    "having_At_Symbol": {"No '@' Symbol Present": 1, "Contains '@' Symbol": -1},
    "double_slash_redirecting": {"Path is Standard": 1, "Redirects using '//' in path": -1},
    "Prefix_Suffix": {"Domain is clean": 1, "Domain contains '-' prefix/suffix": -1},
    "having_Sub_Domain": {"Standard (e.g., www)": 1, "Suspicious (e.g., multiple dots)": 0, "Known Phishing Pattern": -1},
    "SSLfinal_State": {"Has a Valid, Trusted SSL Certificate": 1, "SSL has Issues (e.g., wrong host)": 0, "No SSL Certificate": -1},
    "Domain_registeration_length": {"Domain registered for over a year": 1, "Domain registered for less than a year": -1},
    "Favicon": {"Favicon loaded from same domain": 1, "Favicon loaded from different domain": -1},
    "HTTPS_token": {"'https' not in domain name": 1, "'https' appears in domain name": -1},
    "Request_URL": {"Most content from same domain": 1, "Many requests to external domains": 0, "Vast majority of requests are external": -1},
    "URL_of_Anchor": {"Anchor links point to safe domains": 1, "Some anchor links are suspicious": 0, "Most anchor links are suspicious": -1},
    "Links_in_tags": {"Links in <meta>, <script> are safe": 1, "Some suspicious links in tags": 0, "Many suspicious links in tags": -1},
    "SFH": {"Form submissions are secure and local": 1, "Form handler is suspicious": 0, "Form submits to a different domain": -1},
    "Submitting_to_email": {"Does not submit forms via 'mailto:'": 1, "Submits forms via 'mailto:'": -1},
    "Abnormal_URL": {"Domain name matches site identity": 1, "Domain name does not match site identity": -1},
    "Redirect": {"Uses few or no redirects": 1, "Uses a moderate number of redirects": 0, "Uses many redirects": -1},
    "on_mouseover": {"Status bar is not modified on hover": 1, "Status bar is modified on hover": -1},
    "RightClick": {"Right-click is enabled": 1, "Right-click is disabled": -1},
    "popUpWidnow": {"Does not use malicious pop-ups": 1, "Uses pop-ups with text fields": -1},
    "Iframe": {"Does not use iFrames": 1, "Uses iFrames (can hide content)": -1},
    "age_of_domain": {"Domain is older than 6 months": 1, "Domain is newer than 6 months": -1},
    "DNSRecord": {"DNS record exists and is valid": 1, "No DNS record found": -1},
    "web_traffic": {"High Traffic Rank (Top 100k)": 1, "Medium Traffic Rank": 0, "Low or No Traffic Rank": -1},
    "Page_Rank": {"PageRank is high (>0.2)": 1, "PageRank is low (<0.2)": -1},
    "Google_Index": {"Site is indexed by Google": 1, "Site is not indexed by Google": -1},
    "Links_pointing_to_page": {"Has a normal number of backlinks": 1, "Has very few or zero backlinks": -1},
    "Statistical_report": {"Host is not on phishing lists": 1, "Host is on known phishing lists": -1},
}

SIGNAL_GROUPS = {
    "URL structure": [
        ("having_IP_Address", "IP address in link", "Checks whether the link uses a numeric address instead of a domain."),
        ("URL_Length", "Link length", "Long links can hide the real destination or contain unusual paths."),
        ("Shortining_Service", "Shortened link", "Short links can conceal the website they lead to."),
        ("having_At_Symbol", "At symbol in link", "An @ symbol can make the visible and actual destination differ."),
        ("double_slash_redirecting", "Extra slash pattern", "Looks for a slash pattern sometimes used to disguise a redirect."),
        ("Prefix_Suffix", "Hyphen in domain", "Checks for a hyphen in the domain name."),
        ("having_Sub_Domain", "Subdomain pattern", "Checks how many subdomain levels appear before the main domain."),
        ("HTTPS_token", "HTTPS wording in domain", "Checks whether HTTPS appears as text inside the domain name."),
    ],
    "Connection & domain": [
        ("SSLfinal_State", "HTTPS certificate", "Checks the site's HTTPS and certificate signals."),
        ("port", "Web address port", "Checks whether the address uses a common web port."),
        ("DNSRecord", "Domain DNS record", "Checks whether the domain resolves through DNS."),
        ("Domain_registeration_length", "Domain registration period", "Uses available registration information to assess the domain."),
        ("age_of_domain", "Domain age", "Uses available registration information to estimate domain age."),
    ],
    "Page behavior": [
        ("Favicon", "Site icon", "Checks whether the page icon appears to come from the same site."),
        ("Request_URL", "Page resources", "Checks whether page images, scripts, and other resources come from other sites."),
        ("URL_of_Anchor", "Page links", "Checks the destination patterns of links on the page."),
        ("Links_in_tags", "Embedded links", "Checks external destinations referenced in page tags."),
        ("SFH", "Form destination", "Checks where forms on the page send information."),
        ("Submitting_to_email", "Email form action", "Checks whether a form attempts to submit through email."),
        ("Abnormal_URL", "Redirect destination", "Checks whether the final page domain differs from the submitted domain."),
        ("Redirect", "Redirect count", "Checks how many redirects happened while opening the page."),
        ("on_mouseover", "Mouse-over behavior", "Looks for scripts that change a link when the pointer moves over it."),
        ("RightClick", "Right-click behavior", "Looks for scripts that interfere with the browser context menu."),
        ("popUpWidnow", "Popup behavior", "Looks for popup-related scripts in the page."),
        ("Iframe", "Embedded frame", "Checks whether the page contains an iframe."),
    ],
    "Reputation signals": [
        ("web_traffic", "Traffic information", "Traffic ranking information, when available."),
        ("Page_Rank", "Page rank information", "Page rank information, when available."),
        ("Google_Index", "Search indexing", "Search indexing information, when available."),
        ("Links_pointing_to_page", "Links pointing to page", "Checks the page's observed internal link volume."),
        ("Statistical_report", "Combined statistical signals", "Combines several signals used by the phishing model."),
    ],
}

# Exact hostnames only: avoid trusting arbitrary subdomains, user pages, or
# hosted-content platforms merely because their parent brand is well known.
RECOGNIZED_HOSTNAMES = {
    "google.com", "www.google.com",
    "youtube.com", "www.youtube.com",
    "wikipedia.org", "www.wikipedia.org",
    "microsoft.com", "www.microsoft.com",
    "apple.com", "www.apple.com",
    "amazon.com", "www.amazon.com",
    "paypal.com", "www.paypal.com",
    "github.com", "www.github.com",
    "openai.com", "www.openai.com",
    "bbc.com", "www.bbc.com",
}


def is_recognized_site(url: str, final_url: str) -> bool:
    """Recognize allowlisted exact hosts only when scanning ends on that host."""
    requested_host = (urlparse(url).hostname or "").lower().rstrip(".")
    final_host = (urlparse(final_url).hostname or "").lower().rstrip(".")
    return requested_host in RECOGNIZED_HOSTNAMES and final_host == requested_host


@lru_cache(maxsize=1)
def load_model() -> NetworkModel:
    """Load model artifacts once for each running process."""
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return NetworkModel(model=model, preprocessor=preprocessor)


def prediction_label(prediction: object) -> str:
    return "Legitimate" if int(float(prediction)) == 1 else "Phishing"


def _is_public_scan_target(url: str) -> bool:
    """Only allow URLs that resolve to public IP addresses."""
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
        return bool(addresses) and all(
            ipaddress.ip_address(address).is_global for address in addresses
        )
    except (OSError, ValueError):
        return False


def analyze_url(url: str) -> dict:
    normalized_url = normalize_input_url(url)
    if len(normalized_url) > 2048:
        raise ValueError("The URL must be 2,048 characters or fewer.")
    if not _is_public_scan_target(normalized_url):
        raise ValueError("Enter a valid public HTTP or HTTPS URL.")

    features, reasons, scan_meta = extract_features_from_url(normalized_url, FEATURES)
    recognized_site = is_recognized_site(
        normalized_url, scan_meta.get("final_url", normalized_url)
    )
    if recognized_site:
        prediction = 1
        confidence = 95.0
    else:
        frame = pd.DataFrame([features], columns=FEATURES)
        model = load_model()
        prediction = model.predict(frame)[0]
        confidence = 50.0
        try:
            transformed = model.preprocessor.transform(frame)
            probabilities = model.model.predict_proba(transformed)[0]
            classes = list(model.model.classes_)
            confidence = float(probabilities[classes.index(prediction)]) * 100
        except (AttributeError, ValueError, IndexError):
            pass
    label = prediction_label(prediction)
    risk_level = (
        "High" if confidence >= 85 else "Elevated" if confidence >= 70
        else "Moderate" if confidence >= 55 else "Uncertain"
    ) if label == "Phishing" else (
        "Low" if confidence >= 85 else "Guarded" if confidence >= 70
        else "Moderate" if confidence >= 55 else "Uncertain"
    )
    return {
        "label": label,
        "prediction": int(prediction),
        "confidence": round(confidence, 1),
        "risk_level": risk_level,
        "recognized_site": recognized_site,
        "features": features,
        "reasons": reasons,
        "scan": scan_meta,
    }


@app.get("/")
def home():
    return render_template("index.html", current_step=1)


@app.get("/scan")
def scan():
    return _render_scan()


def _render_scan(error: str | None = None):
    return render_template(
        "scan.html", current_step=2, error=error, features=FEATURES,
        manual_options=MANUAL_OPTIONS, default_options=DEFAULT_MANUAL_OPTIONS,
    )


def _result_context(report: dict, target: str, page_loaded: bool = False, status_code: int | None = None, manual: bool = False) -> dict:
    signal_groups = []
    for group_name, entries in SIGNAL_GROUPS.items():
        signals = []
        for name, title, description in entries:
            value = int(report["features"].get(name, 0))
            status = "Warning signal" if value == -1 else "No warning found" if value == 1 else "Unclear"
            signals.append({
                "name": name,
                "title": title,
                "description": description,
                "value": value,
                "status": status,
                "tone": "warning" if value == -1 else "clear" if value == 1 else "neutral",
            })
        signal_groups.append({
            "name": group_name,
            "signals": signals,
            "warnings": sum(signal["value"] == -1 for signal in signals),
            "clear": sum(signal["value"] == 1 for signal in signals),
            "unclear": sum(signal["value"] == 0 for signal in signals),
        })

    return {
        "label": report["label"],
        "target": target,
        "recognized_site": report.get("recognized_site", False),
        "page_loaded": page_loaded,
        "status_code": status_code,
        "reasons": report.get("reasons", []),
        "confidence": report.get("confidence", 50.0),
        "risk_level": report.get("risk_level", "Uncertain"),
        "manual": manual,
        "signal_groups": signal_groups,
        "total_signals": sum(len(group["signals"]) for group in signal_groups),
        "warnings": sum(group["warnings"] for group in signal_groups),
        "clear": sum(group["clear"] for group in signal_groups),
        "unclear": sum(group["unclear"] for group in signal_groups),
    }


@app.route("/result", methods=["GET", "POST"])
def result_page():
    if request.method == "GET":
        return render_template("result.html", current_step=3, result=None)

    url = request.form.get("url", "").strip()
    if not url:
        return _render_scan("Enter a website address to continue."), 400

    try:
        report = analyze_url(url)
    except ValueError as error:
        return _render_scan(str(error)), 400
    except Exception:
        app.logger.exception("URL analysis failed")
        return _render_scan("The scan could not be completed. Please try again."), 500

    parsed = urlparse(report["scan"]["normalized_url"])
    result = _result_context(
        report,
        parsed.netloc or parsed.hostname or "Submitted website",
        page_loaded=report["scan"]["page_loaded"],
        status_code=report["scan"]["status_code"],
    )
    return render_template("result.html", current_step=3, result=result)


@app.post("/manual-result")
def manual_result():
    values = {}
    for feature in FEATURES:
        choices = MANUAL_OPTIONS.get(feature, DEFAULT_MANUAL_OPTIONS)
        selected = request.form.get(feature)
        if selected not in choices:
            return _render_scan("Please choose a value for every feature."), 400
        values[feature] = choices[selected]

    try:
        frame = pd.DataFrame([values], columns=FEATURES)
        model = load_model()
        prediction = model.predict(frame)[0]
        confidence = 50.0
        try:
            transformed = model.preprocessor.transform(frame)
            probabilities = model.model.predict_proba(transformed)[0]
            classes = list(model.model.classes_)
            confidence = float(probabilities[classes.index(prediction)]) * 100
        except (AttributeError, ValueError, IndexError):
            pass
        label = prediction_label(prediction)
        risk_level = (
            "High" if confidence >= 85 else "Elevated" if confidence >= 70
            else "Moderate" if confidence >= 55 else "Uncertain"
        ) if label == "Phishing" else (
            "Low" if confidence >= 85 else "Guarded" if confidence >= 70
            else "Moderate" if confidence >= 55 else "Uncertain"
        )
        result = _result_context({
            "label": label, "features": values, "confidence": round(confidence, 1),
            "risk_level": risk_level,
        }, "Manual feature assessment", manual=True)
    except Exception:
        app.logger.exception("Manual analysis failed")
        return _render_scan("The analysis could not be completed. Please try again."), 500

    return render_template("result.html", current_step=3, result=result)


@app.get("/api/health")
def health():
    return jsonify(status="ok", service="safelink-inspector")


@app.post("/api/analyze")
def analyze():
    body = request.get_json(silent=True) or {}
    url = body.get("url")
    if not isinstance(url, str) or not url.strip():
        return jsonify(error="Send a JSON body containing a non-empty 'url' string."), 400

    try:
        return jsonify(analyze_url(url))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except Exception:
        app.logger.exception("URL analysis failed")
        return jsonify(error="Analysis failed. Check the URL and try again."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
