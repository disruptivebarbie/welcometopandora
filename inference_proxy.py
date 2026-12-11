"""Serve the public hackathon inference route through the production API."""

import http.client
import json
import os
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PUBLIC_PATH = "/api/hackathon/infer"
MAX_INPUT = 64 * 1024
MAX_OUTPUT = 8192
SLOT = threading.BoundedSemaphore(16)
BEARER = re.compile(r"Bearer [A-Za-z0-9_-]{43}", re.IGNORECASE | re.ASCII)


def finite_f32(value):
    return type(value) in (int, float) and abs(value) <= 3.4028234663852886e38


def valid_input(value):
    if not isinstance(value, dict) or value.keys() - {"x", "manifest_hash"}:
        return False
    features = value.get("x")
    manifest = value.get("manifest_hash")
    return (
        isinstance(features, list)
        and 1 <= len(features) <= 4096
        and all(finite_f32(feature) for feature in features)
        and (manifest is None or isinstance(manifest, str)
             and len(manifest.encode("utf-8")) <= 128)
    )


def predict(payload, authorization, origin):
    headers = {"Content-Type": "application/json", "Authorization": authorization}
    connection = http.client.HTTPSConnection(origin.hostname, origin.port, timeout=50)
    try:
        connection.request("POST", PUBLIC_PATH, body=payload, headers=headers)
        response = connection.getresponse()
        if response.status in (401, 410, 422, 429, 503):
            body = response.read(MAX_OUTPUT + 1)
            error = None
            if len(body) <= MAX_OUTPUT:
                value = json.loads(body)
                if isinstance(value, dict):
                    error = value.get("error")
            allowed = {
                401: {"invalid_token"},
                410: {"demo_closed"},
                422: {"worker_rejected_input"},
                429: {"worker_busy", "token_exhausted"},
                503: {"token_unavailable"},
            }
            if isinstance(error, str) and error in allowed[response.status]:
                return response.status, {"error": error}
            return 502, {"error": "invalid_worker_response"}
        if response.status != 200:
            return 502, {"error": "worker_unavailable"}
        body = response.read(MAX_OUTPUT + 1)
        if len(body) > MAX_OUTPUT:
            return 502, {"error": "invalid_worker_response"}
        value = json.loads(body)
        if not isinstance(value, dict):
            return 502, {"error": "invalid_worker_response"}
        result = {key: value.get(key) for key in (
            "mean", "variance", "per_latent_mean", "per_latent_variance", "latency_us"
        )}
        if (
            all(finite_f32(result[key]) for key in ("mean", "variance"))
            and all(isinstance(result[key], list) and len(result[key]) == 8
                    and all(finite_f32(item) for item in result[key])
                    for key in ("per_latent_mean", "per_latent_variance"))
            and type(result["latency_us"]) is int
            and 0 <= result["latency_us"] < 2**64
        ):
            return 200, result
        return 502, {"error": "invalid_worker_response"}
    except (ValueError, RecursionError):
        return 502, {"error": "invalid_worker_response"}
    except TimeoutError:
        return 504, {"error": "worker_timeout"}
    except (OSError, http.client.HTTPException):
        return 502, {"error": "worker_unavailable"}
    finally:
        connection.close()


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def reply(self, status, value):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/healthz":
            self.reply(200, {"status": "ok"})
        elif self.path == PUBLIC_PATH:
            self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)
        else:
            self.reply(404, {"error": "not_found"})

    def do_OPTIONS(self):
        if self.path != PUBLIC_PATH:
            self.reply(404, {"error": "not_found"})
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.end_headers()

    def do_POST(self):
        if self.path != PUBLIC_PATH:
            self.reply(404, {"error": "not_found"})
            return
        authorizations = self.headers.get_all("Authorization", [])
        if len(authorizations) != 1 or not BEARER.fullmatch(authorizations[0]):
            self.reply(401, {"error": "invalid_token"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1:
            self.reply(400, {"error": "invalid_request_length"})
            return
        try:
            length = int(lengths[0])
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_INPUT:
            self.reply(413 if length > MAX_INPUT else 400, {"error": "invalid_request_length"})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "expected_json"})
            return
        try:
            payload = self.rfile.read(length)
            valid = len(payload) == length and valid_input(json.loads(payload))
        except (ValueError, RecursionError):
            valid = False
        if not valid:
            self.reply(400, {"error": "invalid_input"})
            return
        if not SLOT.acquire(blocking=False):
            self.reply(429, {"error": "worker_busy"})
            return
        try:
            status, result = predict(payload, authorizations[0], self.server.api_origin)
        finally:
            SLOT.release()
        self.reply(status, result)


if __name__ == "__main__":
    origin = urlsplit(os.environ["HACKATHON_API_ORIGIN"])
    if (origin.scheme != "https" or not origin.hostname or origin.username is not None
            or origin.path not in ("", "/") or origin.query or origin.fragment
            or (origin.port is not None and not 1 <= origin.port <= 65535)):
        raise ValueError("HACKATHON_API_ORIGIN must be an HTTPS origin")
    with ThreadingHTTPServer(("0.0.0.0", 8080), Handler) as server:
        server.api_origin = origin
        server.serve_forever()
