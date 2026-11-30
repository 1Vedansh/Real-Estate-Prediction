"""Loopback web UI for the fitted Cook County estimator."""
import argparse
import json
import math
import mimetypes
import sys
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
import pandas as pd
from valuation import ROOT, load_bundle, predict

CODES = ("Property Class", "Town Code", "Neighborhood Code")
NUMBERS = ("Building Square Feet", "Land Square Feet", "Bedrooms", "Rooms", "Age", "Sale Year", "Sale Month")
STATIC = {"/": "index.html", "/studio.css": "studio.css", "/studio.js": "studio.js", "/skyline.js": "skyline.js"}


class Studio:
    def __init__(self, model_dir=ROOT / "model"):
        self.bundle = load_bundle(model_dir / "winner.joblib")
        self.examples = json.loads((model_dir / "examples.json").read_text())
        self.factor = math.exp(json.loads((model_dir / "calibration.json").read_text())["absolute_log_gap_p95"])
        names = self.bundle["categories"]
        categories = self.bundle["encoder"].named_transformers_["categories"].categories_
        self.codes = {key: sorted((str(v) for v in categories[names.index(key)] if v != "Missing"),
                                  key=lambda v: (len(v), v)) for key in CODES}

    def catalog(self):
        return {"codes": self.codes, "examples": [{key: row[key] for key in (*CODES, *NUMBERS, "Actual")}
                                                  for row in self.examples]}

    def calculate(self, request):
        index = request.get("example")
        if index is not None and (type(index) is not int or not 0 <= index < len(self.examples)):
            raise ValueError("Choose a listed example.")
        base = self.examples[index] if index is not None else {}
        prop = dict(base)
        fields = request.get("fields")
        if not isinstance(fields, dict):
            raise ValueError("Enter the property details.")
        for key in CODES:
            if fields.get(key) not in self.codes[key]:
                raise ValueError(f"Choose a valid {key.lower()}.")
            prop[key] = fields[key]
        for key in NUMBERS:
            value = fields.get(key)
            if value is None or value == "":
                prop[key] = None
                continue
            number = float(value)
            if not math.isfinite(number) or number < 0 or not number.is_integer():
                raise ValueError(f"{key} must be a non-negative whole number.")
            if key.endswith("Square Feet") and number == 0:
                raise ValueError(f"{key} must be positive or blank.")
            prop[key] = number
        if prop["Sale Year"] not in range(2013, 2020) or prop["Sale Month"] not in range(1, 13):
            raise ValueError("Choose a month and a year between 2013 and 2019.")
        if prop["Bedrooms"] is not None and prop["Rooms"] is not None and prop["Bedrooms"] > prop["Rooms"]:
            raise ValueError("Total rooms must include all bedrooms.")
        actual = request.get("observed")
        if actual not in (None, ""):
            actual = float(actual)
            if not math.isfinite(actual) or actual <= 1:
                raise ValueError("Observed sale price must exceed $1.")
        else:
            actual = None
        value = float(predict(self.bundle, pd.DataFrame([prop], columns=self.bundle["features"]))[0])
        low, high = value / self.factor, value * self.factor
        return {"estimate": value, "low": low, "high": high, "actual": actual,
                "flag": None if actual is None else not low <= actual <= high,
                "original": base.get("Predicted")}


class Handler(BaseHTTPRequestHandler):
    def send_content(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def reply(self, status, data):
        self.send_content(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        if self.path == "/api/catalog":
            self.reply(200, self.server.studio.catalog())
        elif self.path in STATIC:
            file = ROOT / "ui" / STATIC[self.path]
            self.send_content(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "text/plain")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/predict":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Use a JSON prediction request."})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a property record.")
            result = self.server.studio.calculate(data)
        except (ValueError, TypeError, OverflowError) as exc:
            return self.reply(400, {"error": str(exc)})
        self.reply(200, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model", help="Directory containing the model, calibration and examples")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.studio = Studio(args.model_dir)
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"The estimator is ready at {address}\nPress Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
