"""Run the aggregate Sjögren's baseline explorer on a local HTTP server."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import math
from pathlib import Path
from secrets import compare_digest, token_urlsafe
import sys

import numpy as np
import pandas as pd
import plotly

import common
from src._internal.reports.baseline import artifacts, summaries
from src._internal.reports.baseline.filters import BadQuery, Selection, check

LOCAL = common.PROJECT_ROOT / "src" / "_internal" / "reports" / "baseline"
STATIC = {
    "/": (LOCAL / "index.html", "text/html; charset=utf-8"),
    "/static/report.css": (LOCAL / "static/report.css", "text/css; charset=utf-8"),
    "/static/app.js": (LOCAL / "static/app.js", "text/javascript; charset=utf-8"),
    "/static/plots.js": (LOCAL / "static/plots.js", "text/javascript; charset=utf-8"),
    "/static/plotly.min.js": (Path(plotly.__file__).parent / "package_data/plotly.min.js", "text/javascript; charset=utf-8"),
}
READ_ROUTES = {"/api/health", "/api/manifest"}
POST_ROUTES = {"/api/query", "/api/table", "/api/inspect", "/api/export", "/api/refresh"}


def clean(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def csv_export(summary):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=summary["columns"])
    writer.writeheader()
    for row in summary["rows"]:
        cells = clean(row["cells"])
        # Protect values interpreted as formulae by spreadsheet tools.
        writer.writerow({key: "'" + value if isinstance(value, str) and value.lstrip().startswith(
            ("=", "+", "-", "@")) else value for key, value in cells.items()})
    return buffer.getvalue().encode("utf-8")


class ReportServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, catalog):
        super().__init__(address, Handler)
        port = self.server_address[1]
        self.catalog = catalog
        self.token = token_urlsafe(32)
        self.hosts = {f"{host}:{port}" if port != 80 else host for host in ("localhost", "127.0.0.1")}
        self.assets = {url: (path.read_bytes(), mime) for url, (path, mime) in STATIC.items()}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        # The standard access log includes the request target supplied by the browser.
        pass

    def respond(self, status, body, mime, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, status, data=None, snapshot=None):
        release, state, message = snapshot or self.server.catalog.snapshot()
        body = {"release": release.id if release else None, "status": state, "message": message, **(data or {})}
        try:
            encoded = json.dumps(clean(body), allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
        except (TypeError, ValueError):
            return self.respond(500, b'{"error":"Aggregate response could not be encoded."}', "application/json")
        if len(encoded) > 2_000_000:
            return self.respond(413, b'{"error":"Aggregate response exceeds the local limit."}', "application/json")
        self.respond(status, encoded, "application/json")

    def local(self):
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in self.server.hosts and (origin is None or origin == f"http://{host}"):
            if self.headers.get("Sec-Fetch-Site") in (None, "none", "same-origin"):
                return True
        self.json(403, {"error": "A local same-origin session is required."})
        return False

    def do_GET(self):
        if not self.local():
            return
        if self.path in STATIC:
            self.respond(200, *self.server.assets[self.path])
            return
        snapshot = self.server.catalog.snapshot()
        release = snapshot[0]
        if self.path == "/api/health":
            self.json(200, {"qc": release.qc if release else []}, snapshot)
        elif self.path == "/api/manifest":
            self.json(200, {**(summaries.manifest(release) if release else {}), "csrf": self.server.token}, snapshot)
        else:
            self.json(404, {"error": "Route unavailable."}, snapshot)

    def do_POST(self):
        if not self.local():
            return
        snapshot = self.server.catalog.snapshot()
        release = snapshot[0]
        if self.path not in POST_ROUTES:
            self.json(404, {"error": "Route unavailable."}, snapshot)
            return
        if not compare_digest(self.headers.get("X-Report-CSRF", "").encode(), self.server.token.encode()):
            self.json(403, {"error": "A valid report session is required."}, snapshot)
            return
        self.connection.settimeout(10)
        try:
            length = int(self.headers.get("Content-Length", 0))
            check(self.headers.get_content_type() == "application/json" and 0 < length <= 32768,
                  "A bounded JSON request is required.")
            payload = json.loads(self.rfile.read(length))
            check(isinstance(payload, dict), "A JSON object is required.")
            if self.path == "/api/refresh":
                updated = self.server.catalog.refresh()
                self.json(200 if updated[1] == "ready" else 409, snapshot=updated)
                return
            if release is None:
                self.json(503, {"error": "No validated baseline release is available."}, snapshot)
                return
            if payload.get("release") != release.id:
                self.json(409, {"error": "The report release changed. Reload the manifest."}, snapshot)
                return
            if self.path == "/api/query":
                result = summaries.query(release, payload)
            else:
                selection = Selection(release, payload)
                if self.path == "/api/inspect":
                    field = payload.get("field")
                    catalog = summaries.manifest(release)["fields"]
                    check(isinstance(field, str) and field in catalog and catalog[field]["available"])
                    frame, scope = selection.for_scope("baseline")
                    result = {"field": field, **catalog[field], **scope,
                              "source": "Step 11 official baseline",
                              "groups": summaries.group_summaries(frame, field) if catalog[field]["kind"] != "category"
                              else [{"group": group, **summaries.categorical(subset, field)}
                                    for group, subset in summaries.groups(frame)],
                              "related": [name for name, item in catalog.items()
                                          if item["block"] == catalog[field]["block"] and item["available"] and name != field]}
                else:
                    result = summaries.table(release, selection, payload.get("view", "overall"))
                    if self.path == "/api/export":
                        self.respond(200, csv_export(result), "text/csv; charset=utf-8",
                                     {"Content-Disposition": f'attachment; filename="summary-{release.id[:12]}.csv"',
                                      "X-Report-Release": release.id})
                        return
            self.json(200, result, snapshot)
        except BadQuery as exc:
            self.json(400, {"error": str(exc)}, snapshot)
        except (ValueError, RecursionError, TimeoutError):
            self.json(400, {"error": "Invalid report request."}, snapshot)
        except Exception:
            self.json(500, {"error": "The requested aggregate could not be calculated."}, snapshot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=common.INTEGRATED_BASELINE_PARQUET)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--tables-dir", type=Path, default=common.BLOCKA_TABLES_DIR / artifacts.BASE)
    parser.add_argument("--qc-dir", type=Path, default=common.BLOCKA_QC_DIR / artifacts.BASE)
    parser.add_argument("--followup-tables-dir", type=Path, default=common.BLOCKA_TABLES_DIR / artifacts.FOLLOW)
    parser.add_argument("--followup-analytic-dir", type=Path, default=common.ANALYTIC_DATA_DIR / "blockA" / artifacts.FOLLOW)
    parser.add_argument("--followup-qc-dir", type=Path, default=common.BLOCKA_QC_DIR / artifacts.FOLLOW)
    parser.add_argument("--effective", type=Path, default=common.EFFECTIVE_LONGITUDINAL_PARQUET)
    parser.add_argument("--lab-tables-dir", type=Path, default=common.BLOCKA_TABLES_DIR / artifacts.LAB)
    parser.add_argument("--lab-qc-dir", type=Path, default=common.BLOCKA_QC_DIR / artifacts.LAB)
    parser.add_argument("--lab-plot-data", type=Path, default=common.BLOCKA_INTERMEDIATE_DATA_DIR / artifacts.LAB /
                        "01_labs_longitudinal_plot_data.parquet")
    parser.add_argument("--input-manifest", type=Path, help="Reviewed source lineage and SHA-256 manifest")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    args.provenance = args.provenance or args.baseline.with_suffix(".provenance.json")
    return args


def main(argv=None):
    args = parse_args(argv)
    catalog = artifacts.Catalog(artifacts.paths(args))
    release, state, message = catalog.snapshot()
    if args.validate_only:
        result = {"status": state, "message": message, "release": release.id if release else None}
        if release:
            result.update({"sources": release.hashes, "modules": release.availability,
                           "linked_modules": sorted(release.linked), "linkage": release.linkage, "qc": release.qc})
        print(json.dumps(result, indent=2))
        return 0 if release else 1
    with ReportServer((args.host, args.port), catalog) as server:
        print(f"Sjögren’s baseline explorer at http://{args.host}:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
