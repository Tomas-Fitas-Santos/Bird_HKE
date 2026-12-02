"""Run a private browser-based review app on localhost (standard library only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import secrets
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .core import FrameResolver, build_candidates, accepted_runs, atomic_json, export_runs


class Review:
    def __init__(self, dataset, frames_root, state, output):
        self.dataset = Path(dataset).resolve()
        annotation = self.dataset / "annot" / "ebird.json"
        raw = annotation.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        rows = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(rows, list):
            raise ValueError("ebird.json must be a BirdGaze annotation list")
        print(f"Indexing {len(rows):,} source annotations...", flush=True)
        self.clips, self.issues = build_candidates(rows, FrameResolver(dataset, frames_root).resolve)
        self.by_id = {c["id"]: c for c in self.clips}
        self.state = Path(state).resolve()
        self.output = Path(output).resolve()
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(24)
        self.decisions = {}
        # A different annotation file, frame mapping, or candidate policy must not
        # silently reuse prior decisions.
        self.fingerprint = hashlib.sha256((self.digest + "\n" +
            "\n".join(c["id"] for c in self.clips)).encode()).hexdigest()
        if self.state.exists():
            saved = json.loads(self.state.read_text(encoding="utf-8"))
            if saved.get("fingerprint") != self.fingerprint:
                raise ValueError("Review state does not match these candidates. Use a separate --state file.")
            self.decisions = saved["decisions"]
        print(f"{len(self.clips):,} eligible blocks; exclusions: {self.issues}", flush=True)

    def summary(self):
        with self.lock:
            runs = accepted_runs(self.clips, self.decisions)
            return {"clips": [{**{k: c[k] for k in ("id", "video", "directory", "start", "end")},
                               "status": self.decisions.get(c["id"], {}).get("status", "pending"),
                               "reason": self.decisions.get(c["id"], {}).get("reason", "")}
                              for c in self.clips],
                    "issues": self.issues, "accepted_runs": len(runs),
                    "accepted_frames": sum(r["end"] - r["start"] + 1 for r in runs),
                    "token": self.token}

    def detail(self, cid):
        clip = self.by_id[cid]
        return {"id": cid, "frames": [{"index": f["index"],
            "joints": f["row"]["joints"], "vis": f["row"]["joints_vis"],
            "bbox": f["row"]["bbox"]} for f in clip["frames"]]}

    def decide(self, cid, status, reason):
        if cid not in self.by_id or status not in {"accepted", "rejected", "pending"}:
            raise ValueError("Invalid decision")
        with self.lock:
            next_decisions = dict(self.decisions)
            if status == "pending":
                next_decisions.pop(cid, None)
            else:
                next_decisions[cid] = {"status": status, "reason": str(reason)[:2000],
                    "reviewed_at_utc": datetime.now(timezone.utc).isoformat()}
            atomic_json(self.state, {"fingerprint": self.fingerprint,
                         "annotation_sha256": self.digest, "decisions": next_decisions})
            self.decisions = next_decisions
            return self.summary()


def handler_for(review):
    html = Path(__file__).with_name("index.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, data, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def reply(self, obj, status=200):
            self.send_bytes(json.dumps(obj, ensure_ascii=False).encode(), "application/json", status)

        def do_GET(self):
            try:
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if url.path == "/":
                    self.send_bytes(html, "text/html; charset=utf-8")
                elif url.path == "/api/state":
                    self.reply(review.summary())
                elif url.path == "/api/clip":
                    self.reply(review.detail(query["id"][0]))
                elif url.path == "/frame":
                    cid = query["id"][0]
                    i = int(query["i"][0])
                    if not 0 <= i < 30:
                        raise ValueError("Invalid frame")
                    path = Path(review.by_id[cid]["frames"][i]["path"])
                    self.send_bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/jpeg")
                else:
                    self.reply({"error": "Not found"}, 404)
            except (KeyError, ValueError, OSError) as exc:
                self.reply({"error": str(exc)}, 400)

        def do_POST(self):
            try:
                if self.headers.get("X-Review-Token") != review.token:
                    self.reply({"error": "Invalid session token"}, 403)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 10000:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                if self.path == "/api/decision":
                    self.reply(review.decide(data["id"], data["status"], data.get("reason", "")))
                elif self.path == "/api/export":
                    with review.lock:
                        self.reply(export_runs(review.output, review.clips, review.decisions, review.digest))
                else:
                    self.reply({"error": "Not found"}, 404)
            except (KeyError, ValueError, OSError, TypeError) as exc:
                self.reply({"error": str(exc)}, 400)

        def log_message(self, fmt, *args):
            if not self.path.startswith("/frame?"):
                super().log_message(fmt, *args)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--frames-root", type=Path, help="Optional original source frames root")
    parser.add_argument("--state", type=Path, help="Persistent review decisions JSON")
    parser.add_argument("--output", type=Path, help="Export root")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    state = args.state or args.dataset / "video_review" / "decisions.json"
    output = args.output or args.dataset / "video_review" / "accepted"
    review = Review(args.dataset, args.frames_root, state, output)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(review)) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Open {url}\nReview decisions: {state}\nExports: {output}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nReview closed; completed decisions were saved.", flush=True)


if __name__ == "__main__":
    main()
