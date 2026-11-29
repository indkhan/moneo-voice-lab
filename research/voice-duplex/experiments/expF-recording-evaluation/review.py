"""Listen to private clips, save verbatim references, and export one speaker split."""

import argparse
import io
import json
import sqlite3
import tempfile
import wave
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from score_reading import dist, words


HERE = Path(__file__).resolve().parent
DEFAULT_AUDIO = HERE.parents[3] / "audio"
SPLITS = ("train", "dev", "test")
KINDS = ("unspecified", "single request", "conversation", "overlap", "free talk", "other")
STATES = ("pending", "verified", "excluded")
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


class StaleReview(Exception):
    pass


class Corpus:
    def __init__(self, root, splits):
        self.root = root.resolve()
        self.splits = tuple(splits)
        manifest = json.loads((root / "manifest.json").read_text("utf-8"))
        if manifest["version"] != 1 or manifest["sample_rate"] != 16_000:
            raise ValueError("Expected a version 1 manifest with 16 kHz audio")
        self.rate = manifest["sample_rate"]
        self.clips = {}
        for rec in manifest["recordings"]:
            if rec["split"] not in self.splits:
                continue
            for index, seg in enumerate(rec["segments"], 1):
                self.clips[seg["id"]] = {
                    **seg, "index": index, "recording": rec["id"], "full_wav": rec["wav"],
                    "file": Path(rec["source"]).name, "speaker": rec["speaker"], "split": rec["split"],
                }
        report = "asr-test.json" if self.splits == ("test",) else "asr.json"
        asr_path = root / "experiments" / report
        self.asr = json.loads(asr_path.read_text("utf-8")) if asr_path.exists() else {}
        matches = root / "experiments" / "reading-matches.json"
        self.matches = json.loads(matches.read_text("utf-8"))["clips"] if matches.exists() else {}
        self.db = root / "reviews.sqlite3"
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS review (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, text TEXT NOT NULL, kind TEXT NOT NULL,
                saw_models INTEGER NOT NULL, revision INTEGER NOT NULL)""")

    def labels(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.row_factory = sqlite3.Row
            return {row["id"]: dict(row) for row in db.execute("SELECT * FROM review")}

    def session(self):
        labels = self.labels()
        hypotheses = self.asr.get("clips", {})
        flags = self.asr.get("flags", {})
        return {
            "rate": self.rate, "kinds": KINDS, "variants": self.asr.get("variants", []),
            "clips": [
                {**{k: clip[k] for k in ("id", "file", "index", "recording", "speaker", "split", "start", "end")},
                 "review": labels.get(cid), "hypotheses": hypotheses.get(cid, {}), "flags": flags.get(cid, []),
                 "candidate": self.matches.get(cid)}
                for cid, clip in self.clips.items()
            ],
        }

    def save(self, review):
        cid = review["id"]
        if cid not in self.clips:
            raise KeyError(cid)
        status, text, kind = review["status"], review["text"].strip(), review["kind"]
        seen, revision = review["saw_models"], review["revision"]
        if (status not in STATES or kind not in KINDS or type(seen) is not bool or
                type(revision) is not int or revision < 0 or (status == "verified" and not text)):
            raise ValueError("A verified clip needs a transcript. Check the review fields.")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT revision FROM review WHERE id = ?", (cid,)).fetchone()
            if revision != (old[0] if old else 0):
                raise StaleReview("This clip changed in another session. Reload before saving.")
            db.execute("INSERT OR REPLACE INTO review VALUES (?, ?, ?, ?, ?, ?)",
                       (cid, status, text, kind, seen, revision + 1))
        return dict(id=cid, status=status, text=text, kind=kind, saw_models=seen, revision=revision + 1)

    def audio(self, cid, context):
        clip = self.clips[cid]
        path = (self.root / clip["full_wav" if context else "wav"]).resolve()
        if not path.is_relative_to(self.root) or path.suffix.lower() != ".wav":
            raise ValueError("Invalid prepared audio path")
        if not context:
            return path.read_bytes()
        with wave.open(str(path), "rb") as source:
            start = max(0, clip["start"] - 3 * self.rate)
            end = min(source.getnframes(), clip["end"] + 3 * self.rate)
            source.setpos(start)
            data = source.readframes(end - start)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as out:
                out.setparams(source.getparams())
                out.writeframes(data)
        return buf.getvalue()

    def verified(self):
        labels = self.labels()
        for cid, clip in self.clips.items():
            label = labels.get(cid)
            if label and label["status"] == "verified":
                yield clip, label

    def export(self, split):
        dest = self.root / "exports" / f"{split}.jsonl"
        dest.parent.mkdir(exist_ok=True)
        count = 0
        temp = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, mode="w", encoding="utf-8")
        try:
            with temp as out:
                for clip, label in self.verified():
                    if clip["split"] != split:
                        continue
                    row = {k: clip[k] for k in ("id", "speaker", "recording", "split", "start", "end")}
                    row.update(audio=clip["wav"], sample_rate=self.rate, text=label["text"],
                               kind=label["kind"], saw_models=bool(label["saw_models"]))
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
            Path(temp.name).replace(dest)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        return count

    def scores(self):
        variants = self.asr.get("variants", [])
        reviewed = list(self.verified())
        totals = {name: 0 for name in variants}
        count = word_count = 0
        for clip, label in reviewed:
            hyps = self.asr.get("clips", {}).get(clip["id"], {})
            ref = words(label["text"])
            if not variants or not ref or any(name not in hyps for name in variants):
                continue
            for name in variants:
                totals[name] += dist(ref, words(hyps[name]))
            word_count += len(ref)
            count += 1
        return {"verified_clips": len(reviewed), "paired_clips": count, "reference_words": word_count,
                "wer_percent": {k: round(100 * errors / word_count, 2) if word_count else None
                                for k, errors in totals.items()}}


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Clip identifiers and review requests stay out of terminal logs.

    def respond(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; "
                         "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json(self, data, status=200):
        self.respond(json.dumps(data).encode(), "application/json", status)

    def local_request(self):
        host = self.headers.get("Host", "")
        port = self.server.server_port
        if (host not in (f"127.0.0.1:{port}", f"localhost:{port}") or
                self.headers.get("Origin", f"http://{host}") != f"http://{host}"):
            self.json({"error": "Open this review server on loopback."}, 403)
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        target = urlsplit(self.path)
        if target.path in ASSETS:
            file, mime = ASSETS[target.path]
            self.respond((HERE / "review" / file).read_bytes(), mime + "; charset=utf-8")
        elif target.path == "/api/session":
            # A page reload picks up newly prepared clips and newly completed model runs.
            current = self.server.corpus
            corpus = Corpus(current.root, current.splits)
            self.server.corpus = corpus
            self.json(corpus.session())
        elif target.path == "/api/audio":
            query = parse_qs(target.query)
            try:
                audio = self.server.corpus.audio(query["id"][0], query.get("context") == ["1"])
            except (KeyError, OSError, ValueError, wave.Error):
                self.json({"error": "Audio unavailable for this clip."}, 404)
            else:
                self.respond(audio, "audio/wav")
        else:
            self.json({"error": "Unknown resource"}, 404)

    def do_POST(self):
        if not self.local_request():
            return
        if self.path != "/api/review":
            return self.json({"error": "Unknown resource"}, 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 64_000:
                raise ValueError("Expected one JSON review")
            saved = self.server.corpus.save(json.loads(self.rfile.read(length)))
        except StaleReview as error:
            self.json({"error": str(error)}, 409)
        except (KeyError, ValueError, TypeError, AttributeError):
            self.json({"error": "Invalid clip or review. A verified transcript must contain text."}, 400)
        else:
            self.json(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Private corpus root")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Open the local listening and labeling interface")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--split", choices=SPLITS, help="Default includes train and dev")
    for command in ("export", "score"):
        cmd = commands.add_parser(command)
        cmd.add_argument("--split", choices=SPLITS, required=True)
    args = parser.parse_args()
    if not (args.audio / "manifest.json").is_file():
        parser.error("Run prepare_corpus.py to create audio/manifest.json first.")
    corpus = Corpus(args.audio, [args.split] if args.split else ("train", "dev"))
    if args.command == "export":
        print(f"Exported {corpus.export(args.split)} verified clips to exports/{args.split}.jsonl")
    elif args.command == "score":
        print(json.dumps(corpus.scores(), indent=2))
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler) as server:
            server.corpus = corpus
            print(f"Recording review at http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
