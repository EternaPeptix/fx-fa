#!/usr/bin/env python3
import argparse
import email.utils
import mimetypes
import pathlib
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit


REVISION = "62583b464707ad58848bc2ab066747d8d5b02533"
RANGE_PATTERN = re.compile(r"bytes=(\d*)-(\d*)$")


def fail(message: str) -> None:
    raise SystemExit(f"serve-checkpoint: {message}")


def manifest_paths(path: pathlib.Path) -> set[str]:
    selected: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw_line.split()
        if len(fields) != 2:
            fail(f"invalid manifest line {line_number}")
        relative = pathlib.PurePosixPath(fields[1])
        if relative.is_absolute() or ".." in relative.parts:
            fail(f"unsafe manifest path at line {line_number}")
        if fields[1] in selected:
            fail(f"duplicate manifest path: {fields[1]}")
        selected.add(fields[1])
    if len(selected) != 28:
        fail("checkpoint manifest must contain exactly 28 files")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve only pinned Apodex checkpoint files with byte ranges")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = args.model_dir.resolve()
    manifest = args.manifest.resolve()
    if not model_dir.is_dir() or model_dir.name != REVISION:
        fail("model directory is not the pinned revision")
    allowed = manifest_paths(manifest)
    for relative in allowed:
        candidate = (model_dir / relative).resolve()
        if not candidate.is_file() or model_dir not in candidate.parents:
            fail(f"manifest file is absent or escapes the model directory: {relative}")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def selected_file(self) -> pathlib.Path | None:
            parsed = urlsplit(self.path)
            if parsed.query or parsed.fragment:
                return None
            relative = unquote(parsed.path).lstrip("/")
            if relative not in allowed:
                return None
            candidate = (model_dir / relative).resolve()
            if model_dir not in candidate.parents or not candidate.is_file():
                return None
            return candidate

        def selected_range(self, size: int) -> tuple[int, int] | None:
            header = self.headers.get("Range")
            if header is None:
                return 0, size - 1
            match = RANGE_PATTERN.fullmatch(header.strip())
            if match is None:
                return None
            first, last = match.groups()
            if not first:
                if not last:
                    return None
                length = int(last)
                if length <= 0:
                    return None
                return max(0, size - length), size - 1
            start = int(first)
            end = size - 1 if not last else min(int(last), size - 1)
            if start >= size or start > end:
                return None
            return start, end

        def send_file(self, body: bool) -> None:
            source_path = self.selected_file()
            if source_path is None:
                self.send_error(404)
                return
            size = source_path.stat().st_size
            selected = self.selected_range(size)
            if selected is None:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = selected
            partial = self.headers.get("Range") is not None
            self.send_response(206 if partial else 200)
            content_type = mimetypes.guess_type(source_path.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Last-Modified", email.utils.formatdate(source_path.stat().st_mtime, usegmt=True))
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not body:
                return
            remaining = end - start + 1
            with source_path.open("rb") as source:
                source.seek(start)
                while remaining:
                    block = source.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

        def do_HEAD(self) -> None:
            self.send_file(body=False)

        def do_GET(self) -> None:
            self.send_file(body=True)

    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.daemon_threads = True
    print(
        f"serve-checkpoint: bind={args.bind}:{args.port} revision={REVISION} "
        f"files={len(allowed)} status=READY",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
