#!/usr/bin/env python3
"""Zero-dependency local WebUI HTTP server for the LingBot-Mono-VO pipeline.

Wraps existing CLI scripts in a single-page browser workspace with:
  * strict action allowlist + ``shell=False`` + path traversal guards
  * exclusive GPU job lock (prevents training + teacher OOM)
  * live log streaming, graceful stop, embedded report/plot previews
  * safe ``configs/camera_calib.yaml`` editor (auto backup ``.yaml.bak``)

Usage:
    python scripts/webui/backend/server.py                       # http://127.0.0.1:8765
    python scripts/webui/backend/server.py --open                # open browser automatically
    python scripts/webui/backend/server.py --host 0.0.0.0 --port 8765   # LAN direct access
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

if not __package__:
    _backend_dir = str(Path(__file__).resolve().parent)
    if _backend_dir not in sys.path:
        sys.path.insert(0, _backend_dir)

try:
    from .actions import build_command
    from .common import (
        ALLOWED_EXTS,
        FRONTEND_DIR,
        MAX_BODY,
        ROOT,
        STATIC_DIR,
        STATIC_EXTS,
        choice,
        safe_rel,
    )
    from .config_io import read_calib, update_calib_yaml
    from .jobs import Job, JobManager
    from .workspace import (
        get_train_acceptance,
        get_train_diagnosis,
        list_shard_rows,
        list_stage_items,
        scan_workspace,
    )
except ImportError:
    from actions import build_command
    from common import (
        ALLOWED_EXTS,
        FRONTEND_DIR,
        MAX_BODY,
        ROOT,
        STATIC_DIR,
        STATIC_EXTS,
        choice,
        safe_rel,
    )
    from config_io import read_calib, update_calib_yaml
    from jobs import Job, JobManager
    from workspace import (
        get_train_acceptance,
        get_train_diagnosis,
        list_shard_rows,
        list_stage_items,
        scan_workspace,
    )

__all__ = [
    "ROOT",
    "FRONTEND_DIR",
    "STATIC_DIR",
    "build_command",
    "read_calib",
    "update_calib_yaml",
    "Job",
    "JobManager",
    "scan_workspace",
    "list_stage_items",
    "list_shard_rows",
    "get_train_acceptance",
    "get_train_diagnosis",
    "make_handler",
    "main",
]

_STATIC_CTYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}


def make_handler(root: Path, manager: JobManager, python_exe: str | None = None):
    root_res = root.resolve()
    frontend_res = FRONTEND_DIR.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n > MAX_BODY:
                raise ValueError("请求体过大")
            data = json.loads((self.rfile.read(n) if n > 0 else b"{}").decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("请求体必须是 JSON 对象")
            return data

        def _serve_frontend(self, rel_asset: str) -> None:
            target = safe_rel(frontend_res, rel_asset, must_exist=True)
            if not target.is_file() or target.suffix.lower() not in STATIC_EXTS:
                self._json(403, {"error": "不允许访问该静态资源"})
                return
            ext = target.suffix.lower()
            ctype = _STATIC_CTYPES.get(ext) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), ctype)

        def _handle(self, fn) -> None:
            try:
                fn()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except KeyError as exc:
                self._json(404, {"error": str(exc)})
            except RuntimeError as exc:
                self._json(409, {"error": str(exc)})
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path, qs = parsed.path, parse_qs(parsed.query)

            def _go() -> None:
                if path in {"/", "/index.html"}:
                    return self._serve_frontend("index.html")
                if path.startswith("/static/"):
                    return self._serve_frontend(unquote(path[len("/static/"):]))
                if path in {"/styles.css", "/app.js"}:
                    return self._serve_frontend(path.lstrip("/"))
                if path == "/api/status":
                    return self._json(200, scan_workspace(root_res))
                if path == "/api/train/status":
                    stage = choice((qs.get("stage") or ["stage1"])[0], {"stage1", "stage2"}, "stage", "stage1")
                    return self._json(200, get_train_acceptance(root_res, stage=stage))
                if path == "/api/train/diagnose":
                    stage = choice((qs.get("stage") or ["stage1"])[0], {"stage1", "stage2"}, "stage", "stage1")
                    return self._json(200, get_train_diagnosis(root_res, stage=stage))
                if path == "/api/stage/items":
                    ds = choice((qs.get("dataset") or ["all"])[0], {"all", "tartanground", "grandtour", "tum_rgbd"}, "dataset", "all")
                    return self._json(200, {"items": list_stage_items(root_res, ds)})
                if path == "/api/shards/items":
                    ds = choice((qs.get("dataset") or ["all"])[0], {"all", "tartanground", "grandtour", "tum_rgbd"}, "dataset", "all")
                    return self._json(200, {"items": list_shard_rows(root_res, ds)})
                if path == "/api/jobs":
                    return self._json(200, {"jobs": manager.list()})
                if path.startswith("/api/jobs/"):
                    return self._json(200, manager.get(path.split("/", 3)[3], since=int((qs.get("since") or ["0"])[0])))
                if path == "/api/config/calib":
                    return self._json(200, read_calib(root_res))
                if path.startswith("/files/"):
                    target = safe_rel(root_res, unquote(path[len("/files/"):]), must_exist=True)
                    if not target.is_file() or target.suffix.lower() not in ALLOWED_EXTS:
                        return self._json(403, {"error": "不允许访问该文件类型"})
                    ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                    if ctype.startswith("text/") or target.suffix.lower() in {".md", ".csv", ".log", ".json"}:
                        ctype += "; charset=utf-8"
                    return self._send(200, target.read_bytes(), ctype)
                self._json(404, {"error": "Not found"})

            self._handle(_go)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path

            def _go() -> None:
                if path == "/api/preview":
                    b = self._read_json()
                    argv, label, gpu = build_command(str(b.get("action") or ""), b.get("params") or {}, root_res, python_exe)
                    return self._json(200, {"cmd": " ".join(argv), "argv": argv, "label": label, "uses_gpu": gpu})
                if path == "/api/jobs/run":
                    b = self._read_json()
                    act = str(b.get("action") or "")
                    argv, label, gpu = build_command(act, b.get("params") or {}, root_res, python_exe)
                    return self._json(201, manager.start(act, label, argv, uses_gpu=gpu).summary())
                if path.startswith("/api/jobs/") and path.endswith("/stop"):
                    return self._json(200, manager.stop(path.split("/")[3]))
                if path.startswith("/api/jobs/") and path.endswith("/delete"):
                    return self._json(200, manager.delete(path.split("/")[3]))
                if path == "/api/config/calib":
                    return self._json(200, update_calib_yaml(root_res, self._read_json()))
                self._json(404, {"error": "Not found"})

            self._handle(_go)

        def do_DELETE(self) -> None:  # noqa: N802
            path = urlparse(self.path).path

            def _go() -> None:
                if path.startswith("/api/jobs/"):
                    return self._json(200, manager.delete(path.split("/", 3)[3]))
                self._json(404, {"error": "Not found"})

            self._handle(_go)

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LingBot-Mono-VO local single-page WebUI.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)

    root_res = args.root.resolve()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(root_res, JobManager(root_res)))
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"[webui] LingBot-Mono-VO Studio -> {url}  (root={root_res})")
    if args.host in {"127.0.0.1", "localhost"}:
        print(f"  SSH 转发: 1) VS Code PORTS 面板打开 {args.port}  2) ssh -N -L {args.port}:127.0.0.1:{args.port} user@服务器IP")
        print(f"  内网直连: python scripts/webui/backend/server.py --host 0.0.0.0 --port {args.port}  ->  http://服务器IP:{args.port}")
    else:
        print(f"  [warn] 已监听 {args.host}:{args.port}（仅建议在可信内网使用）")
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[webui] Shutting down.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
