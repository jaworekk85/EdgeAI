"""Headless virtual camera plus native Wi-Fi/HTTP to a loopback-only collector."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import http.server
import io
import json
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path


def image_receipt(body: bytes, index: int) -> dict:
    from PIL import Image

    with Image.open(io.BytesIO(body)) as image:
        image.load()
        if image.format != "JPEG" or image.size != (640, 360):
            raise ValueError("unexpected uploaded image format/dimensions")
    return {
        "sequence": index,
        "bytes": len(body),
        "crc": zlib.crc32(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "width": 640,
        "height": 360,
    }


def browser_html(relay_url: str) -> str:
    template = Path(__file__).with_name("esp32_system_web.html").read_text(encoding="utf-8")
    return template.replace("RELAY_URL", json.dumps(relay_url))


def run(workspace: Path, study_path: Path) -> None:
    w = workspace.resolve()
    study = (w / study_path).resolve()
    if not study.is_relative_to(w) or (study / "complete.json").exists():
        raise ValueError("new workspace study required")
    protocol = json.loads((study / "protocol.json").read_text())
    root = w / protocol["plan"]["tool_root"]
    attempt = study / ("system_attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    attempt.mkdir()
    shutil.copyfile(Path(__file__), attempt / "browser_driver.py")
    web = attempt / "web"
    web.mkdir()
    vendor = root / "emulator/esp-emu-1.4.0-wasm/www"
    shutil.copytree(vendor / "pkg", web / "pkg")
    shutil.copytree(vendor / "vendor", web / "vendor")
    for name in ("cosim.js", "part-worker.js", "ov2640.wasm"):
        shutil.copyfile(vendor / name, web / name)
    shutil.copyfile(study / "project/build/merged-binary.bin", web / "firmware.bin")
    for i in range(2):
        shutil.copyfile(study / "fixtures" / f"frame_{i}.rgb", web / f"frame_{i}.rgb")
    receipts, attempts = {"status": {}, "image": {}}, []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(web), **kwargs)

        def log_message(self, *_):
            pass

        def do_POST(self):
            match = re.fullmatch(r"/(status|image)/([01])", self.path)
            length = int(self.headers.get("Content-Length", "0"))
            if not match or not 0 < length <= 262144:
                self.send_error(400)
                return
            kind, key = match.groups()
            body = self.rfile.read(length)
            entry = {
                "kind": kind,
                "sequence": int(key),
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
            # One real HTTP503 after receiving the body; firmware must retry same bytes.
            reject = (
                kind == "image"
                and key == "0"
                and not any(e["kind"] == "image" and e["sequence"] == 0 for e in attempts)
            )
            entry["status"] = 503 if reject else 201
            if not reject:
                value = image_receipt(body, int(key)) if kind == "image" else json.loads(body)
                if key in receipts[kind]:
                    self.send_error(409)
                    return
                receipts[kind][key] = value
                (
                    attempt / f"received_{kind}_{key}.{'jpg' if kind == 'image' else 'json'}"
                ).write_bytes(body)
            attempts.append(entry)
            (attempt / "receipts.json").write_text(
                json.dumps({"received": receipts, "attempts": attempts}, indent=2)
            )
            self.send_response(entry["status"])
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 8070), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        relay_port = sock.getsockname()[1]
    token = secrets.token_urlsafe(24)
    relay_url = f"ws://127.0.0.1:{relay_port}/?token={token}"
    (web / "system.html").write_text(browser_html(relay_url), encoding="utf-8")
    relay_exe = next((root / "relay").rglob("esp-emu-relay.exe"))
    relay_log = (attempt / "relay.log").open("x", encoding="utf-8")
    relay = subprocess.Popen(
        [
            str(relay_exe),
            "--port",
            str(relay_port),
            "--bind",
            "127.0.0.1",
            "--token",
            token,
            "--allow-private",
            "--allow-port",
            "8070",
            "--allow-origin",
            "http://127.0.0.1:8070",
        ],
        stdout=relay_log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    profile = root / "browser_profiles" / attempt.name
    profile.parent.mkdir(exist_ok=True)
    log = (attempt / "browser_stderr.log").open("x", encoding="utf-8")
    edge = subprocess.Popen(
        [
            "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--remote-debugging-port=0",
            "--user-data-dir=" + str(profile),
            "http://127.0.0.1:8070/system.html",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    started = time.monotonic()

    async def monitor():
        try:
            import websockets
        except ImportError:
            sys.path.insert(0, str(root / "python/Lib/site-packages"))
            import websockets

        port_file = profile / "DevToolsActivePort"
        for _ in range(120):
            if port_file.exists():
                break
            if edge.poll() is not None:
                raise RuntimeError("browser exited")
            await asyncio.sleep(0.5)
        port = int(port_file.read_text().splitlines()[0])
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list") as response:
            page = next(t for t in json.load(response) if "system.html" in t.get("url", ""))
        async with websockets.connect(
            page["webSocketDebuggerUrl"], max_size=32 * 1024 * 1024
        ) as ws:
            counter, last, last_print = 0, 0, 0
            with (attempt / "uart.log").open("x", encoding="utf-8") as uart:
                while time.monotonic() - started < 900:
                    counter += 1
                    await ws.send(
                        json.dumps(
                            {
                                "id": counter,
                                "method": "Runtime.evaluate",
                                "params": {
                                    "expression": "JSON.stringify(window.systemProbe)",
                                    "returnByValue": True,
                                },
                            }
                        )
                    )
                    while True:
                        response = json.loads(await ws.recv())
                        if response.get("id") == counter:
                            break
                    raw = response.get("result", {}).get("result", {}).get("value")
                    if raw:
                        state = json.loads(raw)
                        text = state.get("uart", "")
                        uart.write(text[last:])
                        uart.flush()
                        last = len(text)
                        if time.monotonic() - last_print > 20:
                            print(
                                "System",
                                state["status"],
                                "frames",
                                text.count("SYS_RESULT"),
                                "host_s",
                                round(time.monotonic() - started),
                                flush=True,
                            )
                            last_print = time.monotonic()
                        if state["status"] in ("done", "error"):
                            state.pop("uart", None)
                            state["host_elapsed_s"] = time.monotonic() - started
                            (attempt / "browser_result.json").write_text(
                                json.dumps(state, indent=2)
                            )
                            print(json.dumps(state), flush=True)
                            return
                    await asyncio.sleep(1)
                raise TimeoutError("host watchdog, not MCU timing")

    try:
        asyncio.run(monitor())
    finally:
        for process in (edge, relay):
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        server.shutdown()
        server.server_close()
        log.close()
        relay_log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    run(Path.cwd(), args.study)
