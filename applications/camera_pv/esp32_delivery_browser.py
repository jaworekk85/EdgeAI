"""Headless virtual camera plus native Wi-Fi/HTTP to a loopback-only collector."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import http.server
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

from applications.camera_pv.esp32_delivery import Receiver


def browser_html(relay_url: str) -> str:
    template = Path(__file__).with_name("esp32_system_web.html").read_text(encoding="utf-8")
    return template.replace("RELAY_URL", json.dumps(relay_url)).replace(
        "fixtures[pending].slice()", "fixtures[pending%2].slice()"
    )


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
    receiver = Receiver(attempt / "receiver.sqlite3")
    attempts = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(web), **kwargs)

        def log_message(self, *_):
            pass

        def do_POST(self):
            match = re.fullmatch(r"/records/([a-z0-9-]+)/([0-9]+)", self.path)
            length = int(self.headers.get("Content-Length", "0"))
            if not match or not 0 < length <= 262144 + 44:
                self.send_error(400)
                return
            node, key = match.groups()
            index = int(key)
            capture = int(self.headers.get("X-Capture-Id", "0"))
            body = self.rfile.read(length)
            crc = zlib.crc32(body)
            entry = {
                "sequence": index,
                "capture": capture,
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
                "crc": crc,
            }
            outage = protocol["cycles"] == 200 and 50 <= capture < 60
            first_failures = index == 0 and sum(e["sequence"] == 0 for e in attempts) < 3
            drop = False
            if int(self.headers.get("X-Record-CRC", "-1")) != crc:
                code = 422
            elif outage or first_failures:
                code = 503
            else:
                try:
                    code, _ = receiver.accept(node, index, body)
                    drop = index == 1 and not any(e.get("reply_lost") for e in attempts)
                except ValueError:
                    code = 409
            entry["status"] = code
            entry["reply_lost"] = drop
            attempts.append(entry)
            (attempt / "receipts.json").write_text(json.dumps({"attempts": attempts}, indent=2))
            if drop:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            self.send_response(code)
            if code in (200, 201):
                self.send_header("X-Record-Id", str(index))
                self.send_header("X-Record-CRC", str(crc))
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
                while time.monotonic() - started < 7200:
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
                                "captures",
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
