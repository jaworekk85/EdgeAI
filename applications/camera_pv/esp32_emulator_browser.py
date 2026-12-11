"""Run pinned ESP-EMU WASM locally in installed Edge; retain raw UART and faults."""

import argparse
import asyncio
import functools
import http.server
import json
import shutil
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def run_browser(workspace: Path, study_path: Path):
    w = workspace
    study = (w / study_path).resolve()
    if (study / "complete.json").exists():
        raise FileExistsError("completed emulator studies are immutable; prepare a new study")
    protocol = json.loads((study / "protocol.json").read_text())
    root = w / protocol["plan"]["tool_root"]
    attempt = study / (
        "emulator_attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    attempt.mkdir()
    shutil.copyfile(Path(__file__), attempt / "browser_driver.py")
    web = attempt / "web"
    web.mkdir()
    shutil.copytree(root / "emulator/esp-emu-1.4.0-wasm/www/pkg", web / "pkg")
    shutil.copyfile(study / "project/build/merged-binary.bin", web / "firmware.bin")
    html = """<!doctype html><meta charset="utf-8"><title>EdgeAI native probe</title>
    <script type="module">
    import init, {WasmEmulator} from './pkg/esp_emu.js';
    window.nativeProbe = {status:'loading', uart:'', batches:0};
    try {
     await init();
     const emu = new WasmEmulator('esp32s3');
     emu.load_default_rom();
     emu.set_boot_from_rom(true);
     emu.set_psram_size(8*1024*1024);
     const bytes = new Uint8Array(await (await fetch('./firmware.bin')).arrayBuffer());
     emu.load_firmware(bytes);
     window.nativeProbe.psram = emu.psram_size();
     window.nativeProbe.flash = emu.flash_state().length;
     window.nativeProbe.status = 'running';
     const run = () => {
      try {
       for(let i=0; i<5; i++) {
        window.nativeProbe.uart += emu.run_batch(100000);
        window.nativeProbe.batches++;
    const done = /EDGEAI_DONE [0-9]+ [0-9]+[\\r\\n]/.test(window.nativeProbe.uart);
    const failed = /EDGEAI_FAIL [^\\r\\n]+[\\r\\n]/.test(window.nativeProbe.uart);
    if(done || failed) {
          window.nativeProbe.status = 'done'; return;
        }
        if(emu.faulted()) {
          window.nativeProbe.status = 'fault';
          window.nativeProbe.error = emu.fault_report(); return;
        }
       }
       setTimeout(run,0);
      } catch(e) {window.nativeProbe.status='error';window.nativeProbe.error=String(e);}
     };
     run();
    } catch(e) {window.nativeProbe.status='error';window.nativeProbe.error=String(e);}
    </script>"""
    (web / "probe.html").write_text(html, encoding="utf-8")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(web))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = root / "browser_profiles" / attempt.name
    profile.parent.mkdir(exist_ok=True)
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    url = f"http://127.0.0.1:{server.server_port}/probe.html"
    command = [
        str(edge),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--remote-debugging-port=0",
        "--user-data-dir=" + str(profile),
        url,
    ]
    started = time.monotonic()
    log = (attempt / "browser_stderr.log").open("x", encoding="utf-8")
    process = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW
    )

    async def run():
        import websockets

        port_file = profile / "DevToolsActivePort"
        for _ in range(120):
            if port_file.exists():
                break
            if process.poll() is not None:
                raise RuntimeError("headless browser exited")
            await asyncio.sleep(0.5)
        port = int(port_file.read_text().splitlines()[0])
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list") as response:
            tabs = json.load(response)
        page = next(t for t in tabs if t.get("type") == "page" and "probe.html" in t.get("url", ""))
        async with websockets.connect(
            page["webSocketDebuggerUrl"], max_size=32 * 1024 * 1024
        ) as socket:
            counter = 0

            async def rpc(method, params=None):
                nonlocal counter
                counter += 1
                await socket.send(
                    json.dumps({"id": counter, "method": method, "params": params or {}})
                )
                while True:
                    result = json.loads(await socket.recv())
                    if result.get("id") == counter:
                        if "error" in result:
                            raise RuntimeError(result["error"])
                        return result.get("result", {})

            version = await rpc("Browser.getVersion")
            last, last_count, last_update = 0, -1, 0
            with (attempt / "uart.log").open("x", encoding="utf-8") as uart:
                while time.monotonic() - started < 1800:
                    response = await rpc(
                        "Runtime.evaluate",
                        {"expression": "JSON.stringify(window.nativeProbe)", "returnByValue": True},
                    )
                    raw = response.get("result", {}).get("value")
                    if raw:
                        state = json.loads(raw)
                        text = state.get("uart", "")
                        if len(text) > last:
                            uart.write(text[last:])
                            uart.flush()
                            last = len(text)
                        count = text.count("EDGEAI_RESULT")
                        if count != last_count or time.monotonic() - last_update > 30:
                            print(
                                "Emulator",
                                state.get("status"),
                                "probes",
                                count,
                                "batches",
                                state.get("batches"),
                                "host_elapsed_s",
                                round(time.monotonic() - started),
                                flush=True,
                            )
                            last_count = count
                            last_update = time.monotonic()
                        if state.get("status") in ("done", "fault", "error"):
                            state["browser_version"] = version
                            state["host_elapsed_s"] = time.monotonic() - started
                            state.pop("uart", None)
                            (attempt / "browser_result.json").write_text(
                                json.dumps(state, indent=2), encoding="utf-8"
                            )
                            print(json.dumps(state), flush=True)
                            return
                    await asyncio.sleep(1)
                raise TimeoutError("emulator host-time limit reached; not hardware time")

    try:
        asyncio.run(run())
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        server.shutdown()
        log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    run_browser(Path.cwd(), args.study)
