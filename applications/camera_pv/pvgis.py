"""Explicit, bounded PVGIS acquisition; normalized modeled W per installed Wp."""

from __future__ import annotations

import csv
import json
import math
import os
import ssl
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from applications.camera_pv.improvement import finish, reference, reserve
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

ENDPOINT = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
MAX_BYTES = 8 * 1024**2


def normalize(value: dict, request: dict) -> list[dict]:
    if request["startyear"] != request["endyear"] or request["peakpower"] <= 0:
        raise ValueError("one year and positive installed kWp required")
    location = value["inputs"]["location"]
    module = value["inputs"]["pv_module"]
    fixed = value["inputs"]["mounting_system"]["fixed"]
    meteo = value["inputs"]["meteo_data"]
    if (
        abs(location["latitude"] - request["lat"]) > 0.001
        or abs(location["longitude"] - request["lon"]) > 0.001
        or module["peak_power"] != request["peakpower"]
        or module["system_loss"] != request["loss"]
        or fixed["slope"]["value"] != request["angle"]
        or fixed["azimuth"]["value"] != request["aspect"]
        or meteo["radiation_db"] != request["raddatabase"]
        or meteo["year_min"] != request["startyear"]
        or meteo["year_max"] != request["endyear"]
    ):
        raise ValueError("PVGIS response does not match location/power/loss request")
    rows = []
    for row in value["outputs"]["hourly"]:
        stamp = datetime.strptime(row["time"], "%Y%m%d:%H%M").replace(tzinfo=timezone.utc)
        power = row["P"]
        if (
            stamp.year != request["startyear"]
            or type(power) not in (int, float)
            or not math.isfinite(power)
            or power < 0
        ):
            raise ValueError("invalid PVGIS year or modeled power")
        if (
            rows
            and (stamp - datetime.fromisoformat(rows[-1]["timestamp_utc"])).total_seconds() != 3600
        ):
            raise ValueError("PVGIS hours must be complete, unique and ordered; no gap filling")
        rows.append(
            {
                "timestamp_utc": stamp.isoformat(),
                "modeled_w_per_wp": power / (request["peakpower"] * 1000),
            }
        )
    year = request["startyear"]
    hours = int((datetime(year + 1, 1, 1) - datetime(year, 1, 1)).total_seconds() / 3600)
    if len(rows) != hours or not rows[0]["timestamp_utc"].startswith(f"{year}-01-01T00:"):
        raise ValueError("PVGIS response must cover one complete calendar year")
    return rows


def fetch(workspace: Path, plan_path: Path, *, opener=urllib.request.urlopen) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    private = (workspace / plan_ref["path"]).is_relative_to(workspace / "private")
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    request = plan["pv_request"]
    url = ENDPOINT + "?" + urllib.parse.urlencode(request)
    output = reserve(workspace, "camera_pv_pvgis", private)
    transport = "urllib verified TLS"
    try:
        with opener(url, timeout=60) as response:
            payload = response.read(MAX_BYTES + 1)
            final_url = response.geturl()
    except urllib.error.URLError as exc:
        if os.name != "nt" or not isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise
        # Windows curl uses Schannel's certificate-chain handling; verification stays enabled.
        result = subprocess.run(
            [
                "curl.exe",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-time",
                "60",
                "--max-filesize",
                str(MAX_BYTES),
                "--write-out",
                "\n%{url_effective}",
                url,
            ],
            check=True,
            capture_output=True,
            timeout=65,
        )
        payload, address = result.stdout.rsplit(b"\n", 1)
        final_url = address.decode("ascii")
        transport = "Windows curl Schannel verified TLS"
    if len(payload) > MAX_BYTES:
        raise ValueError("PVGIS response exceeds bounded download")
    if urllib.parse.urlparse(final_url).hostname != "re.jrc.ec.europa.eu":
        raise ValueError("unexpected PVGIS response origin")
    value = json.loads(payload)
    rows = normalize(value, request)
    with (output / "raw.json").open("xb") as stream:
        stream.write(payload)
    with (output / "hourly.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        output / "source.json",
        {
            "schema_version": 1,
            "plan": plan_ref,
            "url": url,
            "request": request,
            "raw": reference(workspace, output / "raw.json", private=private),
            "hourly": reference(workspace, output / "hourly.csv", private=private),
            "hours": len(rows),
            "location_name": plan["location_name"],
            "transport": transport,
            "method": "P is modeled W for requested kWp; divide by kWp*1000. "
            "Each value held for its one-hour interval. Preserve UTC satellite timestamps; "
            "not measured PV and not an additional system-derating factor.",
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("raw.json", "hourly.csv", "source.json"))
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/robustness_plan.json")
    )
    args = parser.parse_args()
    print(fetch(Path.cwd(), args.plan).relative_to(Path.cwd()).as_posix(), flush=True)
