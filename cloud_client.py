"""Authenticated durable Modal job submission; videos stream via a Volume."""

import argparse
import json
import uuid
from pathlib import Path

import modal


def submit(source: str, batch_size: int = 8, ball_mode: str = "fast"):
    job_id = uuid.uuid4().hex
    volume = modal.Volume.from_name("touchline-jobs")
    with volume.batch_upload() as upload:
        upload.put_file(source, f"/{job_id}/source.mp4")
    function = modal.Function.from_name("touchline-football", "analyze")
    call = function.spawn(job_id, batch_size, ball_mode)
    return {"job_id": job_id, "call_id": call.object_id}


def status(job_id: str):
    import re

    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("Invalid job ID")
    volume = modal.Volume.from_name("touchline-jobs")
    try:
        return json.loads(b"".join(volume.read_file(f"/{job_id}/status.json")))
    except FileNotFoundError:
        return {"job_id": job_id, "state": "queued"}


def download(job_id: str, output: str):
    if status(job_id)["state"] != "complete":
        raise ValueError("Job is not complete")
    directory = Path(output) / job_id
    directory.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name("touchline-jobs")
    for name in ("analysis.mp4", "frames.csv", "report.json", "team-1.png", "team-2.png"):
        with (directory / name).open("wb") as destination:
            for chunk in volume.read_file(f"/{job_id}/{name}"):
                destination.write(chunk)
    return str(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["submit", "status", "download"])
    parser.add_argument("value", help="Video path for submit, job ID otherwise")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--ball-mode", choices=["fast", "tiled"], default="fast")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()
    if args.action == "submit":
        result = submit(args.value, args.batch_size, args.ball_mode)
    elif args.action == "status":
        result = status(args.value)
    else:
        result = download(args.value, args.output)
    print(json.dumps(result, indent=2))
