"""Deploy with: python -m modal deploy modal_app.py."""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).parent
app = modal.App("touchline-football")
models = modal.Volume.from_name("touchline-models", create_if_missing=True)
jobs = modal.Volume.from_name("touchline-jobs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics>=8.3,<9", "supervision>=0.25,<0.30", "numpy<3",
        "scikit-learn", "gdown", "filelock", "umap-learn", "transformers<5",
        "sentencepiece", "protobuf", "tqdm",
    )
    .env({"PYTHONPATH": "/app:/app/examples/soccer", "HF_HOME": "/models/huggingface"})
    .add_local_dir(ROOT / "sports", "/app/sports", ignore=["**/__pycache__/**"])
    .add_local_dir(
        ROOT / "examples" / "soccer", "/app/examples/soccer",
        ignore=["data/**", "notebooks/**", "**/__pycache__/**", "*.mp4", "*.pt"],
    )
)

WEIGHTS = {
    "football-ball-detection.pt": "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V",
    "football-player-detection.pt": "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",
    "football-pitch-detection.pt": "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
}


@app.function(image=image, volumes={"/models": models}, timeout=1800, max_containers=1)
def download_models():
    """Download on a CPU container; never upload local weights."""
    import hashlib
    import json
    import zipfile

    import gdown

    manifest = {}
    for name, drive_id in WEIGHTS.items():
        target = Path("/models") / name
        if not target.exists():
            partial = target.with_suffix(".partial")
            result = gdown.download(id=drive_id, output=str(partial), quiet=False)
            if not result or not zipfile.is_zipfile(partial):
                raise RuntimeError(f"Google Drive download failed or invalid weights: {name}")
            partial.replace(target)
        with target.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        manifest[name] = {"drive_id": drive_id, "sha256": digest}
    Path("/models/manifest.json").write_text(json.dumps(manifest, indent=2))
    models.commit()
    return manifest


@app.function(
    image=image, gpu=os.environ.get("TOUCHLINE_GPU", "L4"), cpu=8,
    memory=32768, timeout=86400, max_containers=4,
    volumes={"/models": models, "/jobs": jobs},
)
def analyze(job_id: str, batch_size: int = 8, ball_mode: str = "fast"):
    """One ordered match per GPU; concurrent matches use separate containers."""
    import json
    import re
    import subprocess
    import time

    import torch

    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("Invalid job ID")
    if not 1 <= batch_size <= 32 or ball_mode not in {"fast", "tiled"}:
        raise ValueError("Invalid inference settings")
    jobs.reload()
    models.reload()
    directory = Path("/jobs") / job_id
    source = directory / "source.mp4"
    if not source.is_file():
        raise FileNotFoundError("Upload source.mp4 to this job before submitting")
    for name in WEIGHTS:
        target = Path("/models") / name
        if not target.is_file():
            raise RuntimeError("Run download_models before submitting jobs")
        link = Path("/app/examples/soccer/data") / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(target)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    from full_analysis import analyze_full_match

    def status(state, **extra):
        path = directory / "status.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"state": state, "job_id": job_id, **extra}))
        temp.replace(path)
        jobs.commit()

    last_update = 0.0

    def progress(fraction, message):
        nonlocal last_update
        if time.monotonic() - last_update > 15 or fraction == 1:
            status("processing", progress=fraction, message=message)
            last_update = time.monotonic()

    try:
        status("processing", progress=0)
        report = analyze_full_match(
            str(source), str(directory / "raw.mp4"), str(directory / "frames.csv"),
            device="cuda", inference_batch_size=batch_size, ball_detection_mode=ball_mode,
            half_precision=True, progress_callback=progress,
        )
        for team, data in report.pop("heatmaps").items():
            (directory / f"{team.replace(' ', '-').lower()}.png").write_bytes(data)
        report["model_manifest"] = json.loads(Path("/models/manifest.json").read_text())
        (directory / "report.json").write_text(json.dumps(report, indent=2))
        status("encoding", progress=1)
        subprocess.run([
            "ffmpeg", "-y", "-i", str(directory / "raw.mp4"),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(directory / "analysis.mp4"),
        ], check=True, capture_output=True)
        (directory / "raw.mp4").unlink()
        status("complete", progress=1, summary=report["summary"])
        return {"job_id": job_id, "state": "complete"}
    except Exception as error:
        status("failed", error=str(error))
        raise


@app.local_entrypoint()
def setup():
    print(download_models.remote())
