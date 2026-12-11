# Touchline GPU workflow

Touchline uses the Roboflow soccer detection models with a teal/coral broadcast overlay, compact player IDs and a bottom-centered radar occupying 23% of the video width (maximum 360 pixels). Full Match Analysis produces annotated video, frame CSV, estimated events, possession, movement summaries and team heatmaps. These are detection-derived estimates, not validated official match statistics.

## Local app

Run these commands from the `sports` repository root:

```powershell
python -m pip install -e .
python -m pip install -r examples/soccer/requirements.txt
powershell -ExecutionPolicy Bypass -File examples/soccer/setup.ps1
streamlit run examples/soccer/app.py
```

Select Full Match Analysis. KMeans kit-color clustering is the default; SigLIP/UMAP remains optional locally. The GPU service currently uses KMeans. Choose Modal GPU as the processing location to submit asynchronously. For hour-long footage, enter a local video path to avoid loading an entire uploaded file into Streamlit memory. The local UI uses your Modal credentials; it is not intended to be exposed as a public multi-user service.

## Deploy Modal

```powershell
python -m pip install "modal>=1.6,<2"
python -m modal setup
python -m modal deploy modal_app.py
python -m modal run modal_app.py
```

The last command runs the CPU model downloader. It fetches the three weights from the original Google Drive IDs in `modal_app.py`, validates ZIP container format, atomically installs them, records SHA-256 hashes and commits them to the `touchline-models` Volume. Hashes record provenance; they are not independently verified publisher checksums. Download failure stops setup with an error; Drive quotas or permissions must be resolved at the source. No local weights, videos or notebooks are included in the container upload. Models are downloaded once and reused by GPU jobs. The image is built remotely with Python 3.12 and compatible dependency ranges; freeze a known successful image/dependency set before production benchmarking.

The deployed function uses an L4 GPU, 8 requested CPU cores, 32 GiB RAM, a 24-hour execution limit, and up to four containers. GPU workers scale down when idle. To select another GPU before deployment:

```powershell
$env:TOUCHLINE_GPU = "L40S"
python -m modal deploy modal_app.py
```

This deploys authenticated Modal functions, accessed through the SDK, rather than an unauthenticated public HTTP endpoint. See [Modal GPU configuration](https://modal.com/docs/guide/gpu), [persistent model storage](https://modal.com/docs/guide/model-weights), and [function limits](https://modal.com/docs/guide/timeouts).

## Submit, monitor, retrieve

```powershell
python cloud_client.py submit "C:\videos\match.mp4" --batch-size 8 --ball-mode fast
python cloud_client.py status JOB_ID
python cloud_client.py download JOB_ID --output outputs
```

Submission streams the source to `touchline-jobs/JOB_ID/source.mp4`, then spawns a durable remote call. Save the returned job ID and call ID. Status is written approximately every 15 seconds, with queued, processing, encoding, complete and failed states. Closing the browser or submission command does not cancel processing. Submit multiple videos separately to use multiple GPU containers. Download streams each artifact to disk rather than loading the annotated movie into RAM. Keep credentials out of Git; `modal setup` stores them locally.

## Processing pipeline

1. Sample at most 48 frames distributed across the source. Batch player detection, extract shirt colors, and learn two KMeans clusters. Team numbers are arbitrary cluster IDs and do not identify clubs. Similar kits, lighting changes, and goalkeeper colors can confuse classification.
2. A dedicated decoding thread prefetches one batch while the main thread processes another. Memory used for video frames is bounded by batch size, not footage duration. Per-track summaries and event lists still grow with the number of tracks/events.
3. Run batched player (1280), pitch (640), and full-frame ball (1280) inference. CUDA uses FP16. Each model is called serially on the GPU; no concurrent threads mutate one model. CUDA out-of-memory errors recursively split the current batch and preserve its order. Batch size 8 is the cloud default; try 4 when memory is constrained.
4. Process detections sequentially through ByteTrack, kit voting and ball tracking. All frames are retained; timestamps, video FPS and possession timing stay tied to the original source. Independent matches scale horizontally; splitting one match without reconciling track identities would corrupt player totals.
5. Use confident pitch keypoints and a RANSAC homography to map positions to metres. Reject nonfinite and off-pitch player positions; avoid adding distance across long observation gaps or implausible speeds. Invalid calibration yields missing positions instead of reused camera geometry. Camera cuts and tracking swaps remain limitations; IDs are tracks, not jersey identities. Pitch dimensions are the configured 120 x 70 m template and must match the actual field for meaningful absolute distances.
6. Estimate possession from distance to the detected ball and a confirmation interval. Stable ownership changes produce estimated recoveries, passes and turnovers. Missing ball/calibration contributes unknown possession. Possession percentages use known possession time. Short passes can be missed, and deflections or tracking swaps can create false events. Goalkeepers currently do not participate in possession estimates. Review events against video.
7. Stream frame rows to CSV and annotated frames to video. Render the compact radar and possession panel on each frame. Write report JSON, model hashes and heatmap PNGs. FFmpeg encodes an H.264/yuv420p MP4 with faststart for browser playback; audio is omitted. Status becomes complete only after final encoding succeeds.

## Accuracy and throughput choices

Fast mode performs one ball inference per frame and batches it. Tiled mode searches overlapping 640-pixel crops for tiny balls and is substantially more expensive; it currently uses the existing sequential slicer. Evaluate both on representative clips and compare missed detections before choosing a production preset. FP16 and lower resolution can change predictions. No measured speedup or accuracy improvement is claimed until benchmarked on the target GPU and annotated reference data.

Optional CPU parallelism runs the player and pitch models on distinct workers. It is off by default because PyTorch already uses CPU threads and oversubscription can hurt throughput. GPU concurrency is across matches, with one match per worker. The cloud job sets four PyTorch threads and enables cuDNN tuning for stable input shapes. Models load once per job; warm-container model caching, TensorRT, NVDEC/NVENC, and track-aware chunk stitching are future optimizations, not implemented features.

Current jobs have durable outputs/status but no mid-match tracker checkpoint. Failed jobs must be resubmitted; partial outputs are not marked complete. Jobs exceeding Modal's 24-hour limit must be shortened at natural match/half boundaries; IDs and summaries are independent per submitted file. Source footage and results remain in the Volume until you delete them using Modal's Volume tools. Set a retention policy before unattended large-scale ingestion. Do not delete an active job's directory.

## Validation and publishing

```powershell
python -m pytest tests/unit/test_touchline_pipeline.py tests/unit/common/test_view.py -q
python -m compileall -q examples/soccer modal_app.py cloud_client.py
gh auth login -h github.com
gh repo create touchline-football-analysis --private --source . --remote touchline --push
```

Keep the upstream license and attribution. The source project is MIT; the Ultralytics model component has its own AGPL/commercial licensing terms. `.gitignore` excludes footage, weights, outputs and local credentials. Commit only reviewed source files before publishing. Deployment and repository publication require working network access and authenticated accounts.
