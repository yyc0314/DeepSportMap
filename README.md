# DeepSportMap

> Real-time 2D tactical minimap from broadcast soccer video.
> Open-source, runs on a single consumer GPU, designed for amateur,
> university, and grassroots-tier matches where commercial systems
> are out of reach.

## Why

Commercial player-tracking systems (TRACAB, SportVU, Pixellot, Veo)
deliver tactical position data to elite leagues, but require either
dedicated multi-camera stadium installations or subscription-based
proprietary cameras priced from ~£400/year (Veo) to six figures per
venue (TRACAB). Amateur, university (大專盃), and grassroots-tier
leagues such as 企甲 and 木蘭 cannot justify these costs — yet
broadcast footage of their matches is publicly available on YouTube
and league official channels.

DeepSportMap takes such existing broadcast video as input — no special
hardware required — and outputs per-frame player positions on a
top-down 2D pitch plus team assignment. The entire pipeline runs on
a single consumer GPU using pretrained components, making
tactical-grade position data accessible to non-elite-tier clubs.

## Pipeline

```
broadcast video
      |
      v
+-----------+   +-----------+   +-----------+   +-----------+
|    M1     |   |    M2     |   |    M3     |   |    M4     |
| PnLCalib  |-->| YOLOv8m + |-->| project   |-->| render    |
| (HRNetv2) |   | ByteTrack |   | bbox foot |   | minimap   |
+-----------+   +-----------+   +-----------+   +-----------+
       |              |              |              |
       v              v              v              v
   3x3 H        track_id, bbox  pitch (X,Y)    minimap PNG
                                in meters      w/ team colors
```

1. **M1 Field calibration** — pretrained PnLCalib (HRNetv2 backbone)
   detects pitch keypoints + lines, returns 3×3 ground-plane
   homography per frame. Persists last good `H` for up to 30 frames
   on brief failures (replays, close-ups).
2. **M2 Detection + tracking** — YOLOv8m (COCO `person` class) +
   ultralytics ByteTrack. Stable `track_id`s across short occlusions.
3. **M2b Team clustering** — K-means on HSV (H+S only) of upper-half
   jersey patch, with a 100-frame warmup. Outputs `team_id ∈ {0, 1, None}`.
4. **M3 Projection** — bbox foot-midpoint × inverse `H` → pitch
   coordinates in meters, corner-origin (0,0 = bottom-left, 105×68m).
5. **M4 Minimap** — top-down OpenCV rendering with team-colored dots.

## Setup

Tested on Windows 11 + NVIDIA RTX-class GPU (CUDA 12.1).

### 1. Clone this repo + PnLCalib (sibling directory)

```powershell
git clone <this-repo-url> deepsportmap
# Clone PnLCalib into a SIBLING directory (NOT nested inside deepsportmap).
# Place its pretrained weights SV_kp and SV_lines under PnLCalib/weights/.
# See the PnLCalib GitHub README for the weights download link.
```

Resulting layout:

```
<parent dir>/
  deepsportmap/      <- this repo
  PnLCalib/          <- sibling clone
    weights/
      SV_kp
      SV_lines
    config/
    ...
```

### 2. Create conda env + install deps

```powershell
conda create -n deepsportmap python=3.9 -y
conda activate deepsportmap

# PyTorch 2.3.1 + CUDA 12.1 (Windows index). MUST come before requirements.txt.
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

# Rest of the deps
pip install -r requirements.txt
```

### 3. Verify

```powershell
python scripts/smoke_test.py
```

You should see every check report `OK`. First run downloads YOLOv8m
weights (~50MB) and loads PnLCalib weights (~500MB), so allow ~30s.

## Results (SoccerNet-GSR test split)

Evaluated end-to-end on **49 SoccerNet-GSR test clips** (each ~30 s at 25 fps, 1920×1080).

| Metric | Value |
|---|---|
| Median position error (across all matched pairs) | **0.52 m** |
| Worst clip median error | 0.95 m  *(every clip sub-meter)* |
| Best clip median error | 0.35 m |
| Mean matched ratio | 83.3 % |
| Real-time throughput (`demo.py`) | > 15 FPS on consumer GPU |

**Failure mode (empirically characterized)** — when calibration succeeds the
pipeline emits sub-meter accurate positions; when it fails, no output is
emitted rather than a degraded estimate. The matched-ratio variance is
dominated by calibration robustness, not by projection accuracy.

**Action-class correlation** (`scripts/analyze_action_class.py`): Goal /
Penalty clips show 25-28 % calibration failure rate vs < 2 % for continuous
play (Throw-in, Clearance, Substitution), quantifying that failures
concentrate in camera modes that trigger replay slow-motion and close-ups.

## How to run

End-to-end demo on any broadcast clip:

```powershell
python src/demo.py --input path/to/clip.mkv
```

Output goes to `demos/demo_YYYYMMDD_HHMMSS.mp4` (broadcast + minimap
side-by-side). Press `q` in the preview window to stop early.

Options:

| Flag | Purpose |
|---|---|
| `-o, --output PATH` | Explicit output path |
| `--device cpu` | Run without GPU (much slower) |
| `--no-display` | Skip preview window (for headless batch runs) |

### Interactive UI (Streamlit)

```powershell
# 1. Pre-render the per-frame detection + minimap data for the clips you want
python scripts/prerender_clip.py SNGS-119 SNGS-147 SNGS-148
# 2. (Optional) Pre-render a side-by-side MP4 for the "Smooth Playback" tab
python scripts/prerender_video.py SNGS-119 SNGS-147 SNGS-148
# 3. Launch the UI
streamlit run app.py
```

Two tabs: **Interactive** (clip picker, frame slider, player-highlight
multiselect, per-frame metrics) and **Smooth Playback** (native HTML5
video of the side-by-side rendering, no interactivity).

### Evaluation

```powershell
# Single clip
python scripts/eval_one_clip.py SNGS-147 --max-frames 0

# All 49 clips, output CSV
python scripts/eval_all_clips.py --all --max-frames 0

# H-fallback ablation (compare with/without our persistence mechanism)
python scripts/eval_one_clip.py SNGS-148 --max-persist-frames 30   # baseline
python scripts/eval_one_clip.py SNGS-148 --max-persist-frames 0    # no fallback

# Failure-mode correlation by GSR action class
python scripts/analyze_action_class.py eval_results_YYYYMMDD_HHMMSS.csv

# K-means team-assignment accuracy (without GT cheat)
python scripts/analyze_team_accuracy.py SNGS-119 SNGS-147 SNGS-148
```

## Project structure

```
src/
  calibration/     M1: PnLCalib wrapper, returns 3x3 H per frame (+ 30-f fallback)
  detection/       M2: YOLOv8 + ByteTrack
  clustering/      M2b: K-means jersey color -> team_id (+ track-level vote)
  projection/      M3: bbox -> pitch (X, Y) in meters
  minimap/         M4: top-down OpenCV renderer (pitch lines, areas, arcs)
  eval/            Evaluation library: load_gsr.py + metrics.py
  demo.py          End-to-end CLI: broadcast -> side-by-side MP4
app.py             Streamlit UI (Interactive + Smooth Playback tabs)
scripts/
  smoke_test.py            Env sanity check (6 module checks)
  download_soccernet.py    Pull SoccerNet-GSR test split
  probe_pitch_axis.py      Click landmarks to verify H axes (debug tool)
  prerender_clip.py        Dump per-frame JSON for the UI (uses GT oracle
                           for role/jersey/team labels in display)
  prerender_video.py       Pre-render side-by-side MP4 for the Smooth tab
  eval_one_clip.py         Per-clip evaluation against GSR GT
  eval_all_clips.py        Batch eval; writes CSV across all clips
  analyze_action_class.py  Group eval CSV by GSR action_class
  analyze_team_accuracy.py K-means team-assignment accuracy vs GT
```

## Known limitations (v1)

- **Replay / close-up shots**: M1 fails when no pitch lines are visible;
  the pipeline falls back to the last good `H` for up to 30 frames, then
  drops detections rather than emit a stale estimate (fail-safe behavior).
- **Team color clustering baseline**: K-means on HSV jersey patches is
  noisy and degrades on similar jerseys or unusual goalkeeper colors.
  Track-level majority voting mitigates per-frame flicker, but stable
  cross-track team identity requires future jersey-number OCR.
- **UI uses GT oracle for role / jersey / team labels** (demo cheat).
  Position numbers in the Results section are real pipeline output;
  visualization stability is enabled by GT labels because automated
  role / jersey / team inference is Future Work. K-means baseline
  accuracy is reported separately via `analyze_team_accuracy.py`.
- **Ball detection**: out of v1 scope (YOLO COCO `person` class only).
- **Domain gap**: pretrained on European broadcasts (SoccerNet);
  generalization to Taiwan-domain broadcasts (企甲, 木蘭) untested.

## Roadmap

- **v1 (this semester)**: pretrained baseline + SoccerNet-GSR
  quantitative evaluation + Streamlit UI for the demo poster.
- **v2 (next semester)**: fine-tune HRNet on Taiwan-domain calibration
  data, jersey-number OCR for stable team identity, ball-detection
  branch, live RTMP input mode.

## Credits

- **PnLCalib** (M1 model) — GPL-2.0
- **YOLOv8 + ByteTrack** (M2) via [ultralytics](https://github.com/ultralytics/ultralytics) — AGPL-3.0
- **SoccerNet** dataset & downloader — https://www.soccer-net.org

## License

License under discussion. Note that any redistribution including the
ultralytics dependency inherits AGPL-3.0.
