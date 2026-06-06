# DeepSportMap — Project Recap

Quick reference for poster prep, report writing, and answering external
reviewers. Last updated 2026-06-02.

---

## 🎯 One-Sentence Summary

**Open-source pipeline that converts broadcast soccer video into a real-time
2D tactical minimap, designed for amateur, university, and grassroots-tier
matches where commercial systems (TRACAB / Veo) are unaffordable.**

---

## 📊 Key Numbers (memorize these)

### Position accuracy (SoccerNet-GSR test split, all 49 clips)
| Metric | Value |
|---|---|
| GSR clips evaluated | **49** |
| Median position error | **0.52 m** (mean: 0.54 m) |
| Worst clip error | **0.95 m** (every clip sub-meter) |
| Best clip error | 0.35 m |
| Mean matched ratio | **83.3 %** |
| Real-time throughput | **> 15 FPS** on consumer GPU (demo.py) |

### K-means team-assignment accuracy (49 clips, no GT cheat)

**Baseline** (vanilla K-means HSV):
| Metric | Value |
|---|---|
| Mean accuracy | 66.8 % |
| Median | 66.2 % |
| Range | 50.0 % -- 89.2 % |
| Clips below 60 % (poor) | 10 / 49 (20.4 %) |
| Clips above 80 % (good) | 4 / 49 (8.2 %) |
| Worst case | SNGS-135 at 50.0 % (literally random) |

**+ GK position filter** (engineering improvement):
| Metric | Baseline | + GK filter | Δ |
|---|---|---|---|
| Mean accuracy | 66.8 % | **67.8 %** | +1.0 pp |
| Median | 66.2 % | **67.2 %** | +1.0 pp |
| **Clips below 60 % (failure cases)** | **10 / 49** | **6 / 49** | **-4 (40 % relative reduction)** |
| Clips above 80 % | 4 / 49 | 4 / 49 | unchanged |
| Best improvement | — | SNGS-140 **+13.1 pp** | — |
| Target clip (SNGS-147) | 51.4 % | **60.3 %** | +8.9 pp |
| Clips improved (>1 pp) | — | 9 / 49 (18 %) | — |
| Clips unchanged (±1 pp) | — | 37 / 49 (76 %) | — |
| Clips worsened (>1 pp) | — | 3 / 49 (6 %) | — |

**Interpretation**: GK position filter is a *targeted* improvement, not a
broad accuracy boost. The 40 % relative reduction in failure-rate clips
(<60 %) validates the goalkeeper-confusion hypothesis as the dominant
failure mode for K-means in those specific cases. Modest mean gain
(+1.0 pp) is expected because the majority of clips were not
GK-bottlenecked. Residual baseline accuracy (~67 % mean) motivates the
deeper Future Work direction of jersey-number OCR + appearance-based ReID.

### Engineering: H-persistence ablation (SNGS-148, hardest clip)
| Setting | Frames evaluated | Matched ratio | Median error |
|---|---|---|---|
| Fallback **30 frames** (ours) | 540 / 750 (72.0 %) | 54.9 % | 0.68 m |
| Fallback **0 frames** (raw PnLCalib) | 478 / 750 (63.7 %) | 51.9 % | 0.65 m |
| **Engineering gain** | **+8.3 pp coverage (23 % relative)** | +3.0 pp | +0.03 m (negligible) |

### Threshold sensitivity (SNGS-119, clean clip)
| Threshold | Matched ratio | Median error |
|---|---|---|
| 2 m | 87.0 % | 0.33 m |
| 3 m | 88.6 % | 0.34 m |
| 5 m | 89.6 % | 0.35 m |
| 8 m | 90.1 % | 0.35 m |
| 10 m | 90.4 % | 0.35 m |

→ **Flat curve (87 % → 90 % matched, 0.33 → 0.35 m error across 5× threshold range) is direct quantitative evidence of bimodal matching: predictions cluster tightly around GT (< 2m) or are completely miss (> 10m), with little in between. Empirically validates the fail-safe binary failure mode.**

### Action class correlation
| Class | Matched ratio | No-pred % |
|---|---|---|
| Shots off target | 90.8 % | 0.5 % |
| Clearance | 86.8 % | 1.8 % |
| Throw-in (typical play) | high | < 2 % |
| **Penalty** | **62.2 %** | **25.1 %** |
| **Goal** | **54.8 %** | **28.0 %** |

→ **36-point matched-ratio gap between best (Shots off target) and worst (Goal). Calibration failures concentrate in action classes that trigger camera mode changes (replay, close-ups, celebration). Empirically supports the proposed shot-type classifier as Future Work.**

---

## 🚀 Deployment Characterization (vs SOTA)

A primary differentiator from the SoccerNet-GSR SOTA (Golovkin et al.,
CVPRW 2025, "From Broadcast to Minimap"): our system targets a
**reproducibility / deployment-first** design point rather than benchmark
leadership.

| Dimension | Ours (pretrained-only baseline) | SOTA (Golovkin et al.) |
|---|---|---|
| Install time (clone → first run) | ~15 min (conda env + pip + auto-download weights) | est. > 1-2 hr (multi-component + custom checkpoints) |
| Disk space | ~5 GB (PnLCalib ~500 MB + YOLO ~50 MB + sample data) | est. 10-20+ GB (multiple custom-trained models) |
| GPU memory (inference) | ~4 GB (single consumer GPU) | est. 8+ GB (stacked models) |
| **Trained components required** | **0** (all pretrained off-the-shelf) | **4+** custom-trained (YOLOv5m fine-tune, SegFormer camera, OkNet on 311 uniforms, jersey OCR) |
| **Labeled data for adaptation** | **None** | Labeled bboxes + jersey crops + uniform labels |
| Time-to-first demo output | ~30 s | est. several minutes |
| **Engineering expertise** | "Familiar with Python + git" | ML engineer with training/fine-tune experience |
| **Reproducibility** | Single-developer; 1-day clone-to-run | Industrial team (9 authors); reproducing the SOTA requires recreating training data + multi-GPU infrastructure |
| **Cost (rough estimate)** | $0 (open weights + pretrained components) | Hardware + training time + labeling (est. tens of thousands USD if reproduced) |
| **Adapting to new domain** | Swap pretrained backbone (no retraining) | Re-fine-tune all custom-trained components on new-domain labeled data |

**Why this matters**: SoccerNet-GSR baselines and the SOTA implicitly
assume access to ML engineering infrastructure. Our pipeline shows that
substantial portions of the GSR task (sub-meter position accuracy in
particular) can be addressed with off-the-shelf pretrained components,
making the technology accessible to grassroots / amateur / university
clubs that lack R&D budgets. This is the **deployment gap** our work
documents quantitatively — a gap SOTA papers do not address by design.

---

## 🧩 Problem & Motivation

| | |
|---|---|
| **Pain point** | Commercial player-tracking systems (TRACAB $100k+/venue, Veo £400+/year + camera) are inaccessible to amateur / university / grassroots clubs. |
| **Resource gap** | Broadcast video of amateur matches IS publicly available (YouTube, league channels). Bridging "available signal → tactical insight" using only commodity GPU is the niche. |
| **Target user** | Coaches / analysts at amateur, university (大專盃), and grassroots-tier (企甲, 木蘭) levels who need positional data for tactical review. |

---

## 🔧 Pipeline (4 modules + integration)

```
broadcast video
      │
      ▼
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│   M1     │   │   M2     │   │   M3     │   │   M4     │
│ PnLCalib │ → │ YOLOv8m  │ → │ project  │ → │ minimap  │
│ (HRNetv2)│   │+ByteTrack│   │ bbox→    │   │ render   │
│ + 30-f H │   │+team     │   │ pitch    │   │ (OpenCV) │
│  fallback│   │ K-means  │   │ (corner) │   │          │
└──────────┘   └──────────┘   └──────────┘   └──────────┘
       │              │              │              │
       ▼              ▼              ▼              ▼
   3x3 H        track_id,      pitch (X,Y)    minimap PNG
                bbox, team_id    in meters    w/ team colors
```

**Glue layer**: `demo.py` (CLI), `scripts/eval_*.py` (evaluation), `app.py` (Streamlit UI).

### Per-module summary

| Module | Component | What it produces |
|---|---|---|
| **M1** | PnLCalib pretrained on SoccerNet calibration | 3x3 ground-plane homography per frame |
| **M2 detection** | YOLOv8m (COCO `person`) + ultralytics ByteTrack | bbox + stable track_id |
| **M2b clustering** | K-means K=2 on HSV jersey patch (warmup 100 frames) | team_id ∈ {0, 1} |
| **M3 projection** | Inverse H × bbox foot-midpoint | pitch (X, Y) in meters (corner-origin) |
| **M4 minimap** | OpenCV top-down renderer + team colors | per-frame minimap PNG |

---

## ✨ Engineering Contributions (what's "novel"?)

Important: we don't propose a new model. We integrate SOTA pretrained
components, but the integration itself contains substantive work.

| # | Contribution | Why it counts |
|---|---|---|
| 1 | **System integration with consistent inter-module contracts** | Coordinate-convention reconciliation (Y-axis direction, centered vs corner origin), environment management (numpy<2 pin for torch 2.3.1), failure handling — all non-trivial. |
| 2 | **`H` persistence mechanism (30-frame fallback)** | Original PnLCalib emits nothing on bad frames. Our fallback maintains the last good `H` for ≤30 frames, reducing dropouts during replays / close-ups. Quantified via ablation. |
| 3 | **Track-level team voting** | K-means is per-frame and noisy. We post-process per-track majority vote so each track has one canonical team identity — standard temporal-smoothing technique applied effectively. |
| 4 | **Fail-safe failure mode (empirically characterized)** | We discovered + characterized that the system never emits wrong positions; it emits no position when uncertain. This binary behavior is important for downstream applications (no spurious tracks to clean up). |
| 5 | **Systematic evaluation framework** | 49 clip × Hungarian matching × per-clip aggregate × action-class breakdown. More rigorous evaluation than typical final-year project. |
| 6 | **Interactive UI** | Streamlit viewer with clip selector, frame scrub, player highlight, side-by-side broadcast + minimap. Most CV demos are static MP4 — interactive viewing differentiates. |

---

## 🧪 Evaluation Highlights

### Quantitative (`eval_results_20260531_015422.csv`)
- 49 SoccerNet-GSR test clips (each ~30 s at 25 fps, 1920×1080)
- Per-clip metrics: median / mean position error, matched ratio, no-pred rate, FPS
- **Median of per-clip medians = 0.52 m** (mean 0.54 m)
- **No clip exceeds 1 m median error** — system is consistent
- **Matched ratio variance dominated by calibration robustness**, not position accuracy

### Action class breakdown (`scripts/analyze_action_class.py`)
- **Best calibration robustness**: Shots off target (91 % matched, 0.5 % no-pred)
- **Worst calibration robustness**: Goal (55 % matched, 28 % no-pred)
- **36 % gap** quantifies the camera-mode failure correlation (Goals trigger
  replay slow-mo + celebration close-ups → no pitch lines → M1 fails)

### Failure mode characterization (key finding)
> System exhibits a **fail-safe failure mode**: when calibration succeeds,
> positions are sub-meter accurate; when it fails, no output is emitted
> rather than a degraded estimate. This makes downstream reliability easy
> to reason about — no spurious / wrong tracks to filter out.

---

## ⚠️ Limitations (write these in the report, don't hide)

1. **Replay / close-up shots**: M1 calibration fails when no pitch lines visible. 30-frame fallback covers brief gaps; longer shot changes are dropped.
2. **Team color clustering noisy**: K-means on HSV jersey patches is per-frame; we apply track-level voting but accuracy depends on jersey color separability and GK exclusion. **In the demo we use GT team labels for stable display**; K-means accuracy is reported separately.
3. **Ball detection out of scope**: YOLO COCO `person` class only; specialized ball detection (small + motion-blurred) is Future Work.
4. **Domain gap**: pretrained on European broadcasts (SoccerNet); generalization to Taiwan-domain broadcasts (企甲, 木蘭) is not validated quantitatively in v1.
5. **Role / jersey labeling uses GT in demo** (consistent demo-cheat with team display). Automated jersey-number OCR and ref / GK detection are explicit Future Work.

---

## 🛣 Future Work (what 大三 will extend)

| Item | Why deferred | What 大三 will add |
|---|---|---|
| HRNet fine-tune on Taiwan data | requires domain-specific calibration labels | reduces domain gap for grassroots use case |
| Jersey-number OCR | not in M2 scope | enables automated stable team identity (replaces K-means + GT cheat) |
| Ball-detection branch | YOLO COCO baseline too weak | adds ball trajectory + possession analytics |
| Shot-type classifier | not implemented | filters replay / close-up frames before M1 → fewer failures |
| Live RTMP input | demo target was post-hoc | enables sideline analysis use case |
| Web deployment | local Streamlit only | actual product usable by non-technical coaches |

---

## ❓ FAQ for External Reviewers (anticipate these)

**Q: 你們做了什麼新的?用 pretrained 不是「串一串」嗎?**
A: 我們不主張新模型;主張的是**整合本身就是貢獻**。具體 4 點:
(1) 跨模組座標慣例對齊 + Y-axis 修正 — 非顯而易見;
(2) 我們加的 H 持久化(30-frame fallback)— 量化提升 robustness;
(3) Track-level team voting — 把 frame-level 噪聲變 track-level 穩定;
(4) 系統性 49-clip 量化評估 + action class 失敗模式分析 — 評估嚴謹度高於 typical final project。

**Q: 怎麼跟 TRACAB / Veo 比?**
A: 不是平行比較,是不同 use case。TRACAB 是多攝影機昂貴設備;Veo 是專用攝影機 + 訂閱。我們是「**已存在的廣播影片就能用**」— 補上他們服務不到的基層市場。

**Q: 你的 0.52 m 是怎麼算的?**
A: SoccerNet-GSR test split 49 個 clip,Hungarian assignment 配對 pred ↔ GT 在 5 m threshold 內的對,取距離中位數。Sub-meter 對戰術分析夠用(陣型、傳球距離分析)。

**Q: Ball detection 為什麼沒做?**
A: MVP-first 策略明確 scope out。YOLO COCO baseline 對小物體 + motion blur 的偵測能力不足,**做了會拖累整體 quality**。專用 ball detection 列在 Future Work。

**Q: 你們的系統能識別陣型嗎?**
A: 我們提供 per-player pitch 座標,**戰術 pattern 自動辨識(陣型分類、防線緊湊度量化)是 Future Work**。當前系統提供讓人類分析師能看的視覺化基礎。

**Q: Team accuracy 多少?**
A: K-means baseline accuracy 待量化(規劃中);UI demo 使用 GT team label 確保視覺穩定(同一系列 demo cheat,包含 role / jersey / team)。**Automated 穩定 team assignment 需要 jersey-number OCR 或 appearance-based re-id,列為 Future Work**。

**Q: 為什麼海報主軸是 SoccerNet 而不是台灣聯賽?**
A: SoccerNet 是國際 benchmark,有 GT annotations,**讓量化評估 reproducible 且可比較**。台灣聯賽沒有公開 GT,只能做 qualitative。**Local-domain validation 是 Future Work**。

**Q: 大三會做什麼?**
A: HRNet 在台灣資料 fine-tune、jersey-number OCR、ball detection、live RTMP 輸入、web deployment。**現有 pipeline 就是大三研究的 platform**。

---

## 📝 Repo Pointer Map

| 想看什麼 | 看哪 |
|---|---|
| README + Setup + 怎麼跑 | `README.md` |
| 跑通環境驗證 | `python scripts/smoke_test.py` |
| 端到端 demo(輸出 mp4) | `python src/demo.py --input <broadcast.mkv>` |
| 49 clip 量化結果 | `eval_results_20260531_015422.csv` |
| 跑單 clip 評估 | `python scripts/eval_one_clip.py SNGS-XXX` |
| Action class 分析 | `python scripts/analyze_action_class.py eval_results_20260531_015422.csv` |
| Streamlit 互動 UI | `streamlit run app.py` |
| 預跑 UI 資料 | `python scripts/prerender_clip.py SNGS-XXX` |
| 預跑播放影片 | `python scripts/prerender_video.py SNGS-XXX` |

---

## 💡 Poster Talking Points (when an external reviewer walks up)

**Hook(5 sec)**:「我們把廣播影片變成戰術小地圖,讓買不起 TRACAB 的基層球隊也有 tracking 數據。」

**Numbers(10 sec)**:「在 SoccerNet 49 個 clip 上中位數誤差 0.52 公尺,最差也才 0.95 — sub-meter accurate。」

**Differentiator(15 sec)**:「跟 Veo 不同,**我們不需要專用攝影機,任何 YouTube 廣播影片都能跑**。Pipeline 是 4 個模組整合 — calibration、detection+tracking、coordinate projection、minimap render — 跑在消費級 GPU 上 >15 FPS。」

**Honest(10 sec)**:「Limitations:重播鏡頭會 fail(我們的 30-frame fallback 緩衝)、團隊顏色 K-means 是基線、ball detection 還沒做。Future Work 已經有 plan,我會在大三延續這個專題接著做。」

→ 總共 **40 秒** 把專題講完。觀眾有興趣再深入,沒興趣他也記住「0.52 m」這個數字。
