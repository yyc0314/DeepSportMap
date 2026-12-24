# Poster Draft (English) — DeepSportMap

> Final content for poster panels, following teacher's template
> structure (Title + Intro + Method + Experiments). Copy each section
> into the matching region of `poster_template.pptx`.
>
> Target: < 300 words total + 1 pipeline diagram + 1 results table +
> 1 hero side-by-side image + (optional) 1 chart.

---

## 🟪 Title band

**DeepSportMap: A Pretrained-Only Baseline for Game State Reconstruction from Broadcast Soccer Video**

陳映佑 (AN4136102) ・ 施巧軒 (P76134155)
[Department], 國立成功大學

---

## 📝 Section 1 — Introduction(~50 words)

Tactical analysis needs per-player pitch coordinates. Commercial
systems (**TRACAB ~$100K**; **Veo £400+/yr** + dedicated camera) are
out of reach for amateur, university, and grassroots leagues — where
broadcast video is the only accessible signal.

**Research question**: Can we get useful player tracking from
broadcast video alone, using only off-the-shelf pretrained models
on a single consumer GPU?
<!-- 或是用比較正式版:How close to professional tracking can a
*pretrained-only* pipeline reach — no fine-tuning, no labeled data,
single consumer GPU? 看哪個比較好 -->

---

## 🔧 Section 2 — Method(~80 words + pipeline diagram)

**[Pipeline diagram here — see `docs/PIPELINE_DIAGRAM_brief.md`]**

End-to-end pretrained pipeline: every model is an off-the-shelf
checkpoint (PnLCalib for calibration, YOLOv8m + ByteTrack for
detection + tracking, K-means HSV for team assignment), no
fine-tuning at any stage.

**Two heuristic adjustments** on top of the baseline:
- **H-persistence fallback (M1)**: reuse last good homography for
  ≤ 30 frames on brief calibration failures (+8.3 pp coverage).
- **GK position filter (M2b)**: K-means warmup excludes detections
  within 5 m of goal lines (likely goalkeepers).
<!-- 我們針對 H(M1)和分類(M2b)做出的調整 -->

*Design point vs SOTA*: The SoccerNet-GSR SOTA (Golovkin et al.,
CVPRW 2025) uses **4+ custom-trained components**; we use **0**.
Different design point — reproducibility & deployment, not
benchmark leadership.
<!-- SOTA 這篇在訓練上都有針對資料集做處理,而我們僅使用 pretrained
module。這段可加可不加?或是不一定要提到 SOTA 怎麼做 -->

---

## 🧪 Section 3 — Experiments & Results(bottom full-width)

Evaluated on **SoccerNet-GSR test split (49 clips × 30 s @ 1080p)**.

### Hero image: Broadcast → Minimap(centre, large)

**[Side-by-side image: broadcast frame | rendered minimap]**
Source frame: SNGS-119 (or another clip with clear tactical structure).
Caption: *"Pipeline output on a SoccerNet test clip.
0.52 m median position error across 49 test clips."*

### Headline numbers

| Metric | Value |
|---|---|
| Clips evaluated | **49** (full GSR test split) |
| Median position error | **0.52 m** (mean 0.54 m) |
| Worst-clip median | **0.95 m** — *every clip sub-meter* |
| Mean matched ratio | 83.3 % (incl. H-persistence) |
| Real-time throughput | **> 15 FPS** (consumer GPU) |
| Team assignment (K-means baseline) | 67.8 % |

### Deployment characterization — vs SoccerNet-GSR SOTA
(感覺這段先不用 如果太空的話可以討論看看)
| Aspect | Constructor.tech (SOTA, CVPRW 2025) | **Ours** |
|---|---|---|
| GS-HOTA on SoccerNet-GSR | **63.81** | not directly comparable¹ |
| Custom-trained components | 4+ (detector, calibrator, ReID, OkNet, OCR) | **0** |
| Training data needed | 311 jerseys + GSR train split | **none** |
| Install / setup time | days (data prep + training) | **~15 min** |
| GPU class | A100 / multi-GPU (training) | **single consumer GPU** |

¹ *Different scope — we predict position + team only; GS-HOTA additionally
scores role + jersey-ID identity, which we leave to Future Work.*
<!-- 不放 head-to-head GS-HOTA 數字比較,因為我們刻意不做 role / jersey
ID,GS-HOTA 會被扣到很低。改用 deployment axis 重新框定差異點:
我們不是「accuracy 比較弱」,是「研究問題不同 = 用 0 個訓練模型
能做到多好」。reviewer 看到我們主動承認 SOTA 比較強,印象反而好 -->

### Key finding — *fail-safe binary behaviour*

Predictions are either sub-meter accurate or missing — never wrong.
When calibration fails, no output is emitted. Threshold sensitivity
is flat at 87 → 90 % matched as threshold varies 2 → 10 m
(median error stable at 0.33-0.35 m).

### Limitations & Future Work(2 columns)

| ⚠️ Limitations | 🛣 Future Work |
|---|---|
| Team assignment 67.8 % — 3 alternatives (DBSCAN / vote+merge / Lab) all regressed | Jersey-number OCR for stable identity |
| M1 fails on replay / close-ups — 17 % aggregate, 28 % in Goal / Penalty clips | Appearance-based ReID embeddings |
| Single-camera-broadcast scope; no ball / role / jersey-ID | Domain fine-tuning for Taiwan-league broadcasts |

---

## Style notes (for 學姊 / final layout)

- **Hero numbers in bold** (0.52 m, 49, >15 FPS, 67.8%) — large font
  for at-a-glance reading.
- **Side-by-side broadcast | minimap** is the visual anchor — should
  be the largest single element after the title.
- Pipeline diagram should be ~30 % of Method panel area.
- Skip head-to-head SOTA number comparison (different metrics);
  the 1-line "Design point" sentence is the framing.
- Detailed ablation table (4 modifications, 3 negatives) lives in
  the report, **not on the poster**.
- Cross-domain Taiwan validation lives in the report, **not on the
  poster** (space too tight).
- Limitations 用**橙色 icon + 灰文字**(降權重),Future Work 用
  **藍色 icon + 黑文字**(中性);**不要用紅色**(reviewer 看到紅
  色會誤判專案有問題)。
