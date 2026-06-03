# Detection 改進方法 + Related Work 文獻整理

寫於 6/3 凌晨。早上 + 寫報告 Related Work 時看。

---

## Part 1:Detection 改進方法(類似 team assignment 的層級)

當前:**YOLOv8m(COCO `person` class)+ ultralytics ByteTrack,沒 fine-tune**。

| Tier | 方法 | 工程量 | 預期提升 | 風險 |
|---|---|---|---|---|
| **0(我們)** | YOLOv8m + ByteTrack,no fine-tune | — | baseline | — |
| **1** | 換更大模型(YOLOv8l / YOLOv8x)+ 調 NMS / conf | 1 hr | +3-5% mAP | 低,但慢 2-3x |
| **2** | 在 SoccerNet-Tracking subset fine-tune YOLO | 1-2 天 | +5-10% mAP | 中,要 GPU time |
| **3** | 換 RT-DETR / YOLOv10(2024-25 新架構)+ fine-tune | 2-3 天 | +5-15% mAP | 中,新 framework debug |
| **4** | 多類別偵測(player / GK / ref / ball / coach)而非單一 person class | 3-5 天 | 多 modality output | 高,需要新標註 |
| **5** | TrackLab framework(SoccerNet 官方 baseline 用的)整套換 | 1 週+ | 對齊 SOTA | 高,重構整個 M2 |

### 偵測現有 limitation 寫進 Limitations 章節

> 「Our M2 uses pretrained YOLOv8m on the COCO `person` class without fine-tuning. This generic detector misses small distant players (occupying <0.1% of frame area) and confuses player categories (GK, referee). Future work directions, in increasing difficulty:
> (a) fine-tune YOLO on SoccerNet-Tracking annotations;
> (b) adopt RT-DETR / YOLOv10 as backbone;
> (c) multi-class detector covering players, goalkeepers, referees, and ball.」

### 跟 team assignment 的 5-tier 對齊

```
Detection:    Tier 0 (us)  →  Tier 1-2 (大三上)  →  Tier 3-4 (大三下)  →  Tier 5 (碩班)
Team assign:  Tier 0 (us)  →  Tier 1-2 (大三上)  →  Tier 3-4 (大三下)  →  Tier 5 (碩班)
Calibration:  Tier 0 (PnLCalib pretrained)  →  fine-tune on local data (大三)
Ball:         Not done (Future Work,大三上接)
```

**完整 5 級進化路線寫進 Future Work** → 老師問「你大三要幹嘛」答得出具體 plan。

---

## Part 2:Related Work — 整理到的關鍵文獻

### 🌟 Tier S — 跟我們**最直接相關**的兩篇必引

#### [1] Somers et al. 2024 — **SoccerNet GSR Baseline Paper(CVPR 2024 Workshop)**
**Title**: SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and Identification on a Minimap
**arxiv**: 2404.11335
**會議**: CVPRW 2024

**為什麼必引**:**這篇定義了 GSR task 本身**,我們用的 SoccerNet-GSR test set 跟 GS-HOTA metric 都來自這篇。**我們的 pipeline 是這篇 Baseline 的「更簡化、單人實作版」**。

關鍵內容:
- 介紹 SoccerNet-GSR 資料集(200 個 30 秒 clip,9.37M pitch line points,2.36M athlete positions with role/team/jersey)
- 提出 GSR-Baseline pipeline:**YOLOv8(没 fine-tune)** + TrackLab + 多 sub-task 整合
- 提出 GS-HOTA 評估 metric
- Codebase: https://github.com/SoccerNet/sn-gamestate

**我們報告 Methodology / Related Work 寫法**:
> 「Our pipeline architecture follows the GSR-Baseline established by Somers et al. [1], integrating pretrained calibration, detection, tracking, and projection modules. We deviate by: (a) using PnLCalib instead of their TVCalib variant; (b) adding our H-persistence fallback mechanism (Section X); (c) using a simpler K-means team assignment baseline for measurable accuracy analysis.」

#### [2] Anonymous(?)2025 — **From Broadcast to Minimap: SOTA on SoccerNet GSR**
**arxiv**: 2504.06357(2025 年 4 月)

**為什麼必引**:**標題跟我們一模一樣的 paper**,目前 SoccerNet-GSR 上 SOTA。校外老師如果聽過這篇,你要能說「我們知道這篇,我們是 baseline 版,目標不同」。

關鍵內容:
- **Fine-tuned YOLOv5m**(他們 fine-tune 過 → 比我們強)
- **SegFormer-based camera parameter estimator**(用 SegFormer 取代 PnLCalib)
- **DeepSORT 加 re-identification**(不是 ByteTrack)
- **Orientation prediction**(預測球員面向)
- **Jersey number recognition**(就是我們 Future Work 那塊)

**我們報告 Related Work 寫法**:
> 「[2] achieves state-of-the-art on SoccerNet-GSR by fine-tuning YOLOv5m, using SegFormer-based camera estimation, and integrating jersey number OCR. Our work targets a different design point: a minimal-fine-tuning baseline using only pretrained off-the-shelf components, prioritizing reproducibility and deployability for grassroots use cases over benchmark leadership. The performance gap between our baseline (0.52m median error) and [2]'s SOTA quantifies the contribution attributable to fine-tuning and component-specific training.」

→ **這段話神好用** — 既承認 SOTA 比你強,又解釋你為什麼不追 SOTA。

### Tier A — 重要支撐文獻

#### [3] Survey: Deep Learning in Soccer Videos Analysis(Springer 2022)
**期刊**: Multimedia Systems
**Title**: Use of deep learning in soccer videos analysis: survey

**怎麼用**:Related Work 章節開場,**從 survey 引出整個領域**。一句話:
> 「Soccer video understanding via deep learning has been extensively surveyed [3], spanning player detection, ball tracking, event detection, and tactical analysis.」

#### [4] BroadTrack 2025 — Broadcast Camera Tracking for Soccer
**作者**: Magera et al. 2025

**怎麼用**:可選引用,如果報告討論 calibration 細節時提到。「Recent work [4] addresses broadcast camera tracking as a complementary problem to per-frame calibration.」

#### [5] YOLOv8 + ByteTrack Soccer 教學 / GitHub repo
- Darkmyter / Football-Players-Tracking (GitHub)
- AmmarMohamed0 / Football-Analysis-System (GitHub,YOLO11 + ByteTrack)
- Medium tutorial: Mukherjee, "Tracking Football Players with YOLOv5 + ByteTrack"

**怎麼用**:**證明我們的 stack 是社群驗證過的標準組合**,不是 cherry-picking。
> 「The YOLOv8 + ByteTrack combination has been widely adopted in open-source soccer analytics implementations [5][6][7], validating it as the canonical pretrained-baseline architecture for player tracking from broadcast video.」

### Tier B — 補強引用(寫到再加)

- **Wang 2025**: YOLOv5 + DeepSORT 加 attention mechanism for occlusion robustness
- **Adaptation of YOLOv7_tiny for soccer ball detection with DeepSORT semi-supervised**(2023 PMC)— 引用點:ball detection 的難度

### 我們 Related Work 章節骨架

```markdown
## Related Work

### Soccer Video Understanding
Deep learning approaches to soccer video analysis are extensively surveyed
in [3], covering player detection, ball tracking, event detection, and
tactical state reconstruction.

### Game State Reconstruction
GSR was formally introduced by Somers et al. [1] alongside the
SoccerNet-GSR dataset and the GS-HOTA evaluation metric. Their
GSR-Baseline integrates pretrained YOLOv8 with TrackLab for multi-object
tracking, providing the reference architecture our system mirrors. The
state-of-the-art on SoccerNet-GSR is held by [2], which extends the
baseline with fine-tuned YOLOv5m, SegFormer-based calibration, and
DeepSORT-based re-identification with orientation and jersey number heads.

### Pretrained Detection + Tracking Pipelines
The YOLOv8 + ByteTrack combination has emerged as a canonical pretrained
baseline for player tracking from broadcast soccer video [5][6][7]. Recent
improvements include attention-augmented YOLOv5 for occlusion robustness
(Wang 2025), specialized small-object detectors for ball tracking [8], and
broadcast camera tracking decoupled from per-frame calibration [4].

### Camera Calibration
Our calibration module builds on PnLCalib (HRNetv2-based pitch keypoint
detection). Alternatives in the literature include TVCalib (used in [1])
and SegFormer-based parametric estimation [2].

### Our Position
Our work occupies a deliberate design point distinct from the SOTA [2]:
we use only pretrained, off-the-shelf components without dataset-specific
fine-tuning, prioritizing reproducibility and accessibility for
grassroots use cases over benchmark performance. Our quantitative
contributions are (i) systematic evaluation across the full 49-clip
SoccerNet-GSR test set, (ii) ablation of an engineering addition
(H-persistence fallback) showing measurable coverage gains, and (iii)
empirical characterization of a fail-safe binary failure mode.
```

---

## 對你的策略影響

知道 (1) (2) 這兩篇後:

### 報告 framing 必須調整
**之前我們的 framing**:「沒有開源 broadcast-to-minimap 方案」 → **不正確**。Somers 2024 那個 GitHub repo 就是。

**新 framing**(誠實版):
> 「The SoccerNet-GSR baseline [1] establishes the canonical architecture; we provide a simplified single-developer implementation that prioritizes reproducibility and grassroots-tier accessibility over benchmark performance.」

或更謙虛:
> 「Our pipeline is a re-implementation of the GSR-Baseline architecture, with engineering additions (H-persistence, action-class failure analysis) targeted at robustness for non-elite use cases.」

→ **這樣寫不會被「你抄人家」質疑**,而且老師看了會覺得「啊這學生有讀文獻,知道自己在哪」。

### Future Work 寫法強化
看了 [2] 你的 Future Work 可以直接 align:
> 「Future work follows the trajectory from baseline to SOTA established by [2]: (a) fine-tune detection on SoccerNet-Tracking; (b) replace calibration backbone with parametric estimator; (c) integrate jersey-number OCR; (d) add re-identification module for stable cross-track identity.」

### 校外老師可能問的問題 + 答案

**Q: 你知道 arxiv 2504.06357 嗎?他們的數字比你好很多。**
A: 「知道。他們用 fine-tuned YOLOv5m + SegFormer + jersey OCR,是 SOTA。我們的 design point 不同 — 用純 pretrained 元件,priority 是 reproducibility 跟 deployability。我們的 0.52m 跟 SOTA 的 gap 量化了 fine-tuning 加上 specialized OCR 的價值。」

**Q: 那你的貢獻是什麼?**
A: 「**整合工程**(模組間 contract、座標慣例)、**評估方法**(49 clip 系統性 + action class 分析)、**failure mode 特性化**(fail-safe binary behavior 是我們發現的)、**H-persistence 工程改進**(ablation 證實 +12.9% coverage)。」

**Q: 大三會做什麼?**
A: 「會沿著 [2] 那條路走 — fine-tune YOLO、加 jersey OCR、加 ReID。我們先用 baseline 鋪 platform,大三推進到 SOTA 等級。」

---

## 下載連結

| Paper | URL |
|---|---|
| [1] Somers 2024 GSR Baseline | https://arxiv.org/abs/2404.11335 |
| [2] Broadcast to Minimap SOTA | https://arxiv.org/abs/2504.06357 |
| [3] Soccer DL Survey | https://link.springer.com/article/10.1007/s00530-022-01027-0 |
| GSR codebase | https://github.com/SoccerNet/sn-gamestate |

**早上至少把 [1] 跟 [2] 各掃一遍 abstract + figure**,確認沒誤解他們的方法,寫 Related Work 時引得乾淨。

---

## 一句話晚安

知道有 (1)(2) 兩篇神文獻**不會降低你的 contribution**,反而**讓你 framing 更誠實、Future Work 更有 roadmap**。**沒 review 文獻才尷尬**,知道後反而從容。

睡好。
