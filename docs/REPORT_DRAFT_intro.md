# Report Draft — Introduction

> Draft for the "Introduction" section of the final report. Polished
> prose; copy-paste / adapt into the report. ~700-900 words target.
> Edit placeholder citations [N] to match the report's reference style.

---

## 1. Introduction

### 1.1 Motivation

Tactical analysis in soccer relies on knowing where each player is on
the pitch. Professional clubs achieve this with multi-camera optical
tracking systems such as TRACAB or SportVU, installed and maintained
by vendors at upper-six-figure cost per stadium, or with subscription
single-camera systems such as Veo at approximately £400-£900 per year
plus dedicated camera hardware. These solutions are unavailable to
amateur, university (大專盃 in Taiwan), and grassroots leagues
(企甲, 木蘭 in Taiwan), where annual operating budgets do not
accommodate vendor installations or subscription cameras.

Yet **the input signal is increasingly accessible**: broadcast or
match footage of grassroots-tier matches is widely available on
YouTube, club channels, and league official streams. The technical
question becomes: given only commodity broadcast video and a
consumer GPU, **how close to professional-grade player tracking
can a pretrained-only pipeline achieve, without any fine-tuning or
custom-trained component?** Answering this question quantitatively
is the contribution of this work.

### 1.2 Problem statement

We address the **Game State Reconstruction (GSR)** task as formalized
by Somers et al. (CVPRW 2024) [1] and the accompanying SoccerNet-GSR
benchmark: from a single broadcast video, recover the per-frame
2D pitch coordinate of every player on the field plus their team
affiliation and (optionally) role and jersey number. Our scope
covers position and team identity; role and jersey number are
delegated to Future Work given resource constraints (see §1.4).

### 1.3 Related work and our design point

The SoccerNet 2024 Challenges Results [2] document sixteen
participating systems for the GSR task with a 23.36 - 63.81 GS-HOTA
range; the winner Constructor.tech [3] (Golovkin et al., CVPRW 2025)
sits at 63.81 GS-HOTA, achieved with a deeply trained stack: a
fine-tuned YOLOv5m detector, a custom SegFormer-based camera
parameter estimator with keypoint refinement, a DeepSORT tracker
augmented with appearance ReID, a custom team-identity classifier
trained on 311 distinct uniforms ("OkNet"), jersey-number OCR, and
multi-cue tracklet linking. The second-place entry achieves 43.15
GS-HOTA — less than two-thirds of the winner — demonstrating that
GSR competitive performance hinges on dataset-specific training
infrastructure beyond what a typical small team can deploy.

Our work occupies a **different and complementary design point**:

- **Trained components = 0**. Every model in our pipeline is a
  pretrained off-the-shelf checkpoint (YOLOv8m on COCO `person`;
  PnLCalib on SoccerNet calibration; ByteTrack default; sklearn
  K-means with hand-crafted HSV color features). No fine-tuning,
  no custom training, no per-domain labeled data.
- **Single-developer reproducibility**. A single user clones the
  repo, runs `pip install`, and obtains end-to-end output within
  fifteen minutes on a single consumer GPU (Section X).
- **Cross-domain ready**. Adapting to new broadcasts (e.g. Taiwan
  grassroots) does not require retraining; component swapping
  (newer pretrained backbones) suffices.

This design point fills a deployment gap that the GSR SOTA does not
address by design: the question of what a non-R&D-resourced user can
build using only the public ML ecosystem. We treat **this question
itself as the research contribution**, not the absolute accuracy
number.

### 1.4 Contributions

This report contributes four interlocking deliverables:

1. **An end-to-end pretrained-only pipeline** that produces a
   real-time tactical minimap from broadcast soccer video on a
   single consumer GPU at > 15 FPS. The architecture is fully
   documented and reproducible.

2. **Systematic quantitative evaluation on the SoccerNet-GSR test
   split** (49 clips × 30 s each, 1080p broadcast). Median per-clip
   position error is 0.52 m with every clip below 1 m. We additionally
   characterize a previously-undocumented **binary fail-safe failure
   mode**: when calibration succeeds, predicted positions are
   sub-meter accurate; when it fails, no output is emitted, never a
   degraded estimate. This property is empirically validated by a
   bimodal matching distribution across threshold variation (Section X).

3. **Four engineering ablations on the K-means team-assignment
   baseline**: (a) goalkeeper-position filtering, retained for its
   40 % relative reduction in failure-rate clips; (b) track-level
   voting with tracklet merging, reverted after a -2.5 pp mean
   regression caused by appearance-blind track linking; (c) DBSCAN
   substitution for K-means, reverted after a -3.8 pp regression
   driven by density-connected components not corresponding to teams;
   (d) Lab color-space substitution, reverted after a -17.5 pp
   catastrophic regression illustrating that perceptually-uniform
   features actively harm color-based team separation. These
   collectively demonstrate that K-means HSV is a hard local
   optimum within the unsupervised color-clustering paradigm.

4. **Cross-domain qualitative validation** on a Taiwan-league
   broadcast clip (Section X), establishing that the pretrained-only
   pipeline transfers to non-SoccerNet broadcast without modification,
   while exposing calibration as the dominant domain-gap bottleneck.

We also present a **deployment characterization** (install time, disk
footprint, GPU requirement, required engineering expertise) that
quantifies the practical accessibility of our pipeline versus the
GSR SOTA — the operational dimension along which we are not merely
competitive but representative of an entirely different user base.

### 1.5 Report structure

Section 2 reviews related work in soccer video understanding, with
particular focus on the SoccerNet challenge ecosystem and prior
team-assignment methods. Section 3 describes our pipeline architecture
and the two engineering contributions to the baseline (H-persistence
fallback, GK position filter). Section 4 presents the quantitative
evaluation on SoccerNet-GSR including all four engineering ablations.
Section 5 covers the cross-domain qualitative validation on Taiwan
broadcasts. Section 6 discusses limitations and the five-tier Future
Work roadmap. Section 7 concludes.

---

## Placeholder references (to formalize during final pass)

[1] Somers, V., et al. "SoccerNet Game State Reconstruction:
End-to-End Athlete Tracking and Identification on a Minimap."
CVPR Workshops 2024. arXiv:2404.11335.

[2] Cioppa, A., et al. "SoccerNet 2024 Challenges Results."
arXiv:2409.10587, 2024.

[3] Golovkin, V., et al. "From Broadcast to Minimap: Achieving
State-of-the-Art SoccerNet Game State Reconstruction." CVPR
Workshops 2025, pp. 6074-6084. arXiv:2504.06357.

---

## Editor notes (for you to decide before final)

- **[Section X] placeholders**: replace with actual section numbers
  once the full report structure is finalized (likely §4, §5, §6).
- **Length**: this draft is ~900 words for §1. Could expand or
  trim depending on report length budget.
- **Tone**: deliberately positions us as "different design point",
  not "we lose to SOTA". If you want a softer or sharper tone
  ask Claude.
- **The "binary fail-safe" claim in §1.4 contribution (2)** is a
  novel observation — make sure §4 Results includes the explicit
  evidence (threshold sensitivity flat curve at 87→90 % matched).
- **Taiwan validation** referenced in (4) of contributions — depends
  on having `docs/REPORT_DRAFT_taiwan.md` finalized.
