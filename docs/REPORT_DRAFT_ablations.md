# Report Draft — Engineering Ablations on K-means Team Assignment

> Draft for the Methodology + Results sections of the final report.
> Covers the three engineering experiments performed on top of the
> K-means HSV baseline. Polished sentences; copy-paste into the report
> after Methodology overview.

---

## Methodology: K-means Baseline + Engineering Ablations

### Baseline setup

Each detected player bounding box is cropped to its upper half (jersey
region) and converted to HSV. The H and S channel medians (excluding V
for lighting invariance) form a 2-dimensional feature per detection.
A K-means clusterer with K = 2 is fit once after a 100-frame warmup
phase, accumulating ~500-2000 jersey samples per clip. Subsequent
detections are assigned to the nearest cluster centroid and labeled as
team 0 or team 1. Cluster index assignment is matched to GSR ground
truth team labels (left / right) via the better of two possible
mappings; reported accuracy is the per-detection match rate against
GT team.

### Three engineering ablations

Three modifications were systematically evaluated on the full SoccerNet-
GSR test split (49 clips):

**(1) GK position filter**: During the warmup-sample collection phase
*only*, detections whose projected pitch coordinate is within 5 m of
either goal line (X < 5 or X > 100) are excluded from the K-means
training buffer. The rationale is that goalkeepers wear jerseys
significantly different from their team's outfield kit, which biases
the K-means cluster centroids away from the two-team color geometry.
GKs are still assigned team_id at prediction time; we just prevent
them from poisoning the fit.

**(2) Track-level voting with optional tracklet merging**: Rather than
scoring each per-frame K-means team_id independently, we aggregate
across each ByteTrack track_id by majority vote, computing one
canonical team_id per track. As an extension, we additionally apply
greedy tracklet merging before voting: pairs of tracklets are linked
when (a) the temporal gap between one tracklet ending and another
beginning is ≤ 30 frames, (b) the spatial gap on the pitch is ≤ 5 m,
and (c) the canonical team_ids are consistent. The intuition is to
recover from ByteTrack identity drops caused by brief occlusion.

**(3) DBSCAN clustering**: Substituting density-based DBSCAN for
K-means, motivated by recent applied work (MDPI Sensors 2026 on
football possession analysis) that reports DBSCAN as effective for
jersey-color team classification. DBSCAN does not require pre-
specifying the number of teams; it identifies density-connected
clusters and labels sparse outliers as noise. We tuned eps and
min_samples on three representative clips before launching a full
evaluation. The 2 largest non-noise clusters' centroids serve as team
centers at prediction time, with K-means as fallback if DBSCAN finds
fewer than 2 clusters.

---

## Results: Engineering Ablation Summary

| Configuration | Mean accuracy | Median | Clips < 60 % | Clips ≥ 80 % | Δ vs vanilla |
|---|---|---|---|---|---|
| Vanilla K-means HSV | 66.8 % | 66.2 % | 10 / 49 (20.4 %) | 4 / 49 | — |
| **+ GK position filter** | **67.8 %** | **67.2 %** | **6 / 49 (12.2 %)** | 4 / 49 | **+1.0 pp** ← retained |
| + Track vote + merge | 65.3 % | 64.3 % | 19 / 49 (38.8 %) | 6 / 49 | -1.5 pp (reverted) |
| + DBSCAN (eps=10, ms=10) | 64.0 % | 63.5 % | 16 / 49 (32.7 %) | 2 / 49 | -2.8 pp (reverted) |
| + Lab color space (3-clip pilot only) | 54.4 % | 52.5 % | catastrophic | — | -17.5 pp (reverted) |

(Δ-vs-vanilla is mean-accuracy difference relative to vanilla K-means.)

### (1) GK position filter: retained

GK filtering yields a modest but *targeted* mean improvement of +1.0 pp,
with the more meaningful effect on failure-rate clips (those below
60 %): the count drops from 10 to 6, a 40 % relative reduction. The
largest single-clip gains concentrate on previously failing clips —
SNGS-140: 57.2 → 70.3 % (+13.1 pp), SNGS-147: 51.4 → 60.3 % (+8.9 pp).
Easy clips (already accurate) are unaffected within noise. The
distribution of improvement (9 / 49 clips improved >1 pp, 37 / 49
unchanged, 3 / 49 marginally regressed) suggests GK confusion is the
dominant K-means failure mode for a specific subset of clips rather
than a uniform contamination. We retain GK filter as the final K-means
baseline configuration.

### (2) Track-level voting + merging: reverted

Voting alone is benign (track-level majority is closely related to
the most common per-frame K-means assignment), but greedy tracklet
merging at our parameter setting (30-frame gap / 5 m spatial)
introduces severe regressions on 26 / 49 clips, with the worst
clip (SNGS-118) dropping 17.1 pp. The mechanism: greedy spatial-
temporal linking has no appearance prior, so it readily links
tracklets belonging to *different* players whose paths happened
to cross near the time of an occlusion event. The merged tracklet
then carries a mix of two teams' detections, and the team vote on
the merged identity becomes unreliable. Across 49 clips this
regression dominates the 10 / 49 cases where voting recovers
fragmented identities of the same player. We attribute the failure
to the absence of learned similarity features — unsupervised
post-hoc track linking is unreliable without appearance ReID
embeddings.

### (3) DBSCAN: reverted

DBSCAN with eps = 10 / min_samples = 10 engaged (avoided fallback)
on 17 / 49 clips and fell back to K-means on 32 / 49 (insufficient
density to form ≥ 2 clusters). Of the engaged clips, 15 / 17
regressed (worst: SNGS-128 dropped 30.9 pp); only 1 marginally
improved (+2.5 pp on SNGS-135). The failure mechanism: DBSCAN
identifies the 2 largest *density-connected* sub-clusters, which
do not necessarily correspond to the two team-color groups —
density-connected components can chain through goalkeeper / referee
colors or lighting gradients. Sparse-but-coherent team-color samples
get classified as noise, removing legitimate evidence from the team
centroids. With looser eps = 20 (an earlier experiment), DBSCAN
collapsed all samples into a single cluster on all three pilot clips
and always fell back to K-means. Density clustering on 2-D HSV is
unsuitable for this task at our sample scale (~1000 warmup samples
per clip).

### (4) Lab color space (a*+b* features): reverted

We further hypothesized that Lab is a more perceptually-uniform
chrominance plane than HSV and might improve clustering for similar-
colored teams. On three pilot clips, however, mean accuracy collapsed
from 71.9 % (HSV+GK baseline) to 54.4 % (Lab+GK), with SNGS-119 and
SNGS-148 each regressing by > 20 pp. We attribute the failure to a
mismatch between Lab's design objective and our task: Lab is engineered
so that euclidean distance approximates human-perceived color similarity,
which actively groups *perceptually-similar* colors (e.g., a team's
primary kit and an off-shade of it under different lighting). For
team-color clustering we want the opposite — a metric that separates
team-distinct colors and tolerates intra-team lighting variation. HSV's
H channel (circular hue) is structurally a better discriminator for
the "red vs blue" type of separation we encounter. We did not pursue
a full 49-clip Lab evaluation given the catastrophic 3-clip result.

### Combined interpretation

Three of four modifications regressed; the one that worked (GK filter)
gains primarily on failure-mode clips rather than across the board.
This pattern indicates that **K-means HSV is a hard local optimum
within unsupervised 2-D color clustering**: marginal restructuring of
the same paradigm (different algorithm, post-hoc aggregation) does
not yield meaningful improvement, and can degrade performance when
the modification introduces incorrect prior assumptions (density
connectivity → team membership; spatial proximity → identity).

Substantial gains require **leaving the unsupervised-color paradigm**:
jersey-number OCR (the dominant component of SoccerNet GSR Challenge
2024 winners) or appearance-based ReID embeddings trained on broadcast
data. Both are listed in Future Work; both require labeled training
data and model fine-tuning beyond the scope of this single-developer
baseline study.

---

## 5-Tier Team-Assignment Roadmap

For the Future Work section, the team-assignment improvement options
sit on a 5-tier ladder, in order of expected accuracy and engineering
cost:

| Tier | Approach | Expected accuracy | Engineering cost |
|---|---|---|---|
| 0 (ours, baseline) | K-means HSV + GK position filter | 67.8 % mean | ~0.5 day |
| 1 | Color-space swap (Lab) + K=3 outlier detection | est. +0-5 pp | ~1 day |
| 2 | Color histograms + GMM with manual seed | est. +5-15 pp | ~3 days |
| 3 | Person Re-ID embedding (pretrained, e.g. OSNet) for team clustering | est. +15-25 pp | ~1 week |
| 4 | Jersey-number OCR + team-mapping registration | est. +25-30 pp (approach SOTA) | ~2 weeks |
| 5 (SOTA) | End-to-end trained team-identity classifier (e.g. OkNet on 311 uniforms) + ReID + OCR fusion | est. 95 %+ | months (industrial team) |

We sit at Tier 0 by design (zero-training pretrained baseline). Each
tier above requires increasing training infrastructure, labeled data,
and engineering time. The 5-tier roadmap is the natural progression
for the system into junior-year (Tier 1-2 prototyping) and graduate-
level (Tier 3-4) extensions.
