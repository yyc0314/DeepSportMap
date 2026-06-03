# Team Assignment 改進方法 — 詳細介紹

3 個我們明天可以試的方法,從**最簡單**到**最強但風險最高**。寫於 6/3 凌晨。

---

## 0. 我的最強推薦(不在表格但是真的最該先做)

**GK 位置 filter**(15 min,昨晚提過的)

```python
# team_color.py 的 process() 收 warmup 樣本時加一行:
if d['pitch_xy'] is not None:
    X, Y = d['pitch_xy']
    if X < 5 or X > 100:
        continue   # 跳過球門區附近的 detection,大概率是 GK
```

**為什麼**:你 (c) 數據裡 SNGS-147 只有 51%,**幾乎肯定是 GK 把 K-means 帶歪**。排除 GK 後 fit 出來的 cluster centers 就只代表「外場兩隊」,SNGS-147 應該回到 70%+。

**工程量 15 min,先試這個**。下面 3 個是 GK filter 跑了還不夠再考慮。

---

## 方法 1:K=3 抓 outlier cluster

### 概念
現在 `KMeans(n_clusters=2)` **強迫每個人分到 A 或 B**。改成 `KMeans(n_clusters=3)`,期待第 3 群會自然形成「非球員群」(裁判 + GK + 怪人)。

### 為什麼可能有效
- 裁判跟 GK 球衣顏色跟兩隊都不一樣
- K=2 時他們被硬塞 → 拖歪兩個 cluster centers
- K=3 時他們**自然聚成獨立群** → 兩個「真球員 cluster」變乾淨

### 怎麼識別第 3 群是 outlier?
3 種啟發式可選:
1. **Member count 最少** → 通常只有 1-3 個裁判 vs 兩隊各 11 人 → 第 3 群必然小
2. **離另兩群最遠** → 顏色最異常的就是非球員
3. **member 位置最分散** → 裁判全場跑,球員聚在一塊

### 實作骨架

```python
# team_color.py
def _fit(self):
    X = np.stack(self._buffer)
    # K=3
    self._kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X)
    # 找最小 cluster
    labels, counts = np.unique(self._kmeans.labels_, return_counts=True)
    self._outlier_cluster = int(labels[np.argmin(counts)])
    # 剩下兩個是真球員 team
    self._team_clusters = [int(c) for c in labels if c != self._outlier_cluster]

def _predict(self, color):
    cluster = int(self._kmeans.predict(color.reshape(1, -1))[0])
    if cluster == self._outlier_cluster:
        return None   # 標記非球員,不顯示在 minimap
    return self._team_clusters.index(cluster)   # 0 or 1
```

### 預期效果
- 65.8% → **70-75%**
- SNGS-147 從 51% → **60-70%**(主要受惠者)
- 副效果:**真實 ref 偵測能力**(不用 GT cheat 也能濾)

### 風險
- 兩隊球衣顏色很像時,K-means 可能**把一隊內部分成 2 群**而不是 1 outlier + 2 teams
- 「最小 cluster」啟發式有時失準(例如其中一隊只剩 3 個 visible)

### 工程量
**30 min** code + **15 min** 重跑 3 clip 驗證。

---

## 方法 2:Lab color space + 全 histogram

### 概念
**現在**:每個球員 → 取上半 bbox HSV 的 (H, S) 中位數 → **2 維 feature**。
**改進**:Lab 色彩空間取 (a, b) 通道 → 算 8×8 histogram → **64 維 feature**。

### 為什麼 Lab 比 HSV 好
- **HSV 的 H 是角度**(0-360°循環),歐式距離不對(紅 0° vs 紫 350° 看起來像,但數值距離 350)
- **Lab 是感知一致的**:歐式距離 ≈ 人眼感覺的顏色差
- **a 軸 = 綠-紅**、**b 軸 = 藍-黃** → 球衣分隊最相關的兩維
- **L (亮度) 不用** → 光照不變

### 為什麼 histogram 比 median 好
- 中位數把一件球衣**壓縮成 1 個顏色** → 丟掉條紋 / logo / 圖案資訊
- 像 Arsenal 客場(紅白條紋):中位數 = 粉紅 ❌
- Histogram = 「60% 紅、40% 白」→ 保留 jersey pattern ✓

### 實作骨架

```python
def extract_jersey_color(frame_bgr, bbox):
    # ... clamp + crop upper half (same as before)
    patch_bgr = frame_bgr[y_top:y_bot, x_left:x_right]
    patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2Lab)
    a = patch_lab[:, :, 1].ravel()
    b = patch_lab[:, :, 2].ravel()
    hist, _, _ = np.histogram2d(a, b, bins=8, range=[[0, 256], [0, 256]])
    return (hist.flatten() / hist.sum()).astype(np.float32)
    # 回傳 64 維 normalized histogram
```

K-means 跑在 64 維 → 比 2 維有 32 倍資訊量。

### 預期效果
- 65.8% → **75-85%**(對複雜球衣最有效)
- 失敗 case(SNGS-147)看 GK 顏色多異常,可能 50% → 65%

### 風險
- **64 維 K-means 對樣本數比較敏感** → warmup_frames 可能要從 100 拉到 200
- **計算稍慢**(每幀做 histogram 比 median 慢 5-10x,但 absolute 還是 < 5ms)
- **debug 困難**:64 維 cluster centers 看不出意義,要靠 visualization

### 工程量
**1 hr** code(寫 + 測 + 調 warmup_frames)+ **15 min** 重跑驗證。

---

## 方法 3:Pretrained Person ReID embedding

### 概念
不用手刻 color feature,**直接用預訓練的「Person Re-Identification」模型**抽 embedding。

Re-ID model 原本是給監視器的「**這支影片裡的這個人,是不是另一支影片裡那個人**」task 訓練的,**已經學會「同 outfit → 接近 embedding」**。直接拿來分隊。

### 為什麼這個會大躍進
- 受過 millions of person crop 訓練 → **比手刻 color feature 強很多**
- 對 pose / lighting / 部分遮擋都 invariant
- Embedding 通常 512 維或 2048 維,**比 64 維 histogram 還豐富**
- 工業界(TRACAB、Veo 內部)就是這條路線

### 怎麼做(高層)

```bash
pip install torchreid
```

```python
import torchreid
model = torchreid.models.build_model(name='osnet_x1_0', num_classes=1, pretrained=True)
model.eval().cuda()

def extract_jersey_embedding(frame_bgr, bbox):
    crop = frame_bgr[y1:y2, x1:x2]
    crop_resized = cv2.resize(crop, (128, 256))  # ReID 標準輸入
    tensor = torchvision.transforms.functional.to_tensor(crop_resized).cuda().unsqueeze(0)
    with torch.no_grad():
        embedding = model(tensor).cpu().numpy().flatten()
    return embedding   # 512 維
```

K-means K=2 在 512 維 embedding 上。

### 預期效果
- 65.8% → **85-92%**(如果順利)
- 真正逼近商用系統水準
- 同時解 GK 問題(GK embedding 跟兩隊都遠 → K=3 + outlier 可以順手做)

### 風險(高!)
1. **新依賴**:torchreid 跟現有 torch 2.3.1 可能衝突,debug 1-2 hr 起跳
2. **慢**:ReID 推論每張 ~10ms,整個 clip 加 ~7.5 sec(可接受)
3. **memory**:512 維 × 數萬樣本 → 幾百 MB,要管理
4. **模型選擇**:torchreid 有 20+ 模型,選錯效果差很多
5. **transfer 失敗**:ReID 模型訓練於監視器影片,**球場拍攝風格不同**,可能不 transfer
6. **時間風險**:整套搞下來 **4-6 hr**,失敗就 4-6 hr 蒸發

### 工程量
- 安裝 + verify:30 min
- 接 pipeline:1 hr
- Debug + 調 warmup:1-2 hr
- 重跑驗證:30 min
- **總計 3-4 hr 順利,~6 hr 不順利**

### 我的建議
**這週不做**。理由:
- 風險太高,失敗代價是時間
- 即使成功,**寫成 v1.5 / 大三 first feature 比塞進這週 polish 階段強**
- 6/9 交完接著做更有意義(可以細調、報告寫得透)

---

## 明天動哪個的決策樹

```
1. 早上先做 GK 位置 filter (15 min)
   ↓
2. 跑 analyze_team_accuracy 3 clip 看數字
   ↓
3a. 如果改善大(> 75%) → 收工,跑 49 clip overnight,進報告
   
3b. 如果改善小(只到 70%) → 試方法 1(K=3 outlier)再加 15 min
   
3c. 如果改善幾乎沒有 → 試方法 2(Lab + histogram)再 1 hr
   
3d. 無論結果,失敗了 git checkout 立刻 revert,回主線
```

**完全不碰方法 3**(torchreid),這週時間不夠。Future Work 章節寫進去就好。

---

## 不管哪個有效,報告怎麼寫

3 種 outcome 都有對應寫法,**沒有「失敗 = 浪費」**:

### A. 改善顯著(K-means accuracy 升到 80%+)
> 「Position-based GK filtering (+ optional K=3 outlier detection / Lab histogram features) raises K-means accuracy from 65.8% baseline to X%. This validates that goalkeeper exclusion is the dominant failure mode and recovers most of the gap.」

### B. 改善小(70-75%)
> 「Position-based filtering improves K-means accuracy to X%, a modest gain over the 65.8% baseline. The residual error suggests team-color similarity is the dominant issue beyond goalkeeper handling — motivating Tier 3 (deep ReID embedding) for substantive improvement.」

### C. 沒改善 / 變更差
> 「Position-based filtering changed accuracy marginally (65.8% → X%), indicating that goalkeeper interference is not the dominant failure mode for the SoccerNet-GSR test set. Failure correlates more strongly with team-color similarity itself, supporting our position that color-only baselines are fundamentally limited.」

**3 種都是合法 finding**,差別只是「哪個 narrative 更強」。

---

睡好,明早從 GK filter 開始。
