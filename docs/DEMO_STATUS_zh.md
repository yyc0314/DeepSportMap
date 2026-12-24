# DeepSportMap — Demo 現況快照

> 給 Claude(mobile / web)當練稿 context 用。
> 報告日期:**2026-06-15**(明天)
> 報告形式:海報前報告,**15 分鐘 / 組**,含老師 Q&A

---

## 一、目前可用的 demo 素材(兩種)

### A. Streamlit 互動 app

- **入口**:本地跑 `streamlit run app.py`(需先 `conda activate pnlcalib`)
- **預先 render 好的 clip**:`prerendered/` 底下 3 個 SoccerNet GSR test clip
  - `SNGS-119` ← 推薦主秀
  - `SNGS-147`
  - `SNGS-148`
- **UI 功能**:左廣播 / 右小地圖、scrub 任意 frame、球員 list(按球衣號碼)
- **關鍵 caveat — 必須跟老師說**:
  Streamlit 用 **GT** 來標球衣號碼、隱藏裁判、修正 team_id。`scripts/prerender_clip.py` docstring 自己寫「honest demo cheat: automated role/jersey inference is explicitly Future Work」。
  → 對老師可以這樣說:「**這個展示版用 GT 來 polish 顯示,讓你看清細節;純 pipeline 結果在另一個 demo**」

### B. AFC U19 本地 MP4 demo

- **路徑**:`demos/afc_u19_30s.mp4`(已切好的輸入)
- **跑法**(兩步驟):
  1. **挑人**:`python src/demo.py -i demos/afc_u19_30s.mp4 --ema 0.3 --no-display`
     → 輸出 mp4 裡**每個球員身上都有白色 `#ID` 小標籤**,看完挑一個跑很多、不出鏡的球員(通常是中場 / 邊翼)
  2. **最終 demo**:用挑到的 ID 加 `--highlight-track 19`(假設是 #19)再跑
     → 那個球員會變**粗黃框 + 小地圖大黃點 + 30 幀(1.2 秒)漸層黃色尾巴**
- **賣點**(這就是 demo narrative):
  - 零 GT、零 fine-tune,純 pipeline 結果
  - **Cross-domain transfer**:亞洲青年聯賽 vs SoccerNet 歐洲成人賽
  - 完美對齊 motivation(業餘 / 青年聯賽負擔不起 TRACAB)

---

## 二、報告 Part 4 (Live Demo, 60 秒) 雙 demo 結構

**順序**:Streamlit 先(polish),AFC 後(power)。

### Streamlit 段(~30 秒)

> 「這是 SoccerNet test 的一個 clip,我們做了互動界面,可以拖時間軸看任一幀。**這個展示版有用 GT 來標球衣號碼跟過濾裁判**,目的是讓你看清 minimap 細節。」
> *(scrub 兩秒,挑一個漂亮的 timestamp)*

### 轉場一句(關鍵)

> 「**但 pipeline 本身不依賴任何標註** — 我換一個聯賽給你看。」
> *(切到 AFC MP4 tab)*

### AFC 段(~25 秒)

> 「這是亞足聯 U19,**完全沒 GT,模型沒 fine-tune,純 pretrained 結果**。
> 看左邊黃框球員,他從中場跑到禁區;右邊小地圖那條黃色尾巴就是他這 1.2 秒的真實軌跡。
> 這就是教練分析跑位、防線壓上的時候要看的圖。」

### 收尾(回到海報)

> *(放下裝置)*
> 「剛剛這個 pipeline,我們在 SoccerNet GSR test split 49 個 clip 上完整跑過,中位數誤差 0.52 公尺...」
> *(指 Headline numbers)*

---

## 三、Pipeline 三個 heuristic(現況)

| Heuristic | 哪個模組 | 開啟條件 | 效果 |
|---|---|---|---|
| **H-persistence**(沿用上次 H 最多 30 幀) | M1 | 一直開 | coverage +8.3 pp |
| **GK position filter**(球門 5 m 內排除 K-means warmup) | M2b | 一直開 | 防守門員污染 cluster |
| **EMA on H**(α=0.3 時間平滑) | M1 後處理 | **僅 demo 開**,eval 不開 | 視覺穩定,不影響 metric |

第三個是新加的,**只在 demo 開**,所以海報報的 0.52m **完全沒被污染**。

---

## 四、Eval 數字(海報固定,不能改)

- 49 clip × 30 sec @ 1080p,SoccerNet-GSR test split
- **中位數位置誤差 0.52 m**(平均 0.54 m)
- 最差 clip 0.95 m,**49 個全部 sub-meter**
- Matched ratio **83.3%**(含 H-persistence)
- Team classification accuracy **67.8%**
- M1 fail rate 平均 **3.7%**,SNGS-148(Goal/Penalty)達 **28%**
- **Demo 端 > 15 FPS**(eval 端因為加 GT matching 慢到 1.8 FPS,不能拿來比)

---

## 五、關鍵 caveat(練稿時必記)

1. **Threshold sensitivity 87→90% 是只在 SNGS-119 一個 clip 上做的**,不是 49 clip aggregate。
2. **demo 跟 eval 不是完全同一個 pipeline**:demo 多了 EMA on H 平滑,eval 沒有。Streamlit 多了 GT 修正。**這兩個都不影響海報報的 0.52m**,需要時老實說。
3. **裁判 K-means 無法位置排除**(不像 GK 有球門可篩),會被混進兩隊之一 — Limitation 1 的一部分。
4. **> 15 FPS 是 demo 端 + RTX 3060 等級 GPU**,不是 eval 端。

---

## 六、相關檔案位置

- 主講稿:`docs/POSTER_SCRIPT_zh.md`
- 海報草稿:`docs/POSTER_DRAFT.md`
- **這份 demo 現況**:`docs/DEMO_STATUS_zh.md`(就是本檔)
- Demo 輸入:`demos/afc_u19_30s.mp4`
- Streamlit app:`app.py`(根目錄)
- EMA on H code:`src/calibration/pnlcalib_bridge.py`
- Highlight + trail code:`src/demo.py` + `src/minimap/pitch_template.py`

---

## 七、TODO(報告前還要做的事)

- [ ] Part 4 講稿:目前還是泛泛描述「SoccerNet test 的一段」,要改成雙 demo 結構(用本檔第二節文字)
- [ ] Q6(台灣聯賽 Q&A):提到 AFC U19 已驗證 cross-domain,台灣 league 落在 future work
- [ ] (可選)Q8 新增:「為什麼 Streamlit 用 GT 但 AFC 不用?」答案就是第一節 A 的 caveat
- [ ] 跑挑人版 demo → 挑 track_id → 跑 highlight 版 → 截 mp4
- [ ] 預先把 Streamlit 跟 AFC mp4 的 tab 開好,報告時直接秀
