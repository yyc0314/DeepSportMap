# Poster Session 講稿(中文)

> **報告形式**:在海報前報告,**15 分鐘 / 組(含老師 Q&A)**。
> 目標:**講 ~9 分鐘 + 留 5-6 分鐘給老師問**。
>
> 主版用「9 分鐘版」,「2 分鐘 fallback 版」只在時間被壓縮(前面組別超時、老師中途打斷要直接看結果)時用。
>
> 講的時候**站在海報左側**,**手指跟著海報走**(Intro → Method → Hero 圖 → 數字),不要對著螢幕背稿。

---

## 🎯 ~9 分鐘主版

### Part 1 — Problem & Motivation(0:00 – 1:00)

> *(站定海報左側,指 Introduction 區)*
> 在足球戰術分析裡,教練要看的不只是「誰跑哪裡」,
> 而是**每個球員在球場上的精確 2D 座標** ——
> 陣型怎麼壓出來、防線間距夠不夠、後場接球路線怎麼選,
> 這些都要從俯視角度才看得清楚。
>
> 業界已經有解法:
> - **TRACAB** —— 球場架 8 個專業攝影機,精度 < 0.5 公尺,**一座球場約 10 萬美金**
> - **Veo** —— 單機位 + 訂閱,**約 400 英鎊/年起跳**,還要買專用攝影機
>
> 但**業餘、大學、企甲、木蘭聯賽**這些都負擔不起。
>
> *(指 hero 圖左半邊 — 廣播畫面)*
> 不過他們的轉播畫面 **YouTube、聯賽官方頻道全部公開**。
> 所以我們的研究問題很直接:
>
> 「**只用現成的 pretrained 模型,在一張消費級 GPU 上,
> 從廣播影片可以還原出多準的球員位置?**」
>
> 這**不是要打 SOTA** —— 是要建立一個**零訓練成本的 baseline**,
> 看「不訓練就能做到多好」這個座標軸到底在哪裡。

### Part 2 — Pipeline 4 模組(1:00 – 3:00)

> *(指 Pipeline diagram)*
> 我們的系統 4 個模組,**全部用 pretrained checkpoint,沒有 fine-tune 任何一個**:
>
> **M1 — 場地校準(~30 秒)**
> 用 **PnLCalib**,backbone 是 HRNetv2,預訓練在 SoccerNet-Calibration 上。
> 它輸出球場 keypoint + 場地線段,我們再算出 **3×3 的 homography matrix H**。
> 這個 H 就是「畫面像素座標」到「球場真實座標(公尺)」的橋樑。
> M1 是整個 pipeline 最 fragile 的一環 —— 後面會講到我們怎麼補。
>
> **M2 — 球員偵測 + 追蹤(~30 秒)**
> **YOLOv8m** 抓 person bbox(只用 COCO 的 person class)。
> 接 **ByteTrack** 維持 track ID,讓同一個球員在連續幀有一致 ID。
> 這裡有個 gotcha:ByteTrack 的二階段匹配靠**低 confidence 的 detection 救回 occlusion**,
> 所以我們把 YOLO 的 conf 壓到 **0.1**(不是 default 0.25),否則 occlusion 一過就 ID 切換。
> (第一階段:用高 confidence 的偵測,跟現有的 track 配對(靠位置/移動預測)。第二階段:有些 track 第一階段沒配到(球員被擋住、模糊),它就拿那些低 confidence 的偵測去救回這些 track。)
>
> **M2b — 球隊分類(~30 秒)**
> 拿到 bbox 後,**在 HSV 色空間對 jersey patch 做 K-means(K=2)**。
> 只用 H + S 兩個 channel,V 丟掉避免光照影響。
> Patch 取 bbox **上半身的 median 顏色** —— 下半身是短褲,顏色信息少。
>
> **M3 — 座標投影(~15 秒)**
> 拿 M1 的 H,把每個 bbox 腳點 `(u, v)` 投影到球場座標 `(x, y)`。
> 落在球場多邊形外的 detection 直接丟掉(觀眾席、廣告板誤偵測)。
>
> **M4 — 渲染(~15 秒)**
> OpenCV 畫俯視小地圖,球員依 team_id 上色,守門員/特殊情況用灰色 placeholder。

### Part 3 — Heuristic Adjustments(3:00 – 4:00)

> *(指 Heuristic Adjustments 區)*
> 我們在 pretrained baseline 上加了**兩個輕量工程修正** —— 都沒有訓練,只是邏輯層的補丁:
>
> **(1) H-persistence 回填(M1)**
> M1 在重播、特寫、球員密集擋住線條的時候會失敗 1-2 幀。
> 我們快取**上一個成功的 H**,**最多沿用 30 幀(1.2 秒 @ 25 fps)**。
> 30 幀是因為再長,鏡頭已經換位置,舊 H 就不可信了。
> 量化效果:**coverage +8.3 個百分點**,中位數誤差幾乎不變。
>
> **(2) GK 位置 filter(M2b)**
> 守門員球衣顏色特殊(常常跟兩隊都不像),
> 如果讓他進 K-means warmup 會污染 cluster centroid。
> 所以 warmup 階段**把球門 5 公尺內的 detection 排除**,
> 等 K-means 穩定後再讓他進入分類。
>
> 這兩個修正都是**看了 failure case 才加的,不是 ad-hoc 試出來的**。

### Part 4 — Live Demo(4:00 – 5:00)

> *(拿出筆電/平板,播 30-60 秒 demo)*
> 這是我們系統跑 SoccerNet test 的一段:
> 左邊是原始廣播畫面,右邊是即時生成的 2D 小地圖。
> 注意看球員位置 —— 即使有 occlusion,track ID 還是維持一致,小地圖位置也跟著動。
>
> *(播完,放下裝置)*
> 這段是 1080p,跑在 RTX 3060 等級 GPU 上。

### Part 5 — Results(5:00 – 7:00)

> *(指 Headline numbers 表)*
> SoccerNet-GSR test split,**49 個 30 秒 1080p clip,全部跑完**:
>
> - **中位數位置誤差 0.52 公尺**(平均 0.54)
> - **最差的 clip 0.95 公尺,49 個全部 sub-meter**
> - matched ratio **83.3%**(已含 H-persistence 回填)
> - **demo 端在消費級 GPU 上 > 15 FPS**
>
> 0.52 公尺什麼概念?
> - **TRACAB** 商業多機位:約 0.5 公尺以內
> - **Veo** 單機位估計:1-2 公尺
> - 人類教練看影片估:2-5 公尺
>
> 我們落在 **Veo 跟 TRACAB 之間,但零訓練成本**。
> 對戰術分析的尺度(陣型、傳球線、防守間距大概 1-3 公尺)**0.52 公尺非常夠用**。
> 不夠用的是 1v1 卡位、越位線、球的軌跡 —— 那些需要 < 0.2 公尺,不在我們 scope 內。
>
> *(指 SOTA 對比表)*
> 對比一下 SoccerNet-GSR SOTA(Constructor.tech, CVPRW 2025):
> 他們**訓練 4+ 個客製化模型**(detector / calibrator / ReID / OkNet / OCR),用了 311 件球衣的標註,GS-HOTA 63.81。
> 我們訓練了 **0 個**。
> **這不是「我們比較弱」,是「我們在不同的設計座標軸上」** ——
> 我們的軸是 **deployment cost**(install ~15 分鐘 vs 數天訓練)。

### Part 6 — Fail-Safe Binary(7:00 – 8:00)

> *(指 Fail-Safe Binary 區 + threshold sensitivity 圖)*
> 我們意外發現一個系統性特質:
> **預測要嘛 sub-meter 準、要嘛整幀沉默,中間幾乎沒有「自信地給錯答案」**。
>
> 怎麼驗證?
> 我們做 threshold sensitivity 分析 —— **以 SNGS-119 為代表 clip**,
> 把 Hungarian matching 的距離門檻**從 2 公尺一路放寬到 10 公尺**:
> - matched ratio 只從 **87% 升到 90%**
> - 中位數誤差穩定在 **0.33 – 0.35 公尺**
>
> 如果系統會「自信給錯答案」,放寬門檻會讓 matched ratio 大幅上升 —— 但實際上沒有。
> 這代表 **16.7% 的 unmatched 主要是「無預測」,不是「預測錯」**。
> 因為 PnLCalib 在 keypoint confidence 不夠時直接拒絕輸出 H,
> M3 沒有 H 就不會 project,M4 就什麼都不畫。
>
> 這個特質對下游應用很重要 —— **教練可以信任你給的位置,不準的時候系統會閉嘴,不會誤導**。

### Part 7 — Limitations + Future Work(8:00 – 9:00)

> *(指 Table 2)*
>
> **限制 1:球隊分類 67.8%**
> 這是我們最弱的環節。純用顏色就是有上限 —— 球衣相近(白 vs 灰、紅 vs 橘)會混。
> 我們試了 3 種替代方法,**全部 regress**:
> - **DBSCAN** —— HSV 空間點都連通變成一群
> - **Track-level voting** —— appearance 在 30 幀內不夠穩定
> - **Lab 色空間** —— perceptual uniformity 反而把相近顏色聚在一起
>
> 結論是**純色聚類在這個範式已經到上限**。
> 下一步要做**球衣號碼 OCR + appearance ReID embedding**,但這跨進「需要訓練」的領域,不在 v1。
>
> **限制 2:M1 在重播、特寫鏡頭會失敗**
> 平均 **3.7% 的幀沒有 H 輸出**(已含 H-persistence 回填),
> 但**個別 clip 像 SNGS-148(Goal/Penalty 類)高達 28%**。
> 因為這些畫面沒有夠多的球場標線可以校準。
>
> **整個 stack 的設計理念是「先有可用的 baseline,再升級」** ——
> 我**大三會繼續做這個題目**,加上 OCR、ReID,並對台灣聯賽做 domain fine-tuning。
> 目前已經跑過一段台灣轉播 clip 做定性驗證,minimap 看起來合理,
> 但台灣沒有 GSR-format 標註,沒辦法算 metric。
>
> *(指海報右下角結尾)*
> 以上,謝謝,歡迎提問。

---

## 🎙 2 分鐘 fallback 版(時間被壓縮時用)

### Part 1 — Problem(0:00–0:20)

> *(指 Introduction 區)*
> 戰術分析需要每個球員在球場上的精確 2D 座標。
> TRACAB 多機位約 10 萬美金,Veo 一年 400 英鎊起跳,業餘聯賽都負擔不起。
> 我們的研究問題:「**只用現成的 pretrained 模型,在一張消費級 GPU 上,從廣播影片可以還原出多準的球員位置?**」

### Part 2 — Method(0:20–0:50)

> *(指 Pipeline 圖)*
> 4 個模組全部用 pretrained,**沒有 fine-tune 任何一個**:
> M1 PnLCalib(HRNetv2)算 homography、M2 YOLOv8m + ByteTrack、M2b K-means HSV 分隊、M3 投影、M4 渲染。
> 加了兩個 heuristic:**H-persistence**(失敗時沿用上次 H 最多 30 幀,coverage +8.3 pp)+ **GK filter**(球門 5 m 內 detection 排除 K-means warmup)。

### Part 3 — Result(0:50–1:30)

> *(指 hero 圖 + Headline numbers 表)*
> SoccerNet-GSR test split 49 個 clip 跑完:
> 中位數誤差 **0.52 m**、最差 **0.95 m**、**49 個全部 sub-meter**、matched ratio **83.3%**、**> 15 FPS**。
> TRACAB ~0.5 m、Veo 1-2 m,我們落中間但零訓練。
> Fail-safe binary:threshold 2→10 m matched ratio 只升 87→90%,**錯預測極少,沒預測佔大宗**。

### Part 4 — Limitations + Future Work(1:30–2:00)

> *(指 Table 2)*
> 兩個主要弱點:**球隊分類 67.8%**(試過 3 種替代方法全 regress,純色到頂)、**M1 平均 3.7% 幀沒 H 輸出**(Goal/Penalty clip 像 SNGS-148 高達 28%)。
> 大三會繼續做,加 OCR + ReID + 台灣聯賽 domain fine-tuning。

---

## 🛡 Q&A 應急答案(預想 7 題)

### Q1: 「為什麼不跟 SOTA 比 GS-HOTA 分數?」

> 我們刻意不做球衣號碼 OCR 跟 role 分類,所以算 GS-HOTA 會被扣到很低,不是 fair comparison。
> **我們報的是 end-to-end 位置誤差 + matched ratio**,這對戰術分析(陣型、間距、傳球路線)才是真正重要的指標。
> SOTA Constructor.tech 63.81 GS-HOTA 我們承認比不上 —— 他們訓練了 4 個以上的客製化模型 + 用了 311 件球衣的標註資料,那是不同的研究設定。

### Q2: 「0.52 公尺算好還算不好?」

> 對比一下:**TRACAB 多機位商業系統大概 0.5 公尺以內,Veo 單機位估計 1-2 公尺,人類教練看影片估計 2-5 公尺**。
> 我們落在 Veo 跟 TRACAB 之間。
> 對戰術分析的尺度來說(陣型、傳球線、防守間距大概是 1-3 公尺尺度)**0.52 公尺非常夠用**。
> 不夠用的是 1v1 卡位、越位線、球的軌跡 —— 那些需要 < 0.2 公尺。

### Q3: 「為什麼不訓練模型?用 transfer learning 應該效果更好?」

> 對,訓練一定會更好。**但我們刻意探索「零訓練」這條 axis** ——
> 因為這對應到的是「**完全沒有 R&D 資源的使用者**能不能用」這個問題,例如業餘聯賽自己想做 minimap、教練自己想分析。
> 訓練需要 labeled 資料、GPU 時間、ML 工程能力,這些都是 deployment 門檻。
> **我們的 finding 是:零訓練就能到 0.52 公尺,這是一個 useful baseline**。
> 後續升級當然會 fine-tune,但**先建立 baseline,才知道升級值不值得**。

### Q4: 「球隊分類只有 67.8% 太低了吧?」

> 對,這是我們最弱的環節。**我們試了 3 種替代方法都 regress**:
> DBSCAN 因為 HSV 空間點都連通變一群、Track-level voting 因為 appearance 不夠穩、Lab 色空間因為它的 perceptual uniformity 反而把相近顏色聚在一起。
> 結論是**純色聚類在這個範式已經到上限**。
> 真正的下一步是用**球衣號碼 OCR(穩定 identity)+ appearance ReID embedding**,但這已經跨進「需要訓練」的領域,不在 v1 範圍。

### Q5: 「fail-safe binary 是怎麼驗證的?」

> 我們做 threshold sensitivity 分析:**以 SNGS-119 為代表 clip**,把 Hungarian matching 的距離門檻從 2 公尺一路放寬到 10 公尺,
> **matched ratio 只從 87% 升到 90%**,中位數誤差穩定在 0.33-0.35 公尺。
> 如果系統會「自信給錯答案」,放寬門檻會讓 matched ratio 大幅上升 —— 但實際上沒有。
> 代表「錯預測」這個 case 在我們系統裡比例極低,不準的時候 PnLCalib 會直接拒絕輸出 H,M3 就不會 project。
> 所以 16.7% 的 unmatched 主要是「無預測」,不是「預測錯」。

### Q6: 「有測台灣聯賽嗎?」

> 有跑過一段台灣的轉播 clip 做定性驗證,因為台灣沒有 GSR-format 的標註,所以**只能定性看,沒辦法算 metric**。
> 但**校準和球員投影都直接 transfer 過去,不用 fine-tune**,minimap 看起來球員位置合理。
> 球隊分類預期一樣會卡 67.8% 那個瓶頸。報告裡有寫這段,海報空間不夠。

### Q7: 「即時 > 15 FPS 是在什麼配置上?」

> **單張消費級 GPU(RTX 3060 等級),FullHD 1080p input,demo 端**(沒有 GT matching 那層 overhead)。
> 主要 bottleneck 是 PnLCalib(HRNetv2 forward),
> 我們的兩個 heuristic(H-persistence 跟 GK filter)幾乎不增加 latency。
> 如果跑到比賽轉播 25 FPS,目前 throughput 還有空間,不需要 batch 或 multi-GPU。
> (eval pipeline 因為每幀要做 Hungarian matching + 寫 CSV 會慢很多,那個數字不能直接拿來比 throughput。)

---

## 📌 講稿 stage direction tips

| 情境 | 做法 |
|---|---|
| 老師專心聽,沒插話 | **照 9 分鐘版講完**,結尾留問題給他 |
| 老師中途打斷追問 | **直接接他的問題**,不要把剩下的講完 — 寧可被打斷,不要硬塞 |
| 老師示意「太細了,講重點」 | 跳到 **Part 5 Results + Part 7 Limitations**,Part 2/3 用 2 分鐘 fallback 版的句子帶過 |
| 老師很懂 ML,追問訓練 | 用 **Q3 答案** + 強調「我們是 characterization 不是 challenge entry」 |
| 老師質疑 metric 選擇 | 用 **Q1 答案** + 強調「位置誤差對戰術分析比 GS-HOTA 更直接」 |
| 老師問實作細節(threshold、warmup 長度) | 老實答數字 + 講「這是看 failure case 調出來的」,不要說「試出來的」 |
| 你卡住、不知道怎麼回答 | 「這是個好問題,我們也在想 —— **Future work 那欄就是這個方向**」+ 指 Table 2 |
| 學姊在場、要分工 | **她負責 Method/Pipeline(她畫的圖),你負責 Results/Limitations(你的程式碼)**;Q&A 一人接一題輪 |

---

## 🎯 最後 30 秒備忘

口頭收尾的一句話(老師問完最後一題):

> 「**我們的核心 message 是:零訓練、單 GPU、現成 pretrained 也能到 0.52 公尺
> —— 對業餘聯賽夠用了。** 我大三會繼續做下去,加上球衣 OCR、appearance ReID、台灣域 fine-tuning。」

**開場 5 秒備忘**:深呼吸,先把今天日期跟組別/姓名講清楚,讓老師有時間定位你是哪一組。
