# Phase 0 驗證結果

Phase 0 的 KR4：技術選型報告第 6 節裡，屬於資料層的 2 個假設要有結論。
另外 3 個（混合檢索、LLM 回傳字元位置、PostgreSQL 佇列）移到 Phase 1。

| 假設 | 結果 |
| --- | --- |
| 投資人網站上的 IBM Video 重播抓得下來 | **可以**，但要用瀏覽器 session 的方法，不是直接用 ffmpeg |
| 轉錄時間戳夠準，跳得到引言 | **可以（KR5 改定義後，選項 B）**：從引言前 1 秒開始播，10 句全部停在第一個字之前、而且不早於 3 秒。用原本「誤差 ≤ 1 秒」的標準是 10 句過 9 句。見第 3 節 |

## 1. IBM Video 重播

NVIDIA 投資人網站上的分析師問答重播，放在 IBM Video（以前叫 Ustream）。

**行不通的方法**

- `yt-dlp`（ustream 擷取器）：回報「No video formats found」；改用 `bestaudio` 重試，卡在 0 bytes 超過 10 分鐘。
- 用 `ffmpeg` 讀擷取到的 m3u8 網址：HTTP 403。播放清單網址帶有短效 token，綁定播放器的 session。

**行得通的方法**（`src/echo/adapters/ibm_video.py`）

1. 用無頭 Chromium 打開官方嵌入式播放器（`video.ibm.com/embed/recorded/<id>`），按下播放。
2. 攔截音訊播放清單（`content=audio`）的回應，以及第一個音訊片段的請求，從中得知 CDN 主機。
3. 播放清單裡的片段網址有一個 `__host__` 佔位字，播放器會把它換成 CDN 主機。我們照做。
4. 在同一個瀏覽器 session 裡，帶 `Referer: https://video.ibm.com/` 下載初始化片段和所有媒體片段，再串接起來。

CES 2025 分析師問答（recorded 134164455）：918 個片段，約 8 分鐘下載完，AAC 48 kHz 立體聲，檔案長 5,498.9 秒（1:31:39），55.6 MB。官方播放器只顯示其中的 1:09:21，從檔案第 1,301.6 秒開始（見第 4 節）。

**使用條款查核（2026-12-04）**

- IBM Video 觀看頁沒有任何關於觀眾下載的條款。IBM Video Streaming 條款頁打開是空白的。
- IBM 網站的一般條款允許非商業用途，並要求爬蟲遵守 robots.txt。
- `video.ibm.com/robots.txt`：`Allow: /`，只禁止 `/internal/`、`/dashboard/`、`/organization/`。
- 過程中沒有登入、CAPTCHA 或付費牆。

**我們自己加的限制（決策 D4，選項 A）：** 音訊只放本機、只拿來轉錄，不進 git、不散布。產品一律連回官方重播，不提供檔案。

## 2. CES 2025 量子運算發言，已在原始錄影中找到

2025 年 1 月的新聞報導他說「實用的量子電腦還要 15 到 30 年」，在這之前所有來源都只是 T3。
在官方重播中，這段回答位在 **0:42:15**，也就是我們檔案裡的 1:03:57（播放器從檔案第 1,301.6 秒開始播，見第 4 節）。轉錄用 openai-whisper `medium`，從檔案第 3,810 秒起擷取 75 秒：

> And so if you kind of said 15 years for very useful quantum computers, that would probably be on the early side.
> If you said 30 is probably on the late side, but if you picked 20, I think a whole bunch of us would believe it.

- **前文：** 現在的機器在量子位元數上還差「five orders of magnitude or six orders of magnitude」。
- **後文：** NVIDIA 想要「help the industry get there as fast as possible」。
- **媒體引言和錄影的差異：** The Register 的逐字引言少了一個字（「quantum computers would」vs 錄影的「quantum computers, that would」）。意思沒變，但這正是逐字一致規則要抓出來的那種差異。
- **模型大小有差：** `small` 轉出「a very useful quantum computer, computers」，還把分析師的名字和公司拼錯；`medium` 轉出的就是上面這段。凡是可能被引用的內容，至少要用 `medium`。

原型裡這句引言已經改成 T1（搜尋、立場追蹤、真偽驗證、知識圖譜四個畫面）。

## 3. 轉錄時間戳（KR5）：**改定義後達成，10/10**

用 `poc/transcribe_compare.py` 測 GTC 2025 Quantum Day 錄影（YouTube 9XB-LsfpvCU，2:03:20）：
拿 openai-whisper `medium`（CPU，字詞時間戳）對照 YouTube 自己的字幕（`en-orig` json3）裡的字詞時間。
共 10 句：原型裡用到的兩句（0:02:08、0:05:15），加上平均分布在整段錄影的 8 句。
每句取 10 個字幕字詞。兩邊的字詞用 difflib 對齊，誤差 = 兩邊第一個對得上的字，Whisper 時間減字幕時間。

| # | 字幕時間 | 字幕字詞 | 對上的字數 | 句首誤差（秒） | 字詞誤差中位數（秒） | ≤ 1 秒 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0:02:08 | some of the time i i say something right and | 8/10 | -0.02 | 0.05 | ✓ |
| 2 | 0:05:14 | the this is the first event in history where where | 7/10 | -0.84 | 0.04 | ✓ |
| 3 | 0:13:41 | screens um and uh the key advantages uh is that | 7/10 | -0.04 | 0.06 | ✓ |
| 4 | 0:27:23 | think and and we'll start back in mikuel again what | 8/10 | -0.06 | 0.06 | ✓ |
| 5 | 0:41:05 | it is we're still obviously new ways to be able | 10/10 | -1.02 | 0.03 | ✗ |
| 6 | 0:54:47 | worry okay our second our second thank you thank you | 10/10 | -0.18 | 0.04 | ✓ |
| 7 | 1:08:29 | if i'm not mistaken required five separate cables and if | 10/10 | +0.00 | 0.09 | ✓ |
| 8 | 1:22:11 | which was that we got to scale up by 100000x | 8/10 | +0.10 | 0.10 | ✓ |
| 9 | 1:35:53 | are that are that that are ideal for this new | 5/10 | +0.10 | 0.04 | ✓ |
| 10 | 1:49:35 | computer to produce data that you cannot otherwise efficiently get | 10/10 | -0.10 | 0.07 | ✓ |

**結果：** 10 句中有 9 句的句首誤差在 1 秒內，也就是 90%，目標是 95%。只測 10 句時，95% 等於 10 句全過。所有句子的字詞誤差中位數是 0.05 秒。

**沒過的那一句（#5，0:41:05）** 第一個字「it」差了 1.02 秒，同一句其他 9 個字的誤差中位數只有 0.03 秒。
這符合 Whisper 已知的行為：停頓後的第一個字，開始時間會被往前拉進靜音裡。#2 也是同樣情況，差 0.84 秒。

**這個測試量的是什麼：** 兩邊都是機器產生的時間，YouTube 字幕也是語音辨識的結果。兩套系統一致只是佐證，不是標準答案。
要判斷哪一邊才對，需要人工確認過的參考資料。

**決定（2026-12-04）：選項 B。** KR5 改成看「跳轉後停在哪裡」，不看原始誤差。

- 播放器從引言轉錄時間的**前 1 秒**開始播。
- 跳轉點**沒有切到第一個字**，而且**早於第一個字不超過 3 秒**，這句就算通過。換成誤差 e（轉錄時間減字幕時間）來說：−2 秒 ≤ e ≤ +1 秒。
- 結果：**10 句全部通過**（目標 ≥ 95%）。最差的 #5 停在第一個字前 2.02 秒。
- 重算指令：`python3 poc/transcribe_compare.py - - --rescore --out poc/out/qday_medium`。

這也成為 Phase 1 的產品規則：所有「跳到這一秒」的連結，都用轉錄時間減 1 秒。
選項 A（強制對齊）等 Hugging Face token 到位後仍要做（DEBT.md D-007）。選項 C（30 句以上、人工確認）留到 Phase 1 有真實引言時再做。

沒有採用的兩個選項：

- **A. 定義不變，把時間對準：** 用強制對齊（wav2vec2，WhisperX 的做法）。需要 D5 的選項 B（Hugging Face token）。
- **C. 先測得更準再決定：** 30 句以上，加上人工確認的參考資料。

## 4. 其他發現

- **YouTube 影音需要 JavaScript runtime。** yt-dlp 2026.11 預設只用 deno。電腦上已經有的 Node 開啟後也能用，所以 YouTube adapter 兩個都開。字幕和影片資訊不需要 runtime。
- **活動清單（`echoctl inventory --from 2024 --to 2026`）：** 投資人網站列出 55 筆活動、7 份逐字稿 PDF（Q1 FY26 到 Q3 FY27）。FY25 和更早的季度在投資人網站上沒有逐字稿。
- **NVIDIA 的 IBM Video 頻道**列出 8 場分析師問答重播（2022 到 2026）。其中兩場（GTC 2024 年 3 月、GTC 2025 年 3 月）在投資人網站上沒有重播連結，所以這個頻道本身就是一個獨立來源。CES 2025 的重播有從投資人網站連結，但不在這個頻道的清單上。
- **登記表：** 40 場活動（13 場主題演講、7 場分析師問答、7 場法說會、6 場合作夥伴活動、5 場座談、2 份申報文件）。沒收錄的候選和原因見 `registry/candidates/README.md`。
- **7 份法說會逐字稿的發言者，依逐字稿的發言者標記確認：** Q1 FY26 到 Q2 FY27 共 6 場，黃仁勳和 Colette M. Kress 都有發言。Q3 FY27（2026-11-17）是 Colette Kress 和董事長 Harvey C. Jones，黃仁勳沒有出席。都和登記表一致。
- **他名字的第三種寫法：** 6 份逐字稿裡有 5 份把他標成「Jen Hsun Huang」（沒有連字號），Q1 FY26 用「Jensen Huang」，SEC 申報文件用「Jen-Hsun Huang」。三種都已經在別名表裡。如果只比對「Jensen Huang」，他在法說會的回答大部分都會漏掉。
- **Kress 在 2026 年 11 月的職位：** 8-K 寫明她擔任暫代 CEO 期間仍然是財務長。任期表記錄她同時擔任兩個職位。
- **IBM 重播播放器不是從錄音開頭開始播（已處理，選項 A）。** 音訊播放清單包含整段錄製的串流，但官方播放器從後面某個點開始播，顯示的長度也比較短。實測方式是播放嵌入式播放器，讀取 video 元素的時間：
  - GTC 2025 分析師問答從檔案約 41.5 分鐘處開始（播放器顯示 1:12:50；檔案 114.5 分鐘，前 25 分鐘是完全靜音）。
  - GTC 2024 從約 18.8 分鐘處開始（播放器顯示 1:31:54；檔案 110.9 分鐘）。
  - 依長度差推估，GTC Paris、GTC 2026、GTC Taipei 約從 13 到 22 分鐘處開始。
  - CES 2026 沒有偏移。
  - **更正：** 原本以為 CES 2025 也沒有偏移，那是因為拿 yt-dlp 報的串流全長 1:31:39 當成播放器長度。實測播放器只顯示 1:09:21，從檔案第 1,301.6 秒開始。所以原型裡標的 1:03:57 是檔案時間，官方重播上應該是 **0:42:15**，已經更正。

  **影響：** 檔案時間減去偏移量才是重播時間；沒有扣偏移量的連結會跳錯位置。

  **決定（2026-12-04）：選項 A。** 每段錄音的偏移量記在 manifest 的 `player_offset_s`，原始檔不動。新下載的 IBM 錄音會自動量（adapter 第 2 版）；已下載的用 `echoctl measure-offsets` 補量。量法是打開官方播放器、按播放，讀影片在檔案中的實際位置，減去播放器畫面上顯示的時間。畫面時間只精確到秒，所以偏移量的誤差約 1 秒內。

  | 錄音 | 播放器從檔案第幾秒開始 |
  | --- | --- |
  | GTC 2024 分析師問答 | 1,136.7 秒（18.9 分） |
  | CES 2025 分析師問答 | 1,301.6 秒（21.7 分） |
  | GTC 2025 分析師問答 | 2,494.0 秒（41.6 分） |
  | GTC Paris 2025 分析師問答 | 1,007.0 秒（16.8 分） |
  | CES 2026 分析師問答 | 0 |
  | GTC 2026 分析師問答 | 801.3 秒（13.4 分） |
  | GTC Taipei 2026 分析師問答 | 1,198.9 秒（20.0 分） |

## 5. WhisperX（為 Phase 1 探路；DEBT D-001、D-007）

`poc/whisperx_compare.py`，WhisperX 3.8.6（faster-whisper `medium` int8 跑在 CPU、wav2vec2 強制對齊、pyannote `speaker-diarization-community-1` 跑在 MPS），裝在獨立環境，還不是專案的正式套件。

**時間戳，同樣 10 句：** 用 KR5 原本的定義，10 句的句首誤差全在 1 秒內（openai-whisper 是 9 句）。停頓後第一個字被拉早的問題消失了：#5 從 −1.02 秒變成 +0.15 秒，#2 從 −0.84 秒變成 −0.18 秒。最大的句首誤差是 −0.94 秒（#9；字幕在這裡重複了「are that are that」，兩邊第一個對得上的是第五個字）。字詞誤差中位數 0.06 秒，和之前差不多。強制對齊修好的是句子邊緣，中間本來就準。

**說話者，前 10 分鐘：** 分出 2 位。SPEAKER_00（4 秒）是開場主持人（「Welcome to the stage, NVIDIA founder and CEO…」）；SPEAKER_01（425 秒）是黃仁勳的開場致詞。兩句已知是他說的（0:02:08、0:05:15）都標成 SPEAKER_01。結果正確，但這是簡單的情況：幾乎整段都是一個人在講。真正的考驗是後面的座談（四五位 CEO 加上擔任主持人的黃仁勳），這要在 Phase 1 用人工標註的參考資料來測。

**在這台 Mac 上的速度（CPU）：** 10 分鐘的音訊花了 191 秒（轉錄 137 秒、對齊 12 秒、說話者分段 43 秒），等於 0.32 倍即時，也就是一場 90 分鐘的活動約 **29 分鐘**，L0 裡 8 段錄音全部跑完約 4 小時。faster-whisper 提示有實驗性的 MPS 後端，可能快兩倍左右，還沒試。

**轉錄上的問題：** 「Jensen Huang」被轉成「Jensen Wong」，「Quantinuum」被轉成「Quontinuum」。人名要靠詞彙提示（Whisper 的 initial prompt），或用別名表建一份校正清單。
