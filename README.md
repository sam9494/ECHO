# ECHO

**Public Statement Intelligence** — *The search engine for what people actually said.*

ECHO 讓使用者能夠追蹤、驗證、比較一個人的公開言論，並且找出他的立場是否發生改變。它不只是搜尋名言，而是建立一個可以查詢、追蹤、驗證的公開言論資料庫。

第一個案例：黃仁勳（Jensen Huang）／NVIDIA。

## 文件

| 文件 | 內容 |
|---|---|
| [`00_產品定位.html`](00_產品定位.html) | 核心功能、出處等級、發言者歸屬、資料模型、立場變化偵測、風險設計、MVP 範圍與評測、分階段計畫 |
| [`01_資料來源可行性報告.html`](01_資料來源可行性報告.html) | 各資料來源的實測結果（2026-12-04）、取得不到的來源、驗證中的發現 |
| [`02_技術選型報告.html`](02_技術選型報告.html) | 從前端畫面倒推的技術需求、逐項選型與理由、刻意不選的東西、動工前要驗證的假設 |
| [`03_北極星指標與OKR.html`](03_北極星指標與OKR.html) | 北極星指標、護欄指標，以及 Phase 0–4 各自的 OKR 和過關條件 |
| [`prototype/`](prototype/Main.dc.html) | 前端 prototype（6 個畫面）。直接用瀏覽器打開 `prototype/Main.dc.html` |
| [`impl-report-phase0.html`](impl-report-phase0.html) | Phase 0 實作報告：決策點 D1–D8、介面、測試策略、驗收對照 |
| [`poc/RESULTS.md`](poc/RESULTS.md) | Phase 0 驗證結果：IBM Video 下載、轉錄時間戳、各項發現 |
| [`impl-report-phase1.html`](impl-report-phase1.html) | Phase 1 實作報告：v0 基準版的細節、v1–v8 大綱 |
| [`DECISIONS.md`](DECISIONS.md) | 決策紀錄：每個決定、為什麼、代價 |
| [`eval/RESULTS.md`](eval/RESULTS.md) | 評測結果：每一版的分數、信賴區間、和上一版的比較 |
| [`DEBT.md`](DEBT.md) | 技術債：欠了什麼、為什麼現在欠、什麼時候還 |
| [`registry/`](registry/) | 活動登記表、別名表、任期表；[`candidates/`](registry/candidates/README.md) 列出沒收錄的候選和原因 |

## Phase 0 程式：原始資料抓取（L0）

需要 Python 3.12、[uv](https://docs.astral.sh/uv/)、ffmpeg，以及 Node 或 deno（YouTube 下載影音要用）。

```bash
uv venv --python 3.12 .venv
uv pip install -e '.[dev]'
.venv/bin/playwright install chromium
cp .env.example .env        # 填 EDGAR_CONTACT（SEC 規定要有聯絡信箱）
```

| 指令 | 做什麼 |
|---|---|
| `echoctl inventory --from 2024 --to 2026` | 從 NVIDIA 投資人網站列出候選活動和逐字稿，寫到 `registry/candidates/`，要人工確認後才放進登記表 |
| `echoctl fetch --all` | 抓登記表裡每場活動的原始檔；已經抓過的會跳過，斷線後重跑會接著抓 |
| `echoctl fetch --event <id>` | 只抓指定的活動 |
| `echoctl verify` | 重算每個原始檔的 sha256，和 manifest 比對 |
| `echoctl status` | 顯示 Phase 0 各 KR 的進度 |

測試：`.venv/bin/pytest`（不連網；要連網的測試標成 `live`，預設不跑）。

**資料放哪裡：**

- 原始檔存在 `data/raw/`，檔名就是 sha256，存進去之後設成唯讀。
- 每個檔案的來源網址、抓取時間、大小都記在 `data/manifest.jsonl`，這一份會進 git。
- 原始的影音和 PDF 有著作權，**不進 git、不散布**，只放在本機。轉錄只在本機做，產品一律連回官方原始出處。

## Phase 1 v0 程式：附出處的回答（RAG）

v0 是最便宜的基準版：法說會逐字稿和主題演講字幕 → 固定長度 chunk → PostgreSQL 全文檢索 → Claude Haiku 5.5 生成回答 → 程式驗證出處和引言。
目前是 v5c：v7f 加上說話者分段。只在有別人說話的段落標出誰在說話（pyannote 分段 + 聲紋），全部是他的段落和提示詞都和 v7f 相同。在說話者歸屬題組上，把別人的話引成他說的從 25 句降到 0 句，其他題組沒有變差（P1-40 到 P1-47）。v7f：回答的 prompt 是 answer_v2，不加段落沒有的詮釋、語氣照原樣、說明引文前先核對前後文，Sonnet 評「引用有支撐」從 0.847 升到 0.951（P1-35、P1-36）。檢索和 v7e 相同：檢索前先請 Haiku 把問題改寫成 3 個查詢（v7b，P1-26、P1-30），原問題和改寫各自做全文 + BGE-M3 向量檢索，全部用 RRF 合併（v1，P1-15、P1-16）。語料的每一段都附上一句 LLM 寫的上下文，只給搜尋用，回答的模型看不到（P1-31）。bge-reranker-v2-m3 讀「上下文 + 原文」，拿原問題重新排序前 30 名（v7、v7e，P1-24、P1-33、P1-34）。Recall@10 0.903，但要等另外保留的驗證題目確認（D-041）。v7d（上下文只給搜尋用，reranker 看不到）沒有採用（P1-32）。為了改寫多花的時間，KR2 放寬到 4 秒、回答延遲護欄放寬到 12 秒（P1-27、P1-28）。v7c（重新排序也看改寫）被改寫帶偏，沒有採用（P1-30）。v2（換 Sonnet 生成）沒有採用；v3（WhisperX 轉錄主題演講）文字品質變好但檢索沒有變好，也沒有採用（P1-21）。v4（照句子切、法說會附上提問）檢索方向變好但不顯著，也沒有採用（P1-23）。
之後每一版只改一個地方，用同一份評測集比較（DECISIONS.md P1-04 到 P1-06）。

```bash
uv sync --extra dev --extra eval --extra embed   # embed：本機算向量，會裝 torch（約 0.7 GB）
docker compose up -d --wait   # PostgreSQL 17 + pgvector，只綁 127.0.0.1:54329
# .env 加上 ANTHROPIC_API_KEY（或執行 ant auth login）；評審驗證另外要 OPENAI_API_KEY
```

| 指令 | 做什麼 |
|---|---|
| `echoctl build` | 原始檔 → 黃仁勳的發言 → chunk → 寫進資料庫（重跑時 chunk id 不變） |
| `echoctl fetch --all --kind audio` | 只下載、登記音訊（v3 的主題演講轉錄用）；重新抓到的字幕不登記，字幕語料不會變 |
| `echoctl jobs enqueue-transcripts` | 每場主題演講的錄音排一個 WhisperX 轉錄工作；做過或已排的不會重複 |
| `echoctl worker` | 從 PostgreSQL 佇列拿工作來做，直到佇列清空；可以隨時中斷，下次接著做。WhisperX 跑在獨立環境（`uv run --with whisperx==3.8.6`），設定在 `config/transcribe.yaml` |
| `echoctl jobs enqueue-diarization` | v5a：每場主題演講的錄音排一個說話者分段工作（pyannote，設定在 `config/diarize.yaml`，需要 `HF_TOKEN`）；用 `echoctl worker --kind diarize` 執行 |
| `echoctl speakers [--write] [--show-other N]` | v5a：用聲紋找出哪幾群是黃仁勳，列出相似度、標準答案時段的檢查和「其他人」的段落；`--write` 把結果寫進 `chunks.speakers`（文字和 id 不變） |
| `echoctl eval speaker-quotes RUN...` | v5a：算出回答裡被算成他說的、其實是別人的引文（舊的結果也能算） |
| `echoctl jobs status` | 各種工作的狀態和錯誤 |
| `echoctl transcribe-sample <event>` | 轉錄一場的一小段來試跑，不進佇列 |
| `echoctl build --text whisperx` | 主題演講改用轉錄結果建語料，chunker 名稱是 `fixed-100-15+whisperx`，和字幕版並存 |
| `echoctl build --text whisperx --chunker sentence [--qa-question]` | 照句子切（`sent-100+whisperx`）；加 `--qa-question` 時法說會的回答附上分析師提問，只用在檢索（`sent-100+whisperx+q`） |
| `echoctl index embed` | 替還沒有向量的 chunk 算 BGE-M3 向量（v1 起需要；要先 `uv sync --extra embed`）。重跑 `build` 後要再跑一次 |
| `echoctl ask "<問題>"` | 回答並附出處；驗證沒過就不顯示回答。`--passages` 同時印出檢索到的原文 |
| `echoctl eval run --stage retrieval` | 只量檢索（Recall@10、MRR），不呼叫模型、不花錢 |
| `echoctl eval run` | 完整評測：生成 + DeepEval 評審，結果寫到 `eval/results/`。`--config config/v1-vector.yaml` 可以跑目前設定（`config/v7.yaml`）以外的設定 |
| `echoctl eval rejudge <run_id>` | 用某次評測存下來的答案重新評分，不重新檢索、不重新生成 |
| `echoctl eval compare <a> <b>` | 比較兩次評測：同一批題目的差值和 95% 信賴區間（paired bootstrap） |
| `echoctl eval sync` | 讓 Langfuse 和 `eval/questions.yaml` 一致：資料集、分數設定、兩個標註佇列 |
| `echoctl eval review-questions`（P1-17 起不再使用） | 把要抽查的題目放進 Langfuse 的 `question-check` 佇列（附正確答案位置的原文） |
| `echoctl eval review-judges <run_id>`（P1-17 起不再使用） | 把一次評測的 30 個回答放進 `judge-validation` 佇列 |
| `echoctl eval pull-labels questions\|<run_id>` | 把 Langfuse 裡的人工標註匯出到 `eval/labels/*.yaml`（進 git） |
| `echoctl eval agreement <run_id>` | 評審和人工的一致率（Cohen's kappa），讀 `eval/labels/<run_id>.yaml` |

- 每一次呼叫 LLM 都經過 `src/echo/llm.py`，寫一列到 `llm_calls`（模型、token、延遲、花費、錯誤）。CI 會檢查沒有別的模組直接呼叫模型。
- 評測在本機跑（語料不能放上 GitHub）。`eval/results/*.json` 只有分數，會進 git；回答原文在 `eval/results/raw/`，只留本機。CI 會檢查目前的設定有沒有對應的評測結果。
### Langfuse（本機自架，DECISIONS.md P1-13）

題庫、每次評測（實驗）、人工抽查和標註都在 Langfuse 的介面裡看和操作。git 仍是正式紀錄：分數寫在 `eval/results/*.json`，人工標註用 `pull-labels` 匯出到 `eval/labels/`。

```bash
./infra/langfuse/make-secrets.sh    # 產生 infra/langfuse/.env（隨機密碼，不進 git）
docker compose -f infra/langfuse/docker-compose.yml --env-file infra/langfuse/.env up -d
# 打開 http://localhost:3000 註冊 → 建 project → Settings → API Keys
# 把 LANGFUSE_PUBLIC_KEY、LANGFUSE_SECRET_KEY、LANGFUSE_BASE_URL 寫進 .env
echoctl eval sync
```

- 只綁 127.0.0.1，關掉使用數據回傳，版本固定 4.94.0，不跑 AI Gateway。
- 設好金鑰之後，`eval run` 會自動變成一個 Langfuse 實驗：每題一條 trace，生成和評審的每一次 LLM 呼叫掛在底下。加 `--no-langfuse` 就不送。
- 不用時可以 `docker compose -f infra/langfuse/docker-compose.yml stop`，大約省下 3 GB 記憶體。

- 測試：`.venv/bin/pytest`。資料庫測試標成 `db`，連不到資料庫時自動略過。

> 本專案內容不構成投資建議。
