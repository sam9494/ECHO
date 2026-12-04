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

> 本專案內容不構成投資建議。
