# 候選活動

`nvidia_ir.yaml` 由 `echoctl inventory --from 2024 --to 2026` 產生，內容是投資人網站的活動頁，以及季度財報頁上的逐字稿 PDF。
它只是待審的候選清單，不是登記表。一場活動要先確認誰有發言、而且能抓到完整的錄影或文件，才會放進 `../events.yaml`。

另外人工查過的地方（2026-12-04）：

- NVIDIA 的 YouTube 頻道（`@NVIDIA` 的影片和直播、`@NVIDIADeveloper`）：標題或說明寫到黃仁勳的完整長度影片。
- NVIDIA 的 IBM Video 頻道（24737246）：8 場分析師問答重播，2022 到 2026 年。CES 2025 的重播（134164455）有從投資人網站連結，但不在這個頻道的清單上。

## 沒收錄的候選和原因

| 候選 | 為什麼現在不收 |
| --- | --- |
| Q4 FY24 到 Q4 FY25 的法說會（2024-02-21 到 2025-02-26） | 投資人網站上這幾季沒有逐字稿 PDF。唯一來源是 events.q4inc.com 的網路直播重播，沒有打開。 |
| 投資人研討會：UBS、Goldman Sachs、Morgan Stanley、BofA、TD Cowen、Rosenblatt、Jefferies、J.P. Morgan（爐邊對談和醫療健康研討會） | 還沒確認誰發言，其中好幾場是財務長出席。網路直播放在第三方平台（webcasts.com、veracast、wsw.com、Zoom、open-exchange），沒有打開。 |
| 年度股東會（2024、2025、2026） | 重播放在 virtualshareholdermeeting.com，沒有打開。 |
| NVIDIA 頻道上的精華片段和主題演講開場影片 | 這些是剪輯過的片段，完整的主題演講已經在登記表裡。 |
| 第三方上傳的影片（Yahoo Finance、AP、CNET、NDTV Profit） | 和官方上傳的影片重複，等級只有 T3。 |
| 季報、年報（10-Q、10-K） | 等 EDGAR 批次抓取。目前只登記了決定 2026 年任期日期的兩份 8-K。 |
| 2022、2023 年的 GTC 分析師問答 | 超出 2024–2026 的範圍（D7）。 |
