# MusicBoxGift — ACE-Step 1.5 RunPod Serverless Worker (30s Preview Engine)

此資料夾用於部署 **ACE-Step 1.5** 至 RunPod Serverless，作為 MusicBoxGift「**免費 30 秒副歌試聽**」的極速低成本引擎（完整付費全首歌繼續使用 YuE2）。

## 部署步驟

1. 將此 `runpod-acestep-worker/` 資料夾推上一個獨立 GitHub repo（與先前 `runpod-voice-worker` 相同做法）。
2. 進入 **RunPod Console → Serverless → New Endpoint → Import Git Repository**，選取該 repo。
3. **建議 GPU**：
   - 經濟快速首選：**L4 (24GB)** 或 **RTX 4090 / A5000 (24GB)**（預設 `acestep-v15-turbo` 只需約 6–10GB VRAM，想用 4B XL 版可加環境變數 `ACESTEP_CONFIG_PATH=acestep-v15-xl-turbo`）。
   - **Active Workers**：`0`（無請求時完全不收費）；**Max Workers**：`2–3`；**Container Disk**：`30 GB`（或掛載 Network Volume 到 `/runpod-volume` 加速冷啟動）。
4. 建立完成後複製新的 **Endpoint ID**，於 Google Cloud Run（`cantopop-yue2`）加上環境變數：
   - `RUNPOD_ACESTEP_ENDPOINT_ID=<你的新 Endpoint ID>`
5. 儲存後，MusicBoxGift 會**自動啟用雙引擎**：
   - **30 秒免費副歌試聽** → 自動走 **ACE-Step 1.5**（約 10–25 秒完成，並自動剪走開首前奏）
   - **正式完整全首歌訂單** → 繼續走 **YuE2**（最高音質與完整曲式）
   - 若未設定 `RUNPOD_ACESTEP_ENDPOINT_ID`，試聽會自動無縫退回 YuE2，不會影響現有服務。
