# Gomoku 15×15 AlphaZero V2（線上對弈＋完整訓練框架）

以 **AlphaZero V2（`12B × 192C` SE-ResNet · `8.53M` 參數 ＋ GPU 8 通道棋型威脅特徵層 ＋ KataGo Global Pooling ＋ 16 步 VCF 算殺／防殺引擎）** 打造的 15×15 無禁手自由五子棋 AI。於 **NVIDIA RTX 5080 Laptop GPU (16GB VRAM / Blackwell)** 上歷經 `65,664` 局多樣開局強化學習演化至 **`V2 Best Gen #50`**（純 MCTS 對決以 `9W-3L / 75%` 擊敗 V1 `Best Gen #69`、對 `HeuristicBot` `100%` 全勝），並內建**純瀏覽器端 ONNX Runtime Web（WebGPU / WASM）線上對弈網頁**，可直接透過 **GitHub Pages** 免費發布！

---

## 🌐 免費部署到 GitHub Pages（純前端免伺服器）

`docs/` 資料夾已包含完整靜態網頁與單一 ONNX 模型檔（`docs/model/v2_best_gen50.onnx`，**32.62 MB**）：
- 內建與 Python 1:1 對應的 **6 層戰術防堵與 16 步 VCF 算殺引擎**（連五必勝、必防對手成五、活四／四三／連衝四秒殺、對手活三／雙活三強制必防剪枝），徹底杜絕「貪攻漏防」。
- 支援 **WebGPU 硬體加速**，不支援時自動無縫降級為 **WASM CPU**（手機也可直接玩），所有運算皆於背景 Web Worker 執行，介面零卡頓。

### 上線步驟
1. 將專案推送至 GitHub（`.gitignore` 已自動排除大型 `checkpoints*/*.pt` 與 `data*/*.npz`，僅保留 `docs/model/*.onnx`）。
2. 前往 GitHub Repository 的 **Settings → Pages**。
3. **Build and deployment → Source** 選擇 **`Deploy from a branch`**，Branch 選 **`main`**、資料夾選 **`/docs`**，按 **Save**。
4. 等待約 1–2 分鐘即可於 `https://<你的帳號>.github.io/<repo名稱>/` 直接開玩！

### 本機預覽純前端版
```powershell
.\.venv\Scripts\python.exe -m http.server 8770 --directory docs
# 開啟 http://127.0.0.1:8770
```

---

## 系統架構

```text
gomoku/
├── docs/                       # GitHub Pages 純前端線上對弈版（ONNX Runtime Web）
│   ├── index.html              # 滑鼠互動木紋棋盤、勝率條、戰術提示與思路熱力圖
│   ├── engine.js               # 15×15 規則引擎、7 通道編碼、MCTS 與 VCF 算殺／防殺引擎
│   ├── worker.js               # Web Worker（WebGPU 優先、自動降級 WASM）
│   └── model/
│       ├── v2_best_gen50.onnx  # V2 Best Gen #50 單檔 ONNX 模型（32.62 MB）
│       └── meta.json           # 模型中繼資訊
├── configs/
│   ├── v2_superhuman.yaml      # V2 12B×192C + GPU 棋型特徵層 + 多樣開局訓練設定
│   └── default.yaml            # V1 8B×128C 設定（保留相容）
├── src/gomoku/
│   ├── env/                    # 15×15 棋盤引擎與 7 通道特徵 / D4 對稱增強
│   ├── model/                  # V1/V2 SE-ResNet、GPU 棋型特徵層、GlobalPool 與 BF16 推論
│   ├── mcts/                   # 高速 PUCT MCTS + 戰術分析與 VCF 算殺引擎 (tactics.py)
│   ├── training/               # 多樣平衡開局、Self-Play、Replay Buffer、Trainer、Arena
│   ├── eval/                   # 12 題戰術題庫與 Random / Heuristic 評測基準
│   └── ui/                     # 本機滑鼠網頁對弈伺服器 (play_server.py)、監控介面與 CLI
├── scripts/
│   ├── train.py                # 強化學習訓練入口（支援 --stop-at-iter 精準局數停機）
│   ├── monitor_v2.py           # 零負擔獨立即時訓練監控網頁（http://127.0.0.1:8765）
│   ├── play_web.py             # 本機 GPU 滑鼠對弈網頁（http://127.0.0.1:8766）
│   ├── play.py                 # 終端機文字對弈入口
│   └── export_onnx.py          # 將 .pt 權重匯出為單一 ONNX 並驗證數值誤差
├── tests/                      # 36 項完整單元測試（含戰術 VCF 與 V2 架構專測）
├── V2_TRAINING_REPORT.md       # V2 超人級模型完整訓練與跨世代對決報告
└── TRAINING_REPORT.md          # V1 77,056 局歷史訓練結業報告
```

---

## 本機開發、訓練與對戰指令

```powershell
# 1. 安裝 / 同步依賴（Python 3.12 + PyTorch CUDA 12.8）
uv sync --extra dev

# 2. 執行完整單元測試與程式碼檢查
uv run pytest -v
uv run ruff check src tests scripts

# 3. 啟動本機 GPU 滑鼠網頁對弈（使用最強 V2 Gen #50）
uv run python scripts/play_web.py --config configs/v2_superhuman.yaml --checkpoint checkpoints_v2/best.pt --sims 600 --port 8766

# 4. 匯出 V2 權重至 GitHub Pages ONNX 模型
uv sync --extra export
uv run python scripts/export_onnx.py --config configs/v2_superhuman.yaml --checkpoint checkpoints_v2/best.pt --output docs/model/v2_best_gen50.onnx

# 5. 續訓 V2 模型並啟動獨立監控網頁
uv run python scripts/train.py --config configs/v2_superhuman.yaml --resume checkpoints_v2/best.pt --iterations 0 --stop-at-iter 625 --no-web
uv run python scripts/monitor_v2.py --port 8765
```
