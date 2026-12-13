# Gomoku 15×15 AlphaZero AI（線上對弈＋完整訓練框架）

以 **AlphaZero（8B × 128C SE-ResNet + MCTS）** 架構打造的 15×15 無禁手自由五子棋強化學習專案，於 **NVIDIA RTX 5080 Laptop GPU (16GB VRAM / Blackwell)** 上歷經四階段共 **`77,056` 局** 自我對弈演化至 **`Best Gen #69`**，並內建**純瀏覽器端 ONNX Runtime Web（WebGPU / WASM）線上對弈網頁**，可直接透過 **GitHub Pages** 免費發布給所有人線上對戰！

---

## 🌐 免費部署到 GitHub Pages（純前端免伺服器）

`docs/` 資料夾已包含完整靜態網頁與精簡單一模型檔（`docs/model/best_gen69.onnx`，僅 **9.82 MB**）：
- 支援 **WebGPU 硬體加速**（Chrome / Edge 電腦版 `320 sims` 約 **`0.4–0.5 秒 / 手`**），若裝置不支援則自動無縫降級為 **WASM CPU**（手機也可直接玩）。
- 所有 MCTS 與神經網路推論皆於背景 Web Worker 執行，介面不卡頓、零伺服器成本、支援無限多人同時遊玩。

### 上線步驟
1. 將專案推送至 GitHub（`.gitignore` 已自動排除大型 `checkpoints/*.pt` 與 `data/*.npz`，僅保留 `docs/model/best_gen69.onnx`）。
2. 前往 GitHub Repository 的 **Settings → Pages**。
3. **Build and deployment → Source** 選擇 **`Deploy from a branch`**，Branch 選 **`main`**、資料夾選 **`/docs`**，按 **Save**。
4. 等待約 1 分鐘即可於 `https://<你的帳號>.github.io/<repo名稱>/` 直接開玩！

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
│   ├── index.html              # 滑鼠互動木紋棋盤、勝率條、AI 提示與思路熱力圖
│   ├── engine.js               # 15×15 規則引擎、7 通道編碼與高速 MCTS（與 Python 一致）
│   ├── worker.js               # Web Worker（WebGPU 優先、自動降級 WASM）
│   └── model/
│       ├── best_gen69.onnx     # Best Gen #69 精簡單一 ONNX 模型（9.82 MB）
│       └── meta.json           # 模型中繼資訊
├── configs/
│   └── default.yaml            # 棋盤、模型、MCTS 與訓練超參數設定
├── src/gomoku/
│   ├── env/                    # 15×15 棋盤引擎與 7 通道特徵 / D4 對稱增強
│   ├── model/                  # 8B×128C SE-ResNet 與 CUDA Graph / BF16 批次推論
│   ├── mcts/                   # 平面 NumPy PUCT + KataGo FPU + Virtual Loss
│   ├── training/               # Self-Play、Replay Buffer、Trainer（防過擬合）、Arena
│   ├── eval/                   # 12 題戰術題庫與 Random / Heuristic 評測基準
│   └── ui/                     # 本機滑鼠網頁對弈伺服器 (web/play_server.py) 與 CLI
├── scripts/
│   ├── train.py                # 持續強化學習訓練入口（含 http://127.0.0.1:8765 進度網頁）
│   ├── play_web.py             # 本機 GPU 滑鼠對弈網頁（http://127.0.0.1:8766）
│   ├── play.py                 # 終端機文字對弈入口
│   ├── benchmark.py            # 戰術題庫與對戰基準測試
│   ├── eval.py                 # 兩個 Checkpoint 跨世代競技場對決
│   └── export_onnx.py          # 將 .pt 權重匯出為單一 ONNX 並驗證數值誤差
├── tests/                      # 24 項完整單元與端對端測試（pytest）
└── TRAINING_REPORT.md          # 完整四階段 77,056 局訓練結業報告
```

---

## 本機開發、訓練與對戰指令

```powershell
# 1. 安裝 / 同步依賴（Python 3.12 + PyTorch CUDA 12.8）
uv sync --extra dev

# 2. 執行完整單元測試與程式碼檢查
uv run pytest -v
uv run ruff check src tests scripts

# 3. 啟動本機 GPU 滑鼠網頁對弈（http://127.0.0.1:8766）
uv run python scripts/play_web.py --checkpoint checkpoints/best.pt --sims 600 --port 8766

# 4. 匯出新的訓練權重至 GitHub Pages ONNX 模型
uv sync --extra export
uv run python scripts/export_onnx.py --checkpoint checkpoints/best.pt --output docs/model/best_gen69.onnx

# 5. 啟動 / 續訓強化學習（持續模式，建立 checkpoints/STOP 即可優雅停機）
uv run python scripts/train.py --resume checkpoints/best.pt --iterations 0 --port 8765
```
