"""滑鼠互動人機對弈網頁伺服器與 API 測試。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from gomoku.config import AppConfig, GameConfig, MCTSConfig, ModelConfig, TrainingConfig
from gomoku.ui.web.play_server import WebPlayServer, WebPlaySession


def _make_fast_config() -> AppConfig:
    return AppConfig(
        game=GameConfig(board_size=7, win_length=5, history_planes=2),
        model=ModelConfig(num_res_blocks=1, num_channels=16, use_se_block=False),
        mcts=MCTSConfig(num_simulations=16, inference_batch_size=8),
        training=TrainingConfig(device="cpu", precision="fp32"),
    )


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_web_play_server_full_game_api_flow() -> None:
    cfg = _make_fast_config()
    session = WebPlaySession(cfg, checkpoint_path=None, default_sims=16)

    with WebPlayServer(session, host="127.0.0.1", port=0) as server:
        # 1. HTML 首頁可正常載入
        with urllib.request.urlopen(server.url, timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "boardCanvas" in html

        # 2. 初始狀態檢查
        with urllib.request.urlopen(f"{server.url}/api/state", timeout=5) as resp:
            state = json.loads(resp.read().decode("utf-8"))
            assert state["board_size"] == 7
            assert state["move_count"] == 0
            assert state["human_color"] == 1

        # 3. 玩家落子並獲得 AI 自動回應
        code, state = _post_json(f"{server.url}/api/move", {"row": 3, "col": 3, "sims": 16})
        assert code == 200
        assert state["move_count"] == 2
        assert state["grid"][3][3] == 1
        assert state["ai_info"]["think_ms"] > 0

        # 重複落於已有棋子位置應回傳 400
        bad_code, bad_body = _post_json(f"{server.url}/api/move", {"row": 3, "col": 3})
        assert bad_code == 400
        assert "error" in bad_body

        # 4. AI 提示應回傳候選點
        code, state = _post_json(f"{server.url}/api/hint", {"sims": 16})
        assert code == 200
        assert 1 <= len(state["hint_moves"]) <= 3

        # 5. 悔棋應回到空盤（退掉 AI 與人類各一手）
        code, state = _post_json(f"{server.url}/api/undo", {})
        assert code == 200
        assert state["move_count"] == 0

        # 6. 開新局並選白棋後手，AI 應先手落下一顆黑子
        code, state = _post_json(
            f"{server.url}/api/new_game", {"human_color": "white", "sims": 16}
        )
        assert code == 200
        assert state["human_color"] == -1
        assert state["move_count"] == 1
        assert state["current_player"] == -1
        assert "opening_black_win_rate" in state["ai_info"]


def test_web_play_single_game_batch_clamp_and_chosen_move_win_rate() -> None:
    cfg = _make_fast_config()
    cfg.mcts.inference_batch_size = 128
    session = WebPlaySession(cfg, checkpoint_path=None, default_sims=128)

    # 單局互動應自動壓低 batch size，避免單樹虛擬損失稀釋勝率與深度
    assert session.config.mcts.inference_batch_size <= 8

    # 構造白棋只差一子連五的必勝局（輪到白棋落子），勝率應準確反映白勝 (black_win_rate == 0.0)
    for r, c in [(0, 0), (3, 1), (0, 1), (3, 2), (0, 2), (3, 3), (6, 6), (3, 4), (6, 5)]:
        assert session.board.play(session.board.coord_to_action(r, c))

    policy, root = session.mcts.search(session.board, add_exploration_noise=False)
    action = session.mcts.select_action(policy, temperature=0.0)
    win_actions = {
        session.board.coord_to_action(3, 0),
        session.board.coord_to_action(3, 5),
    }
    assert action in win_actions
    bwr = session._compute_black_win_rate(
        root, session.board.current_player, selected_action=action
    )
    assert bwr == 0.0
