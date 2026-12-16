"""零外部依賴的 15x15 五子棋人機對弈網頁伺服器（滑鼠互動 + 即時勝率與 AI 思路）。"""

from __future__ import annotations

import copy
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gomoku.config import AppConfig
from gomoku.env.board import GomokuBoard, Player
from gomoku.env.features import encode_board
from gomoku.mcts.node import MCTSNode
from gomoku.mcts.search import MCTS
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_COL_LABELS = "ABCDEFGHIJKLMNO"
_WIN_DIRECTIONS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))


def _coord_label(row: int, col: int, board_size: int) -> str:
    return f"{_COL_LABELS[col]}{board_size - row}"


def _find_winning_line(board: GomokuBoard) -> list[list[int]]:
    """若已分勝負，回傳形成連五（或以上）的棋子座標列表 `[[row, col], ...]`。"""
    if not board.is_terminal or board.winner is None or board.last_move is None:
        return []
    size = board.board_size
    last_r, last_c = divmod(board.last_move, size)
    target = int(board.winner)

    for dr, dc in _WIN_DIRECTIONS:
        coords: list[list[int]] = [[last_r, last_c]]
        for sign in (1, -1):
            r, c = last_r + sign * dr, last_c + sign * dc
            while 0 <= r < size and 0 <= c < size and int(board.grid[r, c]) == target:
                coords.append([r, c])
                r += sign * dr
                c += sign * dc
        is_win = (
            len(coords) >= board.win_length
            if board.rule_variant == "freestyle"
            else len(coords) == board.win_length
        )
        if is_win:
            coords.sort()
            return coords
    return []


class WebPlaySession:
    """管理單一人機對弈棋局狀態與 GPU MCTS 推論的執行緒安全控制器。"""

    def __init__(
        self,
        config: AppConfig,
        checkpoint_path: str | Path | None = None,
        default_sims: int = 400,
    ) -> None:
        self.config = copy.deepcopy(config)
        self._lock = threading.Lock()
        self.sims = max(16, int(default_sims))
        self.config.mcts.num_simulations = self.sims
        # 單局互動對弈避免沿用 128 並行自對弈的超大 batch，否則單樹虛擬損失會嚴重稀釋 Q 值與算路深度
        self.config.mcts.inference_batch_size = min(
            int(self.config.mcts.inference_batch_size), 8
        )

        model = PolicyValueNet.from_config(self.config.game, self.config.model)
        ckpt_label = "RandomInit"
        ckpt_iter: int | None = None
        ckpt_gen: int | None = None

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt_file = Path(checkpoint_path)
            ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt.get("model_state_dict", ckpt))
            ckpt_label = ckpt_file.name
            if isinstance(ckpt, dict):
                ckpt_iter = ckpt.get("iteration")
                ckpt_gen = ckpt.get("best_generation")

        self.engine = BatchedInferenceEngine(
            model,
            device=self.config.training.device,
            precision=self.config.training.precision,
        )
        self.mcts = MCTS(
            self.config.mcts,
            self.engine,
            history_planes=self.config.game.history_planes,
        )
        self.board = GomokuBoard(
            board_size=self.config.game.board_size,
            win_length=self.config.game.win_length,
            rule_variant=self.config.game.rule_variant,
        )
        self.human_color: Player = Player.BLACK
        self._root: MCTSNode | None = None
        self.opening_black_win_rate: float = self._eval_raw_black_win_rate()
        self._win_rate_history: list[float] = [self.opening_black_win_rate]
        self.last_ai_info: dict[str, Any] = {
            "black_win_rate": round(self.opening_black_win_rate, 4),
            "opening_black_win_rate": round(self.opening_black_win_rate, 4),
            "think_ms": 0.0,
            "sims": self.sims,
            "tactical_tag": "",
            "top_moves": [],
        }
        self.hint_moves: list[dict[str, Any]] = []
        self.checkpoint_info: dict[str, Any] = {
            "name": ckpt_label,
            "iteration": ckpt_iter,
            "generation": ckpt_gen,
            "device": str(self.engine.device),
            "precision": self.config.training.precision,
        }

    def _set_sims(self, sims: int | None) -> None:
        if sims is not None:
            clamped = max(16, min(2000, int(sims)))
            self.sims = clamped
            self.config.mcts.num_simulations = clamped

    def _extract_top_moves(
        self, policy: np.ndarray, root: MCTSNode | None, top_k: int = 5
    ) -> list[dict[str, Any]]:
        nonzero = np.flatnonzero(policy > 0.0)
        if nonzero.size == 0:
            return []
        order = nonzero[np.argsort(policy[nonzero])[::-1][:top_k]]
        visit_map: dict[int, tuple[int, float]] = {}
        if (
            root is not None
            and root._actions is not None
            and root._visits is not None
            and root._value_sums is not None
        ):
            for idx, act in enumerate(root._actions):
                v = int(root._visits[idx])
                q = float(root._value_sums[idx] / v) if v > 0 else 0.0
                visit_map[int(act)] = (v, q)

        size = self.board.board_size
        results: list[dict[str, Any]] = []
        for act_np in order:
            act = int(act_np)
            r, c = divmod(act, size)
            visits, q_val = visit_map.get(act, (0, 0.0))
            results.append(
                {
                    "row": r,
                    "col": c,
                    "coord": _coord_label(r, c, size),
                    "prob": round(float(policy[act]), 4),
                    "visits": visits,
                    "q": round(q_val, 4),
                }
            )
        return results

    def _eval_raw_black_win_rate(self) -> float:
        """以神經網路單次前向估算目前盤面的黑棋勝率 [0, 1]（用於空盤基準與悔棋回補）。"""
        if self.board.is_terminal:
            if self.board.winner == Player.BLACK:
                return 1.0
            if self.board.winner == Player.WHITE:
                return 0.0
            return 0.5
        state = encode_board(self.board, history_planes=self.config.game.history_planes)
        legal_mask = self.board.active_moves_mask(radius=2)
        _, raw_v = self.engine.predict_single(state, legal_mask=legal_mask)
        q_for_black = raw_v if self.board.current_player == Player.BLACK else -raw_v
        return float(np.clip((q_for_black + 1.0) * 0.5, 0.0, 1.0))

    def _compute_black_win_rate(
        self,
        root: MCTSNode,
        player_to_move: Player,
        selected_action: int | None = None,
    ) -> float:
        """將 MCTS 根節點最佳／實際落子之動作 Q 值（[-1, 1]）轉為黑棋勝率 [0, 1]。"""
        q_for_mover: float | None = None
        if (
            root._actions is not None
            and root._visits is not None
            and root._value_sums is not None
            and root._visits.sum() > 0
        ):
            if selected_action is not None:
                matches = np.flatnonzero(root._actions == selected_action)
                if matches.size > 0:
                    idx = int(matches[0])
                    v = int(root._visits[idx])
                    if v > 0:
                        q_for_mover = float(root._value_sums[idx] / v)
            if q_for_mover is None:
                best_idx = int(np.argmax(root._visits))
                v = int(root._visits[best_idx])
                if v > 0:
                    q_for_mover = float(root._value_sums[best_idx] / v)
        if q_for_mover is None:
            q_for_mover = 0.0
        q_for_black = q_for_mover if player_to_move == Player.BLACK else -q_for_mover
        return float(np.clip((q_for_black + 1.0) * 0.5, 0.0, 1.0))

    def _play_ai_turn(self) -> dict[str, Any] | None:
        if self.board.is_terminal:
            return None
        mover = self.board.current_player
        t0 = time.perf_counter()
        action, policy, root, decision = self.mcts.search_tactical(
            self.board,
            root=self._root,
        )
        think_ms = (time.perf_counter() - t0) * 1000.0
        top_moves = self._extract_top_moves(policy, root, top_k=6)
        if decision.forced_value is not None:
            q_for_black = (
                decision.forced_value if mover == Player.BLACK else -decision.forced_value
            )
            black_wr = float(np.clip((q_for_black + 1.0) * 0.5, 0.0, 1.0))
        elif root is not None:
            black_wr = self._compute_black_win_rate(root, mover, selected_action=action)
        else:
            black_wr = None

        r, c = self.board.action_to_coord(action)
        self.board.play(action)
        self._root = MCTS.advance_root(root, action)
        self.hint_moves = []

        if self.board.is_terminal:
            if self.board.winner == Player.BLACK:
                black_wr = 1.0
            elif self.board.winner == Player.WHITE:
                black_wr = 0.0
            else:
                black_wr = 0.5
        elif black_wr is None:
            black_wr = self._eval_raw_black_win_rate()

        self._win_rate_history.append(black_wr)
        self.last_ai_info = {
            "black_win_rate": round(black_wr, 4),
            "opening_black_win_rate": round(self.opening_black_win_rate, 4),
            "think_ms": round(think_ms, 1),
            "sims": 0 if decision.forced_action is not None else self.sims,
            "tactical_tag": decision.tag,
            "last_action": {
                "row": r,
                "col": c,
                "coord": _coord_label(r, c, self.board.board_size),
                "player": int(mover),
            },
            "top_moves": top_moves,
        }
        return self.last_ai_info["last_action"]

    def snapshot(self) -> dict[str, Any]:
        """回傳完整棋盤與對局狀態字典（供 JSON API 序列化）。"""
        size = self.board.board_size
        moves: list[dict[str, Any]] = []
        for idx, act in enumerate(self.board.move_history):
            r, c = divmod(act, size)
            player = int(Player.BLACK) if idx % 2 == 0 else int(Player.WHITE)
            moves.append(
                {
                    "ply": idx + 1,
                    "row": r,
                    "col": c,
                    "coord": _coord_label(r, c, size),
                    "player": player,
                }
            )
        last_move = None
        if self.board.last_move is not None:
            lr, lc = divmod(self.board.last_move, size)
            last_move = {"row": lr, "col": lc, "coord": _coord_label(lr, lc, size)}

        return {
            "board_size": size,
            "grid": self.board.grid.tolist(),
            "moves": moves,
            "move_count": len(moves),
            "last_move": last_move,
            "current_player": int(self.board.current_player),
            "human_color": int(self.human_color),
            "is_terminal": self.board.is_terminal,
            "winner": int(self.board.winner) if self.board.winner is not None else 0,
            "winning_line": _find_winning_line(self.board),
            "sims": self.sims,
            "ai_info": self.last_ai_info,
            "hint_moves": self.hint_moves,
            "checkpoint": self.checkpoint_info,
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self.snapshot()

    def new_game(self, human_color: str = "black", sims: int | None = None) -> dict[str, Any]:
        with self._lock:
            self._set_sims(sims)
            self.board.reset()
            self._root = None
            self.hint_moves = []
            self.human_color = Player.WHITE if human_color.lower() == "white" else Player.BLACK
            self._win_rate_history = [self.opening_black_win_rate]
            self.last_ai_info = {
                "black_win_rate": round(self.opening_black_win_rate, 4),
                "opening_black_win_rate": round(self.opening_black_win_rate, 4),
                "think_ms": 0.0,
                "sims": self.sims,
                "tactical_tag": "",
                "top_moves": [],
            }
            if self.human_color == Player.WHITE:
                self._play_ai_turn()
            return self.snapshot()

    def set_config(self, sims: int | None = None) -> dict[str, Any]:
        with self._lock:
            self._set_sims(sims)
            self.last_ai_info["sims"] = self.sims
            return self.snapshot()

    def play_human_move(
        self, row: int, col: int, sims: int | None = None
    ) -> tuple[bool, str, dict[str, Any]]:
        with self._lock:
            self._set_sims(sims)
            if self.board.is_terminal:
                return False, "對局已結束，請開新局或悔棋。", self.snapshot()
            if self.board.current_player != self.human_color:
                return False, "目前輪到 AI 思考，請稍候。", self.snapshot()
            size = self.board.board_size
            if not (0 <= row < size and 0 <= col < size):
                return False, "座標超出 15×15 棋盤範圍。", self.snapshot()

            action = self.board.coord_to_action(row, col)
            if not self.board.play(action):
                return False, "該位置已有棋子，請選擇空位。", self.snapshot()

            self._root = MCTS.advance_root(self._root, action)
            self.hint_moves = []

            if self.board.is_terminal:
                if self.board.winner == Player.BLACK:
                    term_wr = 1.0
                elif self.board.winner == Player.WHITE:
                    term_wr = 0.0
                else:
                    term_wr = 0.5
                self._win_rate_history.append(term_wr)
                self.last_ai_info["black_win_rate"] = term_wr
                return True, "ok", self.snapshot()

            # 暫存人類此手對應的歷史槽位，接著 AI 回應後再寫入最新局勢勝率
            self._win_rate_history.append(
                self._win_rate_history[-1]
                if self._win_rate_history
                else self.opening_black_win_rate
            )
            self._play_ai_turn()
            return True, "ok", self.snapshot()

    def undo(self) -> dict[str, Any]:
        """悔棋回到人類上一次輪到的局面。"""
        with self._lock:
            if not self.board.move_history:
                return self.snapshot()

            # 若人類執白且場上只有 AI 下的第 1 手，不可悔到空盤
            if self.human_color == Player.WHITE and len(self.board.move_history) <= 1:
                return self.snapshot()

            # 先退一步，若退完仍不是人類回合則再退一步
            self.board.undo()
            if len(self._win_rate_history) > 1:
                self._win_rate_history.pop()
            if (
                self.board.move_history
                and self.board.current_player != self.human_color
                and not (self.human_color == Player.WHITE and len(self.board.move_history) == 0)
            ):
                self.board.undo()
                if len(self._win_rate_history) > 1:
                    self._win_rate_history.pop()

            self._root = None
            self.hint_moves = []
            restored_wr = (
                self._win_rate_history[-1]
                if self._win_rate_history
                else self._eval_raw_black_win_rate()
            )
            self.last_ai_info = {
                "black_win_rate": round(restored_wr, 4),
                "opening_black_win_rate": round(self.opening_black_win_rate, 4),
                "think_ms": 0.0,
                "sims": self.sims,
                "tactical_tag": "",
                "top_moves": [],
            }
            return self.snapshot()

    def get_hint(self, sims: int | None = None) -> dict[str, Any]:
        """為當前輪到的人類玩家計算 AI 推薦的前 3 候選落點（含戰術算殺與防殺）。"""
        with self._lock:
            self._set_sims(sims)
            if self.board.is_terminal or self.board.current_player != self.human_color:
                return self.snapshot()
            mover = self.board.current_player
            t0 = time.perf_counter()
            best_action, policy, root, decision = self.mcts.search_tactical(
                self.board,
                root=self._root,
            )
            think_ms = (time.perf_counter() - t0) * 1000.0
            self._root = root
            self.hint_moves = self._extract_top_moves(policy, root, top_k=3)
            if decision.forced_value is not None:
                q_for_black = (
                    decision.forced_value if mover == Player.BLACK else -decision.forced_value
                )
                hint_wr = float(np.clip((q_for_black + 1.0) * 0.5, 0.0, 1.0))
            elif root is not None:
                hint_wr = self._compute_black_win_rate(root, mover, selected_action=best_action)
            else:
                hint_wr = self._eval_raw_black_win_rate()
            if self._win_rate_history:
                self._win_rate_history[-1] = hint_wr
            self.last_ai_info["black_win_rate"] = round(hint_wr, 4)
            self.last_ai_info["opening_black_win_rate"] = round(self.opening_black_win_rate, 4)
            self.last_ai_info["think_ms"] = round(think_ms, 1)
            self.last_ai_info["sims"] = 0 if decision.forced_action is not None else self.sims
            self.last_ai_info["tactical_tag"] = decision.tag
            return self.snapshot()


class WebPlayServer:
    """在背景執行緒提供滑鼠互動人機對弈網頁與 REST JSON API。"""

    def __init__(
        self,
        session: WebPlaySession,
        host: str = "127.0.0.1",
        port: int = 8766,
    ) -> None:
        self.session = session
        self.host = host
        self.requested_port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self.requested_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> str:
        """啟動 HTTP 伺服器並回傳對弈網址。"""
        if self._server is not None:
            return self.url

        session = self.session
        html_bytes = (_STATIC_DIR / "play.html").read_bytes()

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                    return data if isinstance(data, dict) else {}
                except json.JSONDecodeError:
                    return {}

            def _send_bytes(
                self,
                body: bytes,
                content_type: str,
                status: HTTPStatus = HTTPStatus.OK,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_json(
                self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK
            ) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(raw, "application/json; charset=utf-8", status=status)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html", "/play.html"):
                    self._send_bytes(html_bytes, "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send_json(session.get_state())
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                body = self._read_json()

                if path == "/api/new_game":
                    color = str(body.get("human_color", "black"))
                    sims = body.get("sims")
                    state = session.new_game(human_color=color, sims=sims)
                    self._send_json(state)
                elif path == "/api/move":
                    try:
                        row = int(body["row"])
                        col = int(body["col"])
                    except (KeyError, TypeError, ValueError):
                        self._send_json(
                            {"error": "缺少有效的 row / col 座標"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    sims = body.get("sims")
                    ok, msg, state = session.play_human_move(row, col, sims=sims)
                    if not ok:
                        self._send_json(
                            {"error": msg, "state": state},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    self._send_json(state)
                elif path == "/api/undo":
                    self._send_json(session.undo())
                elif path == "/api/hint":
                    sims = body.get("sims")
                    self._send_json(session.get_hint(sims=sims))
                elif path == "/api/config":
                    sims = body.get("sims")
                    self._send_json(session.set_config(sims=sims))
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        self._server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="gomoku-web-play",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> WebPlayServer:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
