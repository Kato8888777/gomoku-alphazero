"""多局並行自我對弈資料產生器（零 clone undo + 預配緩衝區 + KataGo Playout Cap Randomization）。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from gomoku.config import AppConfig
from gomoku.env.board import GomokuBoard, Player
from gomoku.env.features import encode_board, encode_board_into
from gomoku.eval.benchmark import HeuristicBot
from gomoku.mcts.node import MCTSNode
from gomoku.mcts.search import MCTS
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.training.openings import apply_opening, generate_diverse_opening
from gomoku.training.replay_buffer import TrainingSample

if TYPE_CHECKING:
    from gomoku.ui.monitor import TrainingMonitor


@dataclass(slots=True)
class SelfPlayStats:
    games_played: int
    total_samples: int
    black_wins: int
    white_wins: int
    draws: int
    avg_game_length: float
    elapsed_seconds: float
    positions_per_second: float


@dataclass(slots=True)
class _ActiveGame:
    game_id: int
    board: GomokuBoard
    root: MCTSNode | None = None
    trajectory: list[tuple[np.ndarray, np.ndarray, Player]] = field(default_factory=list)
    opening_plies: int = 0
    heuristic_color: Player | None = None


class SelfPlayWorker:
    """同時驅動多局五子棋進行跨局批次 MCTS，將多局葉節點合併為單次 GPU Batch 推論。"""

    def __init__(
        self,
        config: AppConfig,
        inference_engine: BatchedInferenceEngine,
        monitor: TrainingMonitor | None = None,
        rng: np.random.Generator | None = None,
        show_progress: bool = True,
    ) -> None:
        self.config = config
        self.inference_engine = inference_engine
        self.monitor = monitor
        self.rng = rng or np.random.default_rng()
        self.show_progress = show_progress
        self._action_selector = MCTS(
            config.mcts,
            inference_engine,
            history_planes=config.game.history_planes,
            rng=self.rng,
        )

    def generate_games(
        self,
        num_games: int | None = None,
        iteration: int = 0,
    ) -> tuple[list[TrainingSample], SelfPlayStats]:
        """執行指定局數的多局並行自我對弈，回傳訓練樣本與統計指標。"""
        target_games = num_games or self.config.self_play.games_per_iteration
        max_parallel = max(1, min(self.config.self_play.num_parallel_games, target_games))
        history_planes = self.config.game.history_planes
        board_size = self.config.game.board_size
        action_size = self.config.game.action_size
        in_channels = self.config.game.input_channels

        # KataGo Playout Cap Randomization：以 full_prob 機率使用完整模擬並記錄策略樣本，
        # 其餘步數使用快速模擬大幅加快完局速度，同時確保 Replay Buffer 中的策略標籤全為深搜尋品質。
        full_sims = self.config.mcts.num_simulations
        fast_sims = self.config.self_play.fast_simulations
        full_prob = self.config.self_play.full_search_prob
        use_playout_cap = 0 < fast_sims < full_sims and 0.0 < full_prob < 1.0
        opening_prob = float(self.config.self_play.opening_diversity_prob)
        opening_min = int(self.config.self_play.opening_min_moves)
        opening_max = int(self.config.self_play.opening_max_moves)
        heur_prob = float(self.config.self_play.heuristic_mix_prob)
        heur_bot = (
            HeuristicBot(seed=int(self.rng.integers(0, 1_000_000)), noise=0.12)
            if heur_prob > 0.0
            else None
        )

        # 預先配置可重用的批次張量緩衝區，避免每次模擬重複配置記憶體
        states_buf = np.empty((max_parallel, in_channels, board_size, board_size), dtype=np.float32)
        masks_buf = np.empty((max_parallel, action_size), dtype=np.bool_)

        t0 = time.perf_counter()
        samples: list[TrainingSample] = []
        black_wins = 0
        white_wins = 0
        draws = 0
        total_moves = 0
        games_started = 0
        games_completed = 0
        total_evals = 0

        def _spawn_game() -> _ActiveGame:
            nonlocal games_started
            games_started += 1
            b = GomokuBoard(
                board_size=board_size,
                win_length=self.config.game.win_length,
                rule_variant=self.config.game.rule_variant,
            )
            if opening_prob > 0.0 and float(self.rng.random()) < opening_prob:
                op_moves = generate_diverse_opening(
                    board_size, self.rng, min_moves=opening_min, max_moves=opening_max
                )
                apply_opening(b, op_moves)

            h_color: Player | None = None
            if heur_bot is not None and float(self.rng.random()) < heur_prob:
                h_color = Player.BLACK if games_started % 2 == 0 else Player.WHITE

            return _ActiveGame(
                game_id=games_started,
                board=b,
                opening_plies=len(b.move_history),
                heuristic_color=h_color,
            )

        active: list[_ActiveGame] = [_spawn_game() for _ in range(max_parallel)]
        pbar = tqdm(
            total=target_games,
            desc=f"[Iter {iteration}] Self-Play",
            unit="局",
            disable=not self.show_progress,
            dynamic_ncols=True,
        )

        try:
            while active:
                if use_playout_cap:
                    is_full_step = bool(self.rng.random() < full_prob)
                    step_sims = full_sims if is_full_step else fast_sims
                else:
                    is_full_step = True
                    step_sims = full_sims

                # 僅對輪到 AI 思考的對局執行批次 GPU MCTS；輪到 HeuristicBot 的對局直接由啟發式下子
                ai_games = [
                    g
                    for g in active
                    if g.heuristic_color is None or g.board.current_player != g.heuristic_color
                ]
                if ai_games:
                    evals = self._batched_mcts_step(
                        ai_games,
                        num_sims=step_sims,
                        add_exploration_noise=is_full_step,
                        states_buf=states_buf,
                        masks_buf=masks_buf,
                    )
                    total_evals += evals

                next_active: list[_ActiveGame] = []
                for game in active:
                    board = game.board
                    is_heur_turn = (
                        heur_bot is not None
                        and game.heuristic_color is not None
                        and board.current_player == game.heuristic_color
                    )
                    if is_heur_turn:
                        assert heur_bot is not None
                        action = heur_bot.select_action(board)
                    else:
                        assert game.root is not None
                        rel_ply = len(board.move_history) - game.opening_plies
                        policy = game.root.extract_policy(action_size)

                        # 僅於完整搜尋時記錄 AI 自己的高品質 (state, π) 訓練樣本
                        if is_full_step:
                            encoded = encode_board(board, history_planes=history_planes)
                            game.trajectory.append((encoded, policy, board.current_player))

                        temp = 1.0 if rel_ply < self.config.mcts.temperature_moves else 0.0
                        action = self._action_selector.select_action(policy, temperature=temp)

                    board.play(action)
                    game.root = MCTS.advance_root(game.root, action)

                    if board.is_terminal:
                        games_completed += 1
                        total_moves += len(board.move_history)
                        if board.winner == Player.BLACK:
                            black_wins += 1
                        elif board.winner == Player.WHITE:
                            white_wins += 1
                        else:
                            draws += 1

                        for s_enc, pi, player_at_step in game.trajectory:
                            z = board.outcome_for(player_at_step)
                            assert z is not None
                            samples.append(TrainingSample(state=s_enc, policy=pi, value=z))

                        elapsed = max(1e-6, time.perf_counter() - t0)
                        pos_per_sec = total_evals / elapsed
                        pbar.update(1)
                        pbar.set_postfix(
                            pos_s=f"{pos_per_sec:,.0f}",
                            B=black_wins,
                            W=white_wins,
                            D=draws,
                            refresh=False,
                        )

                        if self.monitor is not None:
                            self.monitor.update_self_play_progress(
                                games_completed=games_completed,
                                games_target=target_games,
                                black_wins=black_wins,
                                white_wins=white_wins,
                                draws=draws,
                                positions_per_sec=pos_per_sec,
                                samples_collected=len(samples),
                            )

                        if games_started < target_games:
                            next_active.append(_spawn_game())
                    else:
                        next_active.append(game)

                active = next_active
        finally:
            pbar.close()

        elapsed = max(1e-6, time.perf_counter() - t0)
        stats = SelfPlayStats(
            games_played=games_completed,
            total_samples=len(samples),
            black_wins=black_wins,
            white_wins=white_wins,
            draws=draws,
            avg_game_length=total_moves / max(1, games_completed),
            elapsed_seconds=elapsed,
            positions_per_second=total_evals / elapsed,
        )
        return samples, stats

    def _batched_mcts_step(
        self,
        games: list[_ActiveGame],
        num_sims: int,
        add_exploration_noise: bool,
        states_buf: np.ndarray,
        masks_buf: np.ndarray,
    ) -> int:
        """對所有活躍棋局並行執行 MCTS 模擬（零 clone `undo()` + 預配緩衝區合批推論）。"""
        history_planes = self.config.game.history_planes
        c_puct = self.config.mcts.c_puct
        total_evals = 0

        # 1. 展開尚未展開的根節點
        unexpanded_roots: list[_ActiveGame] = []
        for g in games:
            if g.root is None:
                g.root = MCTSNode(prior=1.0)
            if not g.root.is_expanded:
                idx = len(unexpanded_roots)
                encode_board_into(g.board, states_buf[idx], history_planes)
                masks_buf[idx] = g.board.active_moves_mask(radius=2)
                unexpanded_roots.append(g)

        n_unexp = len(unexpanded_roots)
        if n_unexp > 0:
            priors_batch, _ = self.inference_engine.predict_batch(
                states_buf[:n_unexp], legal_masks=masks_buf[:n_unexp]
            )
            total_evals += n_unexp
            for i, g in enumerate(unexpanded_roots):
                assert g.root is not None
                legal_actions = np.flatnonzero(masks_buf[i])
                g.root.expand_arrays(legal_actions, priors_batch[i, legal_actions])

        # 2. 根節點加入 Dirichlet 探索雜訊
        if add_exploration_noise:
            alpha_val = self.config.mcts.dirichlet_alpha
            eps = self.config.mcts.dirichlet_epsilon
            for g in games:
                assert g.root is not None
                n_children = g.root.num_children
                if n_children > 0:
                    noise = self.rng.dirichlet(np.full(n_children, alpha_val, dtype=np.float64))
                    g.root.add_dirichlet_noise(noise, eps)

        # 3. 執行 num_sims 輪跨局同步模擬（零 clone，直接於 g.board 落子並於取樣後立即 undo）
        for _ in range(num_sims):
            leaf_nodes: list[MCTSNode] = []
            leaf_paths: list[list[MCTSNode]] = []
            n_leaves = 0

            for g in games:
                assert g.root is not None
                board = g.board
                node = g.root
                path: list[MCTSNode] = [node]
                depth = 0

                while node.is_expanded and not board.is_terminal:
                    action, node = node.select_child(c_puct=c_puct, virtual_loss=0.0)
                    board.play(action)
                    depth += 1
                    path.append(node)

                if board.is_terminal:
                    term_val = board.outcome_for(board.current_player)
                    assert term_val is not None
                    MCTS._backpropagate(path, term_val)
                else:
                    encode_board_into(board, states_buf[n_leaves], history_planes)
                    masks_buf[n_leaves] = board.active_moves_mask(radius=2)
                    leaf_nodes.append(node)
                    leaf_paths.append(path)
                    n_leaves += 1

                for _ in range(depth):
                    board.undo()

            if n_leaves > 0:
                priors_batch, values_batch = self.inference_engine.predict_batch(
                    states_buf[:n_leaves], legal_masks=masks_buf[:n_leaves]
                )
                total_evals += n_leaves
                for i, leaf_node in enumerate(leaf_nodes):
                    if not leaf_node.is_expanded:
                        legal_actions = np.flatnonzero(masks_buf[i])
                        leaf_node.expand_arrays(legal_actions, priors_batch[i, legal_actions])
                    MCTS._backpropagate(leaf_paths[i], float(values_batch[i]))

        return total_evals
