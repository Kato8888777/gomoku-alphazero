"""模型競技場（Arena）：零 clone undo + 預配緩衝區並行批次雙模型對戰。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from gomoku.config import AppConfig
from gomoku.env.board import GomokuBoard, Player
from gomoku.env.features import encode_board_into
from gomoku.mcts.node import MCTSNode
from gomoku.mcts.search import MCTS
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet
from gomoku.training.openings import apply_opening, generate_diverse_opening

if TYPE_CHECKING:
    from gomoku.ui.monitor import TrainingMonitor


@dataclass(slots=True)
class ArenaResult:
    candidate_wins: int
    best_wins: int
    draws: int

    @property
    def total_games(self) -> int:
        return self.candidate_wins + self.best_wins + self.draws

    @property
    def candidate_win_rate(self) -> float:
        if self.total_games == 0:
            return 0.0
        return (self.candidate_wins + 0.5 * self.draws) / self.total_games


@dataclass(slots=True)
class _ArenaGame:
    game_id: int
    board: GomokuBoard
    candidate_color: Player
    candidate_root: MCTSNode | None = None
    best_root: MCTSNode | None = None


class Arena:
    """讓候選模型與現任最佳模型輪流執黑／執白並行對弈，評估新模型是否值得晉升。"""

    def __init__(
        self,
        config: AppConfig,
        monitor: TrainingMonitor | None = None,
        rng: np.random.Generator | None = None,
        show_progress: bool = True,
    ) -> None:
        self.config = config
        self.monitor = monitor
        self.rng = rng or np.random.default_rng()
        self.show_progress = show_progress

    def evaluate(
        self,
        candidate_model: PolicyValueNet,
        best_model: PolicyValueNet,
        num_games: int | None = None,
        iteration: int = 0,
    ) -> ArenaResult:
        """進行指定局數（黑白各半）的雙模型並行對戰評測。"""
        total_games = num_games or self.config.arena.num_eval_games
        device = self.config.training.device
        precision = self.config.training.precision
        board_size = self.config.game.board_size
        action_size = self.config.game.action_size
        in_channels = self.config.game.input_channels

        cand_engine = BatchedInferenceEngine(candidate_model, device=device, precision=precision)
        best_engine = BatchedInferenceEngine(best_model, device=device, precision=precision)

        states_buf = np.empty((total_games, in_channels, board_size, board_size), dtype=np.float32)
        masks_buf = np.empty((total_games, action_size), dtype=np.bool_)

        active: list[_ArenaGame] = []
        use_diverse = bool(self.config.arena.use_diverse_openings)
        paired_openings: list[list[int]] = []
        if use_diverse:
            num_pairs = (total_games + 1) // 2
            for _ in range(num_pairs):
                paired_openings.append(
                    generate_diverse_opening(board_size, self.rng, min_moves=2, max_moves=4)
                )

        for idx in range(total_games):
            cand_color = Player.BLACK if idx % 2 == 0 else Player.WHITE
            b = GomokuBoard(
                board_size=board_size,
                win_length=self.config.game.win_length,
                rule_variant=self.config.game.rule_variant,
            )
            if use_diverse:
                apply_opening(b, paired_openings[idx // 2])
            active.append(
                _ArenaGame(
                    game_id=idx + 1,
                    board=b,
                    candidate_color=cand_color,
                )
            )

        cand_wins = 0
        best_wins = 0
        draws = 0

        pbar = tqdm(
            total=total_games,
            desc=f"[Iter {iteration}] Arena    ",
            unit="局",
            disable=not self.show_progress,
            dynamic_ncols=True,
        )

        try:
            while active:
                cand_turn = [g for g in active if g.board.current_player == g.candidate_color]
                best_turn = [g for g in active if g.board.current_player != g.candidate_color]

                if cand_turn:
                    self._step_group(cand_turn, cand_engine, True, states_buf, masks_buf)
                if best_turn:
                    self._step_group(best_turn, best_engine, False, states_buf, masks_buf)

                still_active: list[_ArenaGame] = []
                for g in active:
                    if g.board.is_terminal:
                        if g.board.winner == g.candidate_color:
                            cand_wins += 1
                        elif g.board.winner == Player.EMPTY or g.board.winner is None:
                            draws += 1
                        else:
                            best_wins += 1

                        done = cand_wins + best_wins + draws
                        pbar.update(1)
                        pbar.set_postfix(
                            new=cand_wins,
                            best=best_wins,
                            draw=draws,
                            wr=f"{(cand_wins + 0.5 * draws) / done:.0%}",
                            refresh=False,
                        )

                        if self.monitor is not None:
                            self.monitor.update_arena_progress(
                                games_completed=done,
                                games_target=total_games,
                                candidate_wins=cand_wins,
                                best_wins=best_wins,
                                draws=draws,
                            )
                    else:
                        still_active.append(g)

                active = still_active
        finally:
            pbar.close()

        return ArenaResult(candidate_wins=cand_wins, best_wins=best_wins, draws=draws)

    def _step_group(
        self,
        games: list[_ArenaGame],
        engine: BatchedInferenceEngine,
        is_candidate: bool,
        states_buf: np.ndarray,
        masks_buf: np.ndarray,
    ) -> None:
        history_planes = self.config.game.history_planes
        c_puct = self.config.mcts.c_puct
        num_sims = self.config.arena.eval_simulations
        action_size = self.config.game.action_size

        def _get_root(g: _ArenaGame) -> MCTSNode | None:
            return g.candidate_root if is_candidate else g.best_root

        def _set_root(g: _ArenaGame, node: MCTSNode | None) -> None:
            if is_candidate:
                g.candidate_root = node
            else:
                g.best_root = node

        unexpanded: list[_ArenaGame] = []
        for g in games:
            r = _get_root(g)
            if r is None:
                r = MCTSNode(prior=1.0)
                _set_root(g, r)
            if not r.is_expanded:
                idx = len(unexpanded)
                encode_board_into(g.board, states_buf[idx], history_planes)
                masks_buf[idx] = g.board.active_moves_mask(radius=2)
                unexpanded.append(g)

        n_unexp = len(unexpanded)
        if n_unexp > 0:
            priors_batch, _ = engine.predict_batch(
                states_buf[:n_unexp], legal_masks=masks_buf[:n_unexp]
            )
            for i, g in enumerate(unexpanded):
                r = _get_root(g)
                assert r is not None
                legal_actions = np.flatnonzero(masks_buf[i])
                r.expand_arrays(legal_actions, priors_batch[i, legal_actions])

        for _ in range(num_sims):
            leaf_nodes: list[MCTSNode] = []
            leaf_paths: list[list[MCTSNode]] = []
            n_leaves = 0

            for g in games:
                r = _get_root(g)
                assert r is not None
                board = g.board
                node = r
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
                priors_batch, values_batch = engine.predict_batch(
                    states_buf[:n_leaves], legal_masks=masks_buf[:n_leaves]
                )
                for i, leaf_node in enumerate(leaf_nodes):
                    if not leaf_node.is_expanded:
                        legal_actions = np.flatnonzero(masks_buf[i])
                        leaf_node.expand_arrays(legal_actions, priors_batch[i, legal_actions])
                    MCTS._backpropagate(leaf_paths[i], float(values_batch[i]))

        for g in games:
            r = _get_root(g)
            assert r is not None
            policy = r.extract_policy(action_size)
            if len(g.board.move_history) < 2 and float(policy.sum()) > 0.0:
                probs = policy.astype(np.float64)
                probs /= probs.sum()
                action = int(self.rng.choice(policy.size, p=probs))
            else:
                max_v = float(policy.max())
                best_actions = np.flatnonzero(np.isclose(policy, max_v))
                action = int(self.rng.choice(best_actions))

            g.board.play(action)
            g.candidate_root = MCTS.advance_root(g.candidate_root, action)
            g.best_root = MCTS.advance_root(g.best_root, action)
