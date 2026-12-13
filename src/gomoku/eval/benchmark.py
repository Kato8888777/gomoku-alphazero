"""15x15 五子棋客觀棋力評測套件（戰術題庫 + 強啟發式對手 HeuristicBot）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gomoku.config import MCTSConfig
from gomoku.env.board import GomokuBoard, Player
from gomoku.env.features import encode_board
from gomoku.mcts.search import MCTS
from gomoku.model.inference import BatchedInferenceEngine

_DIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))


class RandomBot:
    """純隨機合法落子基準對手。"""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, board: GomokuBoard) -> int:
        legal = board.legal_moves()
        return int(self.rng.choice(legal))


class HeuristicBot:
    """規則型強啟發式五子棋對手（連五／活四／沖四／活三／雙殺威脅評分）。

    棋力約相當於熟悉基本攻防（懂得連五、擋四、擋活三、做雙活三／四三）的人類業餘玩家，
    適合作為 AlphaZero 強化學習各階段的客觀試金石。
    """

    def __init__(self, seed: int = 42, noise: float = 0.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def select_action(self, board: GomokuBoard) -> int:
        size = board.board_size
        if not board.move_history:
            return board.coord_to_action(size // 2, size // 2)

        grid = board.grid
        me = int(board.current_player)
        opp = int(board.current_player.opponent)

        # 僅掃描既有棋子周圍距離 <= 2 的空點，大幅加速同時涵蓋所有戰術點
        occupied = np.argwhere(grid != 0)
        cand_mask = np.zeros((size, size), dtype=np.bool_)
        for r, c in occupied:
            r0, r1 = max(0, int(r) - 2), min(size, int(r) + 3)
            c0, c1 = max(0, int(c) - 2), min(size, int(c) + 3)
            cand_mask[r0:r1, c0:c1] = True
        cand_mask &= grid == 0
        candidates = np.argwhere(cand_mask)

        if candidates.shape[0] == 0:
            return int(board.legal_moves()[0])

        best_score = -1.0
        best_actions: list[int] = []
        center = (size - 1) / 2.0

        for r_np, c_np in candidates:
            r, c = int(r_np), int(c_np)
            atk = self._eval_point(grid, size, r, c, me)
            dfn = self._eval_point(grid, size, r, c, opp)
            # 進攻優先於同級防守（例如自己連五 > 擋對手連五；自己活四 > 擋對手活三）
            center_bonus = max(0.0, 7.0 - (abs(r - center) + abs(c - center)) * 0.5)
            score = atk * 1.08 + dfn + center_bonus
            if self.noise > 0.0:
                score += float(self.rng.uniform(0.0, self.noise))

            if score > best_score + 1e-6:
                best_score = score
                best_actions = [r * size + c]
            elif abs(score - best_score) <= 1e-6:
                best_actions.append(r * size + c)

        return int(self.rng.choice(best_actions))

    @staticmethod
    def _eval_point(grid: np.ndarray, size: int, row: int, col: int, color: int) -> float:
        total = 0.0
        open_threes = 0
        fours = 0

        for dr, dc in _DIRS:
            # 計算正向連續同色與端點是否開放（含跳一格延伸判斷）
            cnt = 1
            open_ends = 0
            gap_ext = 0

            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < size and 0 <= c < size and grid[r, c] == color:
                    cnt += 1
                    r += sign * dr
                    c += sign * dc
                if 0 <= r < size and 0 <= c < size and grid[r, c] == 0:
                    open_ends += 1
                    # 檢查跳一格是否有同色（如 XX.X 形成跳活三／跳沖四）
                    r2, c2 = r + sign * dr, c + sign * dc
                    extra = 0
                    while 0 <= r2 < size and 0 <= c2 < size and grid[r2, c2] == color:
                        extra += 1
                        r2 += sign * dr
                        c2 += sign * dc
                    gap_ext = max(gap_ext, extra)

            if cnt >= 5:
                return 1_000_000.0
            if cnt == 4:
                if open_ends == 2:
                    total += 120_000.0
                    fours += 1
                elif open_ends == 1:
                    total += 16_000.0
                    fours += 1
            elif cnt + gap_ext >= 4 and gap_ext > 0:
                total += 11_000.0
                fours += 1
            elif cnt == 3:
                if open_ends == 2:
                    total += 9_000.0
                    open_threes += 1
                elif open_ends == 1:
                    total += 900.0
            elif cnt + gap_ext == 3 and gap_ext > 0 and open_ends >= 1:
                total += 4_500.0
                open_threes += 1
            elif cnt == 2:
                if open_ends == 2:
                    total += 550.0
                elif open_ends == 1:
                    total += 90.0
            elif cnt == 1 and open_ends == 2:
                total += 25.0

        # 雙殺加分（四三、雙四、雙活三）
        if fours >= 2:
            total += 90_000.0
        elif fours >= 1 and open_threes >= 1:
            total += 70_000.0
        elif open_threes >= 2:
            total += 45_000.0

        return total


@dataclass(slots=True)
class TacticalPuzzle:
    name: str
    category: str
    moves: list[tuple[int, int]]  # 黑白交替落子序列，建立盤面
    valid_solutions: set[tuple[int, int]]


def build_tactical_puzzles() -> list[TacticalPuzzle]:
    """建立 12 題標準 15x15 五子棋戰術測驗題（連五、擋四、擋活三、進攻四三／活四）。"""
    return [
        # --- Tier 1: 一步連五必殺 ---
        TacticalPuzzle(
            name="橫向連五",
            category="win_in_1",
            moves=[(7, 4), (0, 0), (7, 5), (0, 2), (7, 6), (0, 4), (7, 7), (0, 6)],
            valid_solutions={(7, 3), (7, 8)},
        ),
        TacticalPuzzle(
            name="斜向連五",
            category="win_in_1",
            moves=[(4, 4), (0, 14), (5, 5), (1, 14), (6, 6), (2, 14), (7, 7), (4, 14)],
            valid_solutions={(3, 3), (8, 8)},
        ),
        TacticalPuzzle(
            name="嵌五（中間補缺）",
            category="win_in_1",
            moves=[(7, 4), (14, 0), (7, 5), (14, 2), (7, 7), (14, 4), (7, 8), (14, 6)],
            valid_solutions={(7, 6)},
        ),
        # --- Tier 2: 必防對手沖四／連四 ---
        TacticalPuzzle(
            name="防守對手橫向沖四",
            category="block_4",
            moves=[(7, 3), (7, 4), (0, 0), (7, 5), (0, 2), (7, 6), (0, 4), (7, 7)],
            valid_solutions={(7, 8)},
        ),
        TacticalPuzzle(
            name="防守對手直向沖四",
            category="block_4",
            moves=[(3, 7), (4, 7), (0, 0), (5, 7), (0, 2), (6, 7), (0, 4), (7, 7)],
            valid_solutions={(8, 7)},
        ),
        TacticalPuzzle(
            name="防守對手嵌四（跳四）",
            category="block_4",
            moves=[(0, 0), (6, 4), (0, 2), (6, 5), (0, 4), (6, 7), (0, 6), (6, 8)],
            valid_solutions={(6, 6)},
        ),
        # --- Tier 3: 必防對手活三 ---
        TacticalPuzzle(
            name="防守對手橫向活三",
            category="block_open_3",
            moves=[(0, 0), (7, 6), (0, 2), (7, 7), (0, 4), (7, 8)],
            valid_solutions={(7, 5), (7, 9)},
        ),
        TacticalPuzzle(
            name="防守對手斜向活三",
            category="block_open_3",
            moves=[(0, 14), (6, 6), (2, 14), (7, 7), (4, 14), (8, 8)],
            valid_solutions={(5, 5), (9, 9)},
        ),
        TacticalPuzzle(
            name="防守對手跳活三 (XX.X)",
            category="block_open_3",
            moves=[(14, 0), (7, 5), (14, 2), (7, 6), (14, 4), (7, 8)],
            valid_solutions={(7, 4), (7, 7), (7, 9)},
        ),
        # --- Tier 4: 主動進攻（活四 / 四三雙殺） ---
        TacticalPuzzle(
            name="活三延伸成活四必勝",
            category="attack",
            moves=[(7, 6), (0, 0), (7, 7), (0, 2), (7, 8), (0, 4)],
            valid_solutions={(7, 5), (7, 9)},
        ),
        TacticalPuzzle(
            name="四三雙殺點（十字交匯）",
            category="attack",
            moves=[
                (7, 5), (0, 0),
                (7, 6), (0, 2),
                (7, 8), (0, 4),
                (5, 7), (1, 0),
                (6, 7), (1, 2),
            ],
            valid_solutions={(7, 7)},
        ),
        TacticalPuzzle(
            name="白棋後手直向活四進攻",
            category="attack",
            moves=[(0, 0), (6, 7), (0, 2), (7, 7), (0, 4), (8, 7), (0, 6)],
            valid_solutions={(5, 7), (9, 7)},
        ),
    ]


@dataclass(slots=True)
class BenchmarkSummary:
    policy_puzzle_hits: int
    mcts_puzzle_hits: int
    total_puzzles: int
    puzzle_details: dict[str, tuple[int, int]]
    vs_random_wins: int
    vs_random_losses: int
    vs_random_draws: int
    vs_heuristic_wins: int
    vs_heuristic_losses: int
    vs_heuristic_draws: int

    @property
    def vs_random_win_rate(self) -> float:
        tot = self.vs_random_wins + self.vs_random_losses + self.vs_random_draws
        return (self.vs_random_wins + 0.5 * self.vs_random_draws) / max(1, tot)

    @property
    def vs_heuristic_win_rate(self) -> float:
        tot = self.vs_heuristic_wins + self.vs_heuristic_losses + self.vs_heuristic_draws
        return (self.vs_heuristic_wins + 0.5 * self.vs_heuristic_draws) / max(1, tot)


def _play_match(
    engine: BatchedInferenceEngine,
    opponent: RandomBot | HeuristicBot,
    mcts_cfg: MCTSConfig,
    history_planes: int,
    num_games: int,
) -> tuple[int, int, int]:
    wins = losses = draws = 0
    mcts = MCTS(mcts_cfg, engine, history_planes=history_planes)

    for g_idx in range(num_games):
        board = GomokuBoard(board_size=15, win_length=5, rule_variant="freestyle")
        ai_color = Player.BLACK if g_idx % 2 == 0 else Player.WHITE
        root = None

        while not board.is_terminal:
            if board.current_player == ai_color:
                policy, root = mcts.search(board, add_exploration_noise=False, root=root)
                action = mcts.select_action(policy, temperature=0.0)
            else:
                action = opponent.select_action(board)
            board.play(action)
            root = MCTS.advance_root(root, action)

        if board.winner == ai_color:
            wins += 1
        elif board.winner == Player.EMPTY or board.winner is None:
            draws += 1
        else:
            losses += 1

    return wins, losses, draws


def evaluate_model_strength(
    engine: BatchedInferenceEngine,
    history_planes: int = 4,
    puzzle_sims: int = 160,
    match_sims: int = 160,
    random_games: int = 6,
    heuristic_games: int = 6,
) -> BenchmarkSummary:
    """全面評估模型在 12 題戰術題庫、對隨機對手與對強啟發式對手的實戰表現。"""
    puzzles = build_tactical_puzzles()
    mcts_cfg = MCTSConfig(
        num_simulations=puzzle_sims,
        c_puct=1.5,
        inference_batch_size=16,
    )
    mcts = MCTS(mcts_cfg, engine, history_planes=history_planes)

    policy_hits = 0
    mcts_hits = 0
    cat_stats: dict[str, list[int]] = {}

    for pz in puzzles:
        board = GomokuBoard(board_size=15, win_length=5, rule_variant="freestyle")
        for r, c in pz.moves:
            assert board.play(board.coord_to_action(r, c)), f"無效題目落子：{pz.name}"

        state = encode_board(board, history_planes=history_planes)
        mask = board.legal_moves_mask()
        priors, _ = engine.predict_single(state, legal_mask=mask)
        pol_coord = board.action_to_coord(int(np.argmax(priors)))

        policy, _ = mcts.search(board, add_exploration_noise=False)
        mcts_coord = board.action_to_coord(mcts.select_action(policy, temperature=0.0))

        p_ok = int(pol_coord in pz.valid_solutions)
        m_ok = int(mcts_coord in pz.valid_solutions)
        policy_hits += p_ok
        mcts_hits += m_ok

        entry = cat_stats.setdefault(pz.category, [0, 0])
        entry[0] += m_ok
        entry[1] += 1

    match_cfg = MCTSConfig(num_simulations=match_sims, c_puct=1.5, inference_batch_size=16)
    r_w, r_l, r_d = (
        _play_match(engine, RandomBot(seed=100), match_cfg, history_planes, random_games)
        if random_games > 0
        else (0, 0, 0)
    )
    h_w, h_l, h_d = (
        _play_match(
            engine, HeuristicBot(seed=200, noise=15.0), match_cfg, history_planes, heuristic_games
        )
        if heuristic_games > 0
        else (0, 0, 0)
    )

    return BenchmarkSummary(
        policy_puzzle_hits=policy_hits,
        mcts_puzzle_hits=mcts_hits,
        total_puzzles=len(puzzles),
        puzzle_details={k: (v[0], v[1]) for k, v in cat_stats.items()},
        vs_random_wins=r_w,
        vs_random_losses=r_l,
        vs_random_draws=r_d,
        vs_heuristic_wins=h_w,
        vs_heuristic_losses=h_l,
        vs_heuristic_draws=h_d,
    )
