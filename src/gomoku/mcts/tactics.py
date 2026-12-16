"""五子棋戰術分析與 VCF（連衝四／四三／活四）算殺與防殺引擎。

設計目標：
1. 彌補純 MCTS 在有限模擬次數下對深層連衝四（VCF）、四三殺、雙活三與必防活三的搜尋盲區。
2. 徹底修正「AI 看到自己快連線就忽略封堵對手活三／衝四／連殺」的戰術失誤。
3. 演算法結構與瀏覽器端 `docs/engine.js` 保持 1:1 對應，確保本地與 GitHub Pages 強度一致。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from gomoku.env.board import GomokuBoard

_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1),
)


@dataclass(slots=True)
class TacticalDecision:
    """根節點戰術分析結果。"""

    forced_action: int | None = None
    forced_value: float | None = None
    safe_actions: list[int] | None = None
    tag: str = ""
    vcf_line: list[int] = field(default_factory=list)


class _ZobristTable:
    """輕量級確定性 Zobrist 雜湊表（依棋盤尺寸快取）。"""

    _cache: dict[int, tuple[list[int], list[int]]] = {}

    @classmethod
    def get(cls, action_size: int) -> tuple[list[int], list[int]]:
        table = cls._cache.get(action_size)
        if table is None:
            rng = np.random.default_rng(20261216 + action_size)
            black_keys = [int(x) for x in rng.integers(1, (1 << 63) - 1, size=action_size)]
            white_keys = [int(x) for x in rng.integers(1, (1 << 63) - 1, size=action_size)]
            table = (black_keys, white_keys)
            cls._cache[action_size] = table
        return table


def _is_five_dir(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    row: int,
    col: int,
    dr: int,
    dc: int,
    target: int,
) -> bool:
    """假設 (row, col) 落子為 target 時，檢查單一方向 (dr, dc) 是否形成連五。"""
    count = 1
    r, c = row + dr, col + dc
    while 0 <= r < size and 0 <= c < size and cells[r * size + c] == target:
        count += 1
        r += dr
        c += dc
    r, c = row - dr, col - dc
    while 0 <= r < size and 0 <= c < size and cells[r * size + c] == target:
        count += 1
        r -= dr
        c -= dc
    return count >= win_len if freestyle else count == win_len


def _is_five_at(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    pos: int,
    target: int,
) -> bool:
    """假設空位 pos 落子為 target，檢查四方向任一方向是否直接連五。"""
    row, col = divmod(pos, size)
    for dr, dc in _DIRECTIONS:
        if _is_five_dir(cells, size, win_len, freestyle, row, col, dr, dc, target):
            return True
    return False


def _candidate_cells(cells: list[int], size: int, radius: int = 2) -> list[int]:
    """收集距離既有棋子切比雪夫距離 <= radius 的空位（涵蓋 100% 連五／衝四／活三點）。"""
    action_size = size * size
    if size < 9:
        return [i for i in range(action_size) if cells[i] == 0]

    occupied = [i for i in range(action_size) if cells[i] != 0]
    if not occupied:
        return []

    seen = bytearray(action_size)
    out: list[int] = []
    for idx in occupied:
        r, c = divmod(idx, size)
        r0 = 0 if r < radius else r - radius
        r1 = size if r + radius + 1 > size else r + radius + 1
        c0 = 0 if c < radius else c - radius
        c1 = size if c + radius + 1 > size else c + radius + 1
        for nr in range(r0, r1):
            row_off = nr * size
            for nc in range(c0, c1):
                pos = row_off + nc
                if cells[pos] == 0 and not seen[pos]:
                    seen[pos] = 1
                    out.append(pos)
    return out


def find_immediate_wins(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    target: int,
    candidates: list[int] | None = None,
) -> list[int]:
    """回傳 target 一步直接成五的所有空位。"""
    cands = candidates if candidates is not None else _candidate_cells(cells, size, radius=2)
    wins: list[int] = []
    for pos in cands:
        if cells[pos] == 0 and _is_five_at(cells, size, win_len, freestyle, pos, target):
            wins.append(pos)
    return wins


def _win_targets_after_move(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    pos: int,
    target: int,
) -> list[int]:
    """假設 target 落子於空位 pos，回傳落子後沿四方向產生的所有「下一步成五」空位。

    - len >= 2：代表此手形成活四（Open-4）或雙衝四（Double-4），對手無法單步兼防。
    - len == 1：代表此手形成單衝四（Simple Four），唯一的目標格即為對手必防點。
    """
    row, col = divmod(pos, size)
    cells[pos] = target
    targets: list[int] = []
    span = win_len - 1
    for dr, dc in _DIRECTIONS:
        for k in range(-span, span + 1):
            if k == 0:
                continue
            nr = row + k * dr
            nc = col + k * dc
            if 0 <= nr < size and 0 <= nc < size:
                epos = nr * size + nc
                if cells[epos] == 0 and epos not in targets:
                    if _is_five_dir(cells, size, win_len, freestyle, nr, nc, dr, dc, target):
                        targets.append(epos)
    cells[pos] = 0
    return targets


def _creates_open_three_dirs(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    pos: int,
    target: int,
) -> int:
    """精確計算 target 落子於 pos 後，新形成幾個「真活三／跳活三」方向。

    定義：在某方向 (dr, dc) 上，若 pos 本身尚未構成衝四，且存在距離 <= win_len-2 的空位 e，
    使得在 e 補一子後能形成包含 pos 與 e 的連續 (win_len - 1) 顆同色棋，且該連續棋段兩端皆空
    並各自能成五（即活四），則該方向為真活三（完整涵蓋連活三、跳活三與邊界壓縮特例）。
    """
    row, col = divmod(pos, size)
    cells[pos] = target
    open_three_count = 0
    span_four = win_len - 1
    span_three = win_len - 2

    for dr, dc in _DIRECTIONS:
        # 若此方向已經形成衝四／活四，則歸類為四而非活三
        has_four_in_dir = False
        for k in range(-span_four, span_four + 1):
            if k == 0:
                continue
            nr = row + k * dr
            nc = col + k * dc
            if 0 <= nr < size and 0 <= nc < size:
                epos = nr * size + nc
                if cells[epos] == 0 and _is_five_dir(
                    cells, size, win_len, freestyle, nr, nc, dr, dc, target
                ):
                    has_four_in_dir = True
                    break
        if has_four_in_dir:
            continue

        # 檢查是否存在補點 e 讓 pos 所在連續段升級成真活四
        found_open_three = False
        for k in range(-span_three, span_three + 1):
            if k == 0:
                continue
            er = row + k * dr
            ec = col + k * dc
            if not (0 <= er < size and 0 <= ec < size):
                continue
            epos = er * size + ec
            if cells[epos] != 0:
                continue

            cells[epos] = target
            # 從 e 向兩端延伸統計連續同色棋段，確認包含 pos 且長度恰好為 win_len - 1
            saw_pos = False
            run_len = 1

            rr, cc = er + dr, ec + dc
            while 0 <= rr < size and 0 <= cc < size and cells[rr * size + cc] == target:
                if rr == row and cc == col:
                    saw_pos = True
                run_len += 1
                rr += dr
                cc += dc
            pos_end_r, pos_end_c = rr, cc

            rr, cc = er - dr, ec - dc
            while 0 <= rr < size and 0 <= cc < size and cells[rr * size + cc] == target:
                if rr == row and cc == col:
                    saw_pos = True
                run_len += 1
                rr -= dr
                cc -= dc
            neg_end_r, neg_end_c = rr, cc

            if (
                saw_pos
                and run_len == win_len - 1
                and 0 <= pos_end_r < size
                and 0 <= pos_end_c < size
                and 0 <= neg_end_r < size
                and 0 <= neg_end_c < size
                and cells[pos_end_r * size + pos_end_c] == 0
                and cells[neg_end_r * size + neg_end_c] == 0
                and _is_five_dir(
                    cells, size, win_len, freestyle, pos_end_r, pos_end_c, dr, dc, target
                )
                and _is_five_dir(
                    cells, size, win_len, freestyle, neg_end_r, neg_end_c, dr, dc, target
                )
            ):
                found_open_three = True

            cells[epos] = 0
            if found_open_three:
                break

        if found_open_three:
            open_three_count += 1

    cells[pos] = 0
    return open_three_count


def find_unstoppable_fours(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    target: int,
    candidates: list[int] | None = None,
) -> list[int]:
    """回傳 target 一步即可形成活四或雙衝四（>= 2 個成五點）的所有空位。"""
    cands = candidates if candidates is not None else _candidate_cells(cells, size, radius=2)
    out: list[int] = []
    for pos in cands:
        if cells[pos] != 0:
            continue
        if len(_win_targets_after_move(cells, size, win_len, freestyle, pos, target)) >= 2:
            out.append(pos)
    return out


def find_double_threes(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    target: int,
    candidates: list[int] | None = None,
) -> list[int]:
    """回傳 target 一步即可形成雙活三（>= 2 個真活三方向）的所有空位。"""
    cands = candidates if candidates is not None else _candidate_cells(cells, size, radius=2)
    out: list[int] = []
    for pos in cands:
        if cells[pos] != 0:
            continue
        if _creates_open_three_dirs(cells, size, win_len, freestyle, pos, target) >= 2:
            out.append(pos)
    return out


def find_vcf(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    attacker: int,
    max_depth: int = 16,
    max_nodes: int = 2500,
    time_limit_ms: float = 40.0,
) -> list[int] | None:
    """執行深度受限的 VCF（連衝四／四三殺／雙四殺）算殺搜尋。

    回傳值：若找到必勝連殺序列，回傳 `[attacker_m1, defender_d1, ..., winning_move]`；
    否則回傳 `None`。
    """
    defender = -attacker
    black_keys, white_keys = _ZobristTable.get(size * size)

    # 計算初始盤面 Zobrist 雜湊
    h = 0
    for idx, val in enumerate(cells):
        if val == 1:
            h ^= black_keys[idx]
        elif val == -1:
            h ^= white_keys[idx]

    atk_keys = black_keys if attacker == 1 else white_keys
    def_keys = black_keys if defender == 1 else white_keys
    failed_depth: dict[int, int] = {}
    deadline = time.perf_counter() + time_limit_ms / 1000.0
    nodes = 0

    def _dfs(rem_depth: int, cur_hash: int) -> list[int] | None:
        nonlocal nodes
        if rem_depth <= 0 or nodes >= max_nodes or time.perf_counter() >= deadline:
            return None
        prev_fail = failed_depth.get(cur_hash, -1)
        if prev_fail >= rem_depth:
            return None

        nodes += 1
        cands = _candidate_cells(cells, size, radius=2)

        # 1. 攻方能否立刻成五？
        for pos in cands:
            if _is_five_at(cells, size, win_len, freestyle, pos, attacker):
                return [pos]

        # 2. 守方若已有成五點，攻方已失先手無法再靠非成五衝四取勝
        for pos in cands:
            if _is_five_at(cells, size, win_len, freestyle, pos, defender):
                failed_depth[cur_hash] = rem_depth
                return None

        # 3. 收集攻方所有衝四與活四／雙四步
        simple_fours: list[tuple[int, int, int]] = []
        for pos in cands:
            targets = _win_targets_after_move(cells, size, win_len, freestyle, pos, attacker)
            if len(targets) >= 2:
                # 形成活四或雙衝四，且守方當前無成五點 → 必勝！
                return [pos]
            if len(targets) == 1 and rem_depth >= 3:
                # 優先嘗試同時帶活三的四三候選步，大幅加速收斂
                priority = _creates_open_three_dirs(cells, size, win_len, freestyle, pos, attacker)
                simple_fours.append((priority, pos, targets[0]))

        if not simple_fours:
            failed_depth[cur_hash] = rem_depth
            return None

        simple_fours.sort(key=lambda item: item[0], reverse=True)

        for _, move, forced_reply in simple_fours:
            if nodes >= max_nodes or time.perf_counter() >= deadline:
                break
            cells[move] = attacker
            # 若守方的被迫防點恰好讓守方直接成五，此路失敗
            if _is_five_at(cells, size, win_len, freestyle, forced_reply, defender):
                cells[move] = 0
                continue

            cells[forced_reply] = defender
            next_hash = cur_hash ^ atk_keys[move] ^ def_keys[forced_reply]
            sub = _dfs(rem_depth - 2, next_hash)
            cells[forced_reply] = 0
            cells[move] = 0

            if sub is not None:
                return [move, forced_reply, *sub]

        failed_depth[cur_hash] = rem_depth
        return None

    return _dfs(max_depth, h)


def _opponent_has_immediate_kill(
    cells: list[int],
    size: int,
    win_len: int,
    freestyle: bool,
    mover: int,
    move: int,
    vcf_depth: int = 12,
    vcf_nodes: int = 800,
    vcf_time_ms: float = 12.0,
) -> bool:
    """測試 mover 落子於 move 後，對手是否立即握有成五、活四／雙四或 VCF 必殺。

    特例處理（反衝四）：若 move 本身形成己方單衝四（迫使對手回應 forced_reply），
    則檢驗在 `(move, forced_reply)` 之後對手是否仍保有成五、活四或 VCF 威脅，
    藉此區分「真正化解威脅的妙手反衝四」與「只拖延一手卻沒解決問題的無效衝四」。
    """
    opp = -mover
    mover_targets = _win_targets_after_move(cells, size, win_len, freestyle, move, mover)
    cells[move] = mover
    try:
        # 1. 對手是否原本就有成五點且沒被擋住（或此手放生對手成五）？
        cands = _candidate_cells(cells, size, radius=2)
        opp_wins = find_immediate_wins(cells, size, win_len, freestyle, opp, cands)
        if opp_wins:
            return True

        # 2. 若此手本身構成己方活四／雙四且對手無成五點 → 己方直接必勝，絕對安全！
        if len(mover_targets) >= 2:
            return False

        # 3. 若此手為己方單衝四，對手被迫先擋 forced_reply，檢驗之後局勢
        if len(mover_targets) == 1:
            forced_reply = mover_targets[0]
            if _is_five_at(cells, size, win_len, freestyle, forced_reply, opp):
                return True
            cells[forced_reply] = opp
            try:
                cands2 = _candidate_cells(cells, size, radius=2)
                # 若對手被迫防點反造對手衝四，且我方無法立刻成五 → 危險
                opp_wins2 = find_immediate_wins(cells, size, win_len, freestyle, opp, cands2)
                if opp_wins2:
                    my_wins2 = find_immediate_wins(cells, size, win_len, freestyle, mover, cands2)
                    return len(my_wins2) == 0
                # 若此反衝四之後我方自己有活四或成五 → 安全
                if find_immediate_wins(cells, size, win_len, freestyle, mover, cands2):
                    return False
                if find_unstoppable_fours(cells, size, win_len, freestyle, mover, cands2):
                    return False
                # 否則看對手原本的活四威脅是否真的被這手反衝四破壞掉了
                if find_unstoppable_fours(cells, size, win_len, freestyle, opp, cands2):
                    return True
                if vcf_depth > 0:
                    if (
                        find_vcf(
                            cells,
                            size,
                            win_len,
                            freestyle,
                            opp,
                            max_depth=vcf_depth,
                            max_nodes=vcf_nodes,
                            time_limit_ms=vcf_time_ms,
                        )
                        is not None
                    ):
                        return True
                return False
            finally:
                cells[forced_reply] = 0

        # 4. 一般非衝四步：檢查對手是否立刻能走出活四／雙四
        if find_unstoppable_fours(cells, size, win_len, freestyle, opp, cands):
            return True

        # 5. 檢查對手是否立刻擁有 VCF 連衝四必殺
        if vcf_depth > 0:
            if (
                find_vcf(
                    cells,
                    size,
                    win_len,
                    freestyle,
                    opp,
                    max_depth=vcf_depth,
                    max_nodes=vcf_nodes,
                    time_limit_ms=vcf_time_ms,
                )
                is not None
            ):
                return True

        return False
    finally:
        cells[move] = 0


def analyze_tactics(
    board: GomokuBoard,
    vcf_depth: int = 16,
    vcf_nodes: int = 2500,
    vcf_time_ms: float = 40.0,
) -> TacticalDecision:
    """在 MCTS 搜尋前對當前盤面執行完整戰術掃描（攻殺優先 + 強制防殺剪枝）。"""
    if board.is_terminal:
        return TacticalDecision()

    size = board.board_size
    win_len = board.win_length
    freestyle = board.rule_variant == "freestyle"
    mover = int(board.current_player)
    opp = -mover
    # 在副本上操作避免汙染原棋盤
    cells = board._cells.copy()

    if len(board.move_history) == 0:
        return TacticalDecision()

    cands = _candidate_cells(cells, size, radius=2)
    if not cands:
        return TacticalDecision()

    # Level 1：己方一步成五 → 立刻必勝
    my_wins = find_immediate_wins(cells, size, win_len, freestyle, mover, cands)
    if my_wins:
        return TacticalDecision(
            forced_action=my_wins[0],
            forced_value=1.0,
            tag="連五必勝",
            vcf_line=[my_wins[0]],
        )

    # Level 2：對手一步成五 → 強制必防（絕不因自己要進攻而放生！）
    opp_wins = find_immediate_wins(cells, size, win_len, freestyle, opp, cands)
    if opp_wins:
        if len(opp_wins) == 1:
            return TacticalDecision(
                forced_action=opp_wins[0],
                forced_value=None,
                tag="必防對手成五",
            )
        # 對手已有雙四／活四，必敗但仍回傳可擋點之一並標記必敗評估
        return TacticalDecision(
            forced_action=opp_wins[0],
            forced_value=-1.0,
            tag="對手已成雙四／活四",
        )

    # Level 3A：己方一步活四／雙四 → 必勝
    my_unstoppable = find_unstoppable_fours(cells, size, win_len, freestyle, mover, cands)
    if my_unstoppable:
        return TacticalDecision(
            forced_action=my_unstoppable[0],
            forced_value=1.0,
            tag="活四／雙四必勝",
            vcf_line=[my_unstoppable[0]],
        )

    # Level 3B：己方深度 VCF（涵蓋連衝四、四三殺、連衝四轉活四）→ 立刻秒殺
    my_vcf = find_vcf(
        cells,
        size,
        win_len,
        freestyle,
        mover,
        max_depth=vcf_depth,
        max_nodes=vcf_nodes,
        time_limit_ms=vcf_time_ms,
    )
    if my_vcf is not None:
        return TacticalDecision(
            forced_action=my_vcf[0],
            forced_value=1.0,
            tag=f"VCF {len(my_vcf)} 手必殺",
            vcf_line=my_vcf,
        )

    # Level 4A：對手已經有活三（下一步可成活四／雙四）→ 找出所有能真正封堵的救命手！
    opp_unstoppable = find_unstoppable_fours(cells, size, win_len, freestyle, opp, cands)
    if opp_unstoppable:
        safe = [
            m
            for m in cands
            if not _opponent_has_immediate_kill(
                cells,
                size,
                win_len,
                freestyle,
                mover,
                m,
                vcf_depth=10,
                vcf_nodes=500,
                vcf_time_ms=8.0,
            )
        ]
        if safe:
            if len(safe) == 1:
                return TacticalDecision(
                    forced_action=safe[0],
                    forced_value=None,
                    safe_actions=safe,
                    tag="唯一防點（封堵活四）",
                )
            return TacticalDecision(
                safe_actions=safe,
                tag="必防剪枝（封堵活三／活四）",
            )
        # 若所有步都擋不住對手活四＋連殺，退回優先擋對手活四點交給 MCTS 掙扎
        return TacticalDecision(
            safe_actions=opp_unstoppable,
            tag="險境防守（對手多點威脅）",
        )

    # Level 4B：對手目前已有 VCF（連衝四／四三）必殺 → 找出所有能破殺的防點！
    opp_vcf = find_vcf(
        cells,
        size,
        win_len,
        freestyle,
        opp,
        max_depth=min(14, vcf_depth),
        max_nodes=min(1800, vcf_nodes),
        time_limit_ms=min(30.0, vcf_time_ms),
    )
    if opp_vcf is not None:
        safe = [
            m
            for m in cands
            if not _opponent_has_immediate_kill(
                cells,
                size,
                win_len,
                freestyle,
                mover,
                m,
                vcf_depth=min(12, vcf_depth),
                vcf_nodes=800,
                vcf_time_ms=10.0,
            )
        ]
        if safe:
            if len(safe) == 1:
                return TacticalDecision(
                    forced_action=safe[0],
                    forced_value=None,
                    safe_actions=safe,
                    tag="唯一防點（破解 VCF）",
                )
            return TacticalDecision(
                safe_actions=safe,
                tag="必防剪枝（破解對手 VCF）",
            )

    # Level 4C：對手下一步可走「雙活三」→ 限制為能破壞雙活三、或我方同步造活三／衝四奪先手的步！
    opp_double_threes = find_double_threes(cells, size, win_len, freestyle, opp, cands)
    if opp_double_threes:
        safe_d3: list[int] = []
        for m in cands:
            # 若此手直接構成我方衝四或活三（奪回先手）且不放生對手即時殺 → 允許反擊
            my_targets = _win_targets_after_move(cells, size, win_len, freestyle, m, mover)
            my_o3 = _creates_open_three_dirs(cells, size, win_len, freestyle, m, mover)
            if (len(my_targets) >= 1 or my_o3 >= 1) and not _opponent_has_immediate_kill(
                cells,
                size,
                win_len,
                freestyle,
                mover,
                m,
                vcf_depth=10,
                vcf_nodes=400,
                vcf_time_ms=6.0,
            ):
                safe_d3.append(m)
                continue

            # 否則檢驗落子 m 後是否成功拆掉對手所有雙活三點
            cells[m] = mover
            still_d3 = False
            for d3_pos in opp_double_threes:
                if d3_pos == m:
                    continue
                if cells[d3_pos] == 0 and (
                    _creates_open_three_dirs(cells, size, win_len, freestyle, d3_pos, opp) >= 2
                ):
                    still_d3 = True
                    break
            cells[m] = 0
            if not still_d3 and not _opponent_has_immediate_kill(
                cells,
                size,
                win_len,
                freestyle,
                mover,
                m,
                vcf_depth=10,
                vcf_nodes=400,
                vcf_time_ms=6.0,
            ):
                safe_d3.append(m)

        if safe_d3:
            return TacticalDecision(
                safe_actions=safe_d3,
                tag="必防剪枝（封堵雙活三）",
            )

    return TacticalDecision()


def filter_mcts_blunder(
    board: GomokuBoard,
    ordered_actions: list[int],
    max_check: int = 8,
    vcf_depth: int = 12,
    vcf_nodes: int = 600,
) -> tuple[int, bool]:
    """MCTS 搜尋後的最終防漏檢查：依訪問數排序挑選第一個不會送對手活四／VCF 的安全步。

    回傳 `(chosen_action, avoided_blunder)`。
    """
    if not ordered_actions:
        raise ValueError("ordered_actions 不可為空")
    if board.is_terminal:
        return ordered_actions[0], False

    size = board.board_size
    win_len = board.win_length
    freestyle = board.rule_variant == "freestyle"
    mover = int(board.current_player)
    cells = board._cells.copy()

    limit = min(max_check, len(ordered_actions))
    for idx in range(limit):
        act = ordered_actions[idx]
        if cells[act] != 0:
            continue
        if not _opponent_has_immediate_kill(
            cells,
            size,
            win_len,
            freestyle,
            mover,
            act,
            vcf_depth=vcf_depth,
            vcf_nodes=vcf_nodes,
            vcf_time_ms=8.0,
        ):
            return act, idx > 0

    return ordered_actions[0], False
