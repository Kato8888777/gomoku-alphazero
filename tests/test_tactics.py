"""戰術分析與 VCF 算殺／防殺引擎測試（驗證必勝、必防活三／衝四、破解 VCF 與雙活三）。"""

from __future__ import annotations

from gomoku.config import GameConfig, MCTSConfig, ModelConfig
from gomoku.env.board import GomokuBoard, Player
from gomoku.mcts.search import MCTS
from gomoku.mcts.tactics import analyze_tactics, find_vcf
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet


def _setup_board(
    black_coords: list[tuple[int, int]],
    white_coords: list[tuple[int, int]],
    next_player: Player,
    board_size: int = 15,
) -> GomokuBoard:
    """依給定黑白座標建立非終局測試盤面（交錯落子以符合歷史紀錄）。"""
    board = GomokuBoard(board_size=board_size, win_length=5, rule_variant="freestyle")
    b_idx = 0
    w_idx = 0
    # 交錯下子直到某一色耗盡，再以直接寫入補齊剩餘子並修正 current_player
    while b_idx < len(black_coords) and w_idx < len(white_coords):
        board.play(board.coord_to_action(*black_coords[b_idx]))
        b_idx += 1
        board.play(board.coord_to_action(*white_coords[w_idx]))
        w_idx += 1
    while b_idx < len(black_coords):
        act = board.coord_to_action(*black_coords[b_idx])
        r, c = black_coords[b_idx]
        board._cells[act] = int(Player.BLACK)
        board.grid[r, c] = int(Player.BLACK)
        board.move_history.append(act)
        board.last_move = act
        b_idx += 1
    while w_idx < len(white_coords):
        act = board.coord_to_action(*white_coords[w_idx])
        r, c = white_coords[w_idx]
        board._cells[act] = int(Player.WHITE)
        board.grid[r, c] = int(Player.WHITE)
        board.move_history.append(act)
        board.last_move = act
        w_idx += 1
    board.current_player = next_player
    board.is_terminal = False
    board.winner = None
    return board


def test_immediate_win_beats_opponent_four() -> None:
    """雙方皆有四連時，輪到我方必須直接成五取勝。"""
    board = _setup_board(
        black_coords=[(7, 4), (7, 5), (7, 6), (7, 7)],
        white_coords=[(9, 4), (9, 5), (9, 6), (9, 7)],
        next_player=Player.WHITE,
    )
    decision = analyze_tactics(board)
    assert decision.forced_action in {
        board.coord_to_action(9, 3),
        board.coord_to_action(9, 8),
    }
    assert decision.forced_value == 1.0


def test_mandatory_block_four_even_when_ai_has_open_three() -> None:
    """對手已有衝四時，即使 AI 自己有活三也不能貪攻，必須立刻封堵。"""
    board = _setup_board(
        black_coords=[(7, 5), (7, 6), (7, 7), (7, 8)],
        white_coords=[(7, 4), (10, 5), (10, 6), (10, 7)],  # 白已擋左端，黑右端 (7,9) 成五；白有活三
        next_player=Player.WHITE,
    )
    decision = analyze_tactics(board)
    assert decision.forced_action == board.coord_to_action(7, 9)


def test_mandatory_block_open_three_even_when_ai_is_attacking() -> None:
    """重現用戶回報情境：黑有活三，白自己快連線（有兩子／三子進攻）時，絕不能放生黑活三。"""
    board = _setup_board(
        black_coords=[(7, 5), (7, 6), (7, 7)],
        white_coords=[(3, 5), (3, 6), (2, 8)],  # 白在上方看起來很有進攻機會
        next_player=Player.WHITE,
    )
    decision = analyze_tactics(board)
    assert decision.safe_actions is not None
    # 必須封堵於 (7, 4) 或 (7, 8)；不能放任去下上方進攻點 (3, 4) / (3, 7)
    assert board.coord_to_action(7, 4) in decision.safe_actions
    assert board.coord_to_action(7, 8) in decision.safe_actions
    assert board.coord_to_action(3, 4) not in decision.safe_actions
    assert board.coord_to_action(3, 7) not in decision.safe_actions


def test_mandatory_block_jump_open_three() -> None:
    """跳活三（_ B _ B B _）同樣必須準確辨識並限制防點。"""
    board = _setup_board(
        black_coords=[(7, 5), (7, 7), (7, 8)],
        white_coords=[(3, 3), (3, 4), (4, 4)],
        next_player=Player.WHITE,
    )
    decision = analyze_tactics(board)
    assert decision.safe_actions is not None
    # 跳活三的中空 (7,6) 與兩端 (7,4), (7,9) 皆為有效防點
    assert board.coord_to_action(7, 6) in decision.safe_actions
    assert board.coord_to_action(7, 4) in decision.safe_actions
    assert board.coord_to_action(7, 9) in decision.safe_actions
    assert board.coord_to_action(3, 5) not in decision.safe_actions


def test_vcf_finds_four_three_forced_win() -> None:
    """白方於 (7,7) 落子同時造橫向衝四＋直向活三（四三殺），VCF 應直接秒殺。"""
    board = _setup_board(
        black_coords=[(7, 4), (2, 2), (2, 3), (12, 12)],
        # 白在 row 7 有 (7,5),(7,6),(7,8) → 下 (7,7) 成橫衝四（左被黑(7,4)擋，右迫黑下(7,9)）
        # 同時白在 col 7 有 (6,7),(8,7) → 下 (7,7) 成直活三 (6,7),(7,7),(8,7)！
        white_coords=[(7, 5), (7, 6), (7, 8), (6, 7), (8, 7)],
        next_player=Player.WHITE,
    )
    # 註：(7,7) 落子其實直接與 (7,5)(7,6)(7,8) 形成四連 (7,5..8)，只差 (7,9) 成五！
    vcf = find_vcf(board._cells.copy(), 15, 5, True, int(Player.WHITE), max_depth=10)
    assert vcf is not None
    assert vcf[0] == board.coord_to_action(7, 7)

    decision = analyze_tactics(board)
    assert decision.forced_action == board.coord_to_action(7, 7)
    assert decision.forced_value == 1.0


def test_defends_against_opponent_four_three_vcf() -> None:
    """對手（黑方）下一手有四三必殺時，AI（白方）必須偵測 VCF 並只保留破殺防點。"""
    board = _setup_board(
        # 黑下 (7,7) 形成橫衝四 (7,5..8 被白(7,4)擋左，逼白擋(7,9)) + 直活三 (6,7)(7,7)(8,7)
        black_coords=[(7, 5), (7, 6), (7, 8), (6, 7), (8, 7)],
        white_coords=[(7, 4), (11, 11), (11, 12), (12, 11)],
        next_player=Player.WHITE,
    )
    decision = analyze_tactics(board)
    # 應該偵測到對手 VCF 並將安全動作收斂至能破殺的防點，不包含無關的右下角進攻步 (11,13)
    if decision.forced_action is not None:
        assert decision.forced_action != board.coord_to_action(11, 13)
    else:
        assert decision.safe_actions is not None
        assert board.coord_to_action(7, 7) in decision.safe_actions
        assert board.coord_to_action(11, 13) not in decision.safe_actions


def test_defends_against_opponent_double_three() -> None:
    """對手下一手可於 (7,7) 走出雙活三時，AI 必須限制於拆解雙活三或反手造威脅的步。"""
    board = _setup_board(
        # 黑在 (7,7) 落子將同時形成橫活三 (7,6..8) 與直活三 (6..8,7)
        black_coords=[(7, 6), (7, 8), (6, 7), (8, 7)],
        white_coords=[(2, 2), (2, 10), (12, 2), (12, 12)],
        next_player=Player.WHITE,
    )
    decision = analyze_tactics(board)
    assert decision.safe_actions is not None
    assert board.coord_to_action(7, 7) in decision.safe_actions
    # 角落無關廢步不應被允許
    assert board.coord_to_action(2, 3) not in decision.safe_actions


def test_search_tactical_blocks_open_three_even_with_random_network() -> None:
    """即使搭配隨機未訓練網路，MCTS.search_tactical 也絕不會放生對手活三。"""
    game_cfg = GameConfig(board_size=15, win_length=5, rule_variant="freestyle")
    model_cfg = ModelConfig(num_res_blocks=1, num_channels=16, use_se_block=False)
    mcts_cfg = MCTSConfig(num_simulations=24, inference_batch_size=4)
    net = PolicyValueNet.from_config(game_cfg, model_cfg)
    engine = BatchedInferenceEngine(net, device="cpu", precision="fp32")
    mcts = MCTS(mcts_cfg, engine, history_planes=game_cfg.history_planes)

    board = _setup_board(
        black_coords=[(7, 5), (7, 6), (7, 7)],
        white_coords=[(4, 4), (4, 5), (4, 6)],  # 注意：白自己也有活三，但若白不擋先去成活四會反贏！
        next_player=Player.WHITE,
    )
    # 此盤面雙方皆有活三：輪到白方，白先成活四反而是必勝！（驗證 Level 3A 優先於 Level 4A！）
    act_win, _, _, dec_win = mcts.search_tactical(board)
    assert act_win in {board.coord_to_action(4, 3), board.coord_to_action(4, 7)}
    assert dec_win.forced_value == 1.0

    # 若白只有兩子（無法一步成活四），則必須乖乖封堵黑活三！
    board_def = _setup_board(
        black_coords=[(7, 5), (7, 6), (7, 7)],
        white_coords=[(4, 4), (4, 5), (2, 10)],
        next_player=Player.WHITE,
    )
    act_def, _, _, dec_def = mcts.search_tactical(board_def)
    assert act_def in {board_def.coord_to_action(7, 4), board_def.coord_to_action(7, 8)}
    assert dec_def.tag != ""
