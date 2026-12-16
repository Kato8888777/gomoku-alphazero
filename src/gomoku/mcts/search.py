"""AlphaZero 風格高速 MCTS 搜尋演算法（零 clone `undo()` + 向量化 PUCT + 批次 GPU 評估）。"""

from __future__ import annotations

import numpy as np

from gomoku.config import MCTSConfig
from gomoku.env.board import GomokuBoard
from gomoku.env.features import encode_board, encode_board_into
from gomoku.mcts.node import MCTSNode
from gomoku.mcts.tactics import TacticalDecision, analyze_tactics, filter_mcts_blunder
from gomoku.model.inference import BatchedInferenceEngine


class MCTS:
    """AlphaZero MCTS 搜尋器（搭配 Virtual Loss 批次收集葉節點送往 GPU 推論）。"""

    def __init__(
        self,
        config: MCTSConfig,
        inference_engine: BatchedInferenceEngine,
        history_planes: int = 4,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.inference_engine = inference_engine
        self.history_planes = history_planes
        self.rng = rng or np.random.default_rng()

    def search(
        self,
        board: GomokuBoard,
        add_exploration_noise: bool = True,
        root: MCTSNode | None = None,
        allowed_actions: list[int] | None = None,
    ) -> tuple[np.ndarray, MCTSNode]:
        """對當前盤面執行 MCTS 模擬並回傳落子機率分佈 π 與根節點（支援子樹重用與戰術限縮）。"""
        if board.is_terminal:
            raise ValueError("無法對已終局的棋盤執行 MCTS 搜尋")

        if allowed_actions:
            # 戰術必防剪枝時重建根節點，確保 100% 模擬次數集中於安全防點
            root = MCTSNode(prior=1.0)
            root_mask = np.zeros(board.action_size, dtype=np.bool_)
            for act in allowed_actions:
                if 0 <= act < board.action_size and board._cells[act] == 0:
                    root_mask[act] = True
            if not np.any(root_mask):
                root_mask = board.active_moves_mask(radius=2)
            self._expand_single(root, board, legal_mask=root_mask)
        else:
            if root is None:
                root = MCTSNode(prior=1.0)
            else:
                root.parent = None
                root.parent_idx = -1
                root.action_from_parent = None

            if not root.is_expanded:
                self._expand_single(root, board)

        if add_exploration_noise and root.num_children > 0:
            alpha = np.full(root.num_children, self.config.dirichlet_alpha, dtype=np.float64)
            noise = self.rng.dirichlet(alpha)
            root.add_dirichlet_noise(noise, self.config.dirichlet_epsilon)

        # 使用單一工作棋盤副本配合 O(1) undo，避免每條模擬路徑都重新 clone
        work_board = board.clone()
        remaining = self.config.num_simulations
        batch_limit = max(1, self.config.inference_batch_size)
        num_channels = 2 + self.history_planes + 1
        states_buf = np.empty(
            (batch_limit, num_channels, board.board_size, board.board_size), dtype=np.float32
        )
        masks_buf = np.empty((batch_limit, board.action_size), dtype=np.bool_)

        while remaining > 0:
            batch_n = min(batch_limit, remaining)
            self._run_simulation_batch(root, work_board, batch_n, states_buf, masks_buf)
            remaining -= batch_n

        return root.extract_policy(board.action_size), root

    def search_tactical(
        self,
        board: GomokuBoard,
        root: MCTSNode | None = None,
        vcf_depth: int = 16,
        vcf_nodes: int = 2500,
    ) -> tuple[int, np.ndarray, MCTSNode | None, TacticalDecision]:
        """結合戰術掃描（必勝／必防／VCF 算殺／防漏剪枝）與神經網路 MCTS 搜尋。"""
        decision = analyze_tactics(board, vcf_depth=vcf_depth, vcf_nodes=vcf_nodes)
        if decision.forced_action is not None:
            policy = np.zeros(board.action_size, dtype=np.float32)
            policy[decision.forced_action] = 1.0
            return decision.forced_action, policy, None, decision

        policy, new_root = self.search(
            board,
            add_exploration_noise=False,
            root=root,
            allowed_actions=decision.safe_actions,
        )

        # 依訪問數（或 policy 機率）由高至低排列候選步
        nonzero = np.flatnonzero(policy > 0.0)
        if nonzero.size == 0:
            action = self.select_action(policy, temperature=0.0)
            return action, policy, new_root, decision

        ordered = [int(a) for a in nonzero[np.argsort(policy[nonzero])[::-1]]]
        if decision.safe_actions is None:
            action, avoided = filter_mcts_blunder(
                board,
                ordered,
                max_check=8,
                vcf_depth=min(12, vcf_depth),
                vcf_nodes=min(600, vcf_nodes),
            )
            if avoided:
                decision.tag = "避開對手殺招"
        else:
            action = ordered[0]

        return action, policy, new_root, decision

    def _expand_single(
        self,
        node: MCTSNode,
        board: GomokuBoard,
        legal_mask: np.ndarray | None = None,
    ) -> float:
        state = encode_board(board, history_planes=self.history_planes)
        mask = legal_mask if legal_mask is not None else board.active_moves_mask(radius=2)
        priors, value = self.inference_engine.predict_single(state, legal_mask=mask)
        legal_actions = np.flatnonzero(mask)
        node.expand_arrays(legal_actions, priors[legal_actions])
        return value

    def _run_simulation_batch(
        self,
        root: MCTSNode,
        work_board: GomokuBoard,
        batch_size: int,
        states_buf: np.ndarray,
        masks_buf: np.ndarray,
    ) -> None:
        c_puct = self.config.c_puct
        v_loss = self.config.virtual_loss

        unique_leaves: list[MCTSNode] = []
        leaf_to_idx: dict[int, int] = {}
        pending_paths: list[tuple[list[MCTSNode], int | None, float | None]] = []

        for _ in range(batch_size):
            node = root
            path: list[MCTSNode] = [node]
            depth = 0

            while node.is_expanded and not work_board.is_terminal:
                action, node = node.select_child(c_puct=c_puct, virtual_loss=v_loss)
                work_board.play(action)
                depth += 1
                path.append(node)

            for n in path:
                n.apply_virtual_loss()

            if work_board.is_terminal:
                term_val = work_board.outcome_for(work_board.current_player)
                assert term_val is not None
                pending_paths.append((path, None, term_val))
            else:
                node_id = id(node)
                if node_id not in leaf_to_idx:
                    idx = len(unique_leaves)
                    leaf_to_idx[node_id] = idx
                    unique_leaves.append(node)
                    encode_board_into(work_board, states_buf[idx], self.history_planes)
                    masks_buf[idx] = work_board.active_moves_mask(radius=2)
                pending_paths.append((path, leaf_to_idx[node_id], None))

            for _ in range(depth):
                work_board.undo()

        eval_values: np.ndarray | None = None
        num_unique = len(unique_leaves)
        if num_unique > 0:
            priors_batch, eval_values = self.inference_engine.predict_batch(
                states_buf[:num_unique], legal_masks=masks_buf[:num_unique]
            )
            for idx, leaf_node in enumerate(unique_leaves):
                if not leaf_node.is_expanded:
                    legal_actions = np.flatnonzero(masks_buf[idx])
                    leaf_node.expand_arrays(legal_actions, priors_batch[idx, legal_actions])

        for path, leaf_idx, term_val in pending_paths:
            for n in path:
                n.revert_virtual_loss()
            if term_val is not None:
                leaf_value = term_val
            else:
                assert eval_values is not None and leaf_idx is not None
                leaf_value = float(eval_values[leaf_idx])
            self._backpropagate(path, leaf_value)

    @staticmethod
    def _backpropagate(path: list[MCTSNode], leaf_value: float) -> None:
        """將葉節點（當前玩家視角）價值反向傳播至根節點。"""
        value = -leaf_value
        for node in reversed(path):
            node.record_visit(value)
            value = -value

    def select_action(self, policy: np.ndarray, temperature: float = 1.0) -> int:
        if policy.ndim != 1 or policy.size == 0:
            raise ValueError(f"無效的 policy 形狀：{policy.shape}")

        if temperature <= 1e-3:
            max_val = float(policy.max())
            best_actions = np.flatnonzero(np.isclose(policy, max_val))
            return int(self.rng.choice(best_actions))

        nonzero_mask = policy > 0.0
        if not np.any(nonzero_mask):
            raise ValueError("policy 全為 0，無合法動作可選")

        log_p = np.zeros_like(policy, dtype=np.float64)
        log_p[nonzero_mask] = np.log(policy[nonzero_mask].astype(np.float64)) / temperature
        log_p[nonzero_mask] -= log_p[nonzero_mask].max()

        probs = np.zeros_like(policy, dtype=np.float64)
        probs[nonzero_mask] = np.exp(log_p[nonzero_mask])
        probs /= probs.sum()
        return int(self.rng.choice(policy.size, p=probs))

    @staticmethod
    def advance_root(root: MCTSNode | None, action: int) -> MCTSNode | None:
        """落子後重用對應子節點作為下一手的新根節點。"""
        if root is None:
            return None
        next_root = root.get_child_by_action(action)
        if next_root is None:
            return None
        next_root.parent = None
        next_root.parent_idx = -1
        next_root.action_from_parent = None
        return next_root
