"""高速向量化 MCTS 樹節點（懶建立子節點 + 平面 NumPy PUCT + FPU 探索集中）。"""

from __future__ import annotations

import math

import numpy as np


class MCTSNode:
    """單一搜尋樹節點。

    效能關鍵：
    - 展開時僅保存平面 NumPy 陣列（`_actions`, `_priors`, `_visits`, `_value_sums`, `_vloss`），
      僅當某動作實際被選中時才懶建立子節點（減少 ~95% Python 物件配置）。
    - `select_child()` 以單次 NumPy 向量化運算計算所有合法子節點的 PUCT + FPU 分數。
    """

    __slots__ = (
        "prior",
        "parent",
        "parent_idx",
        "action_from_parent",
        "visit_count",
        "value_sum",
        "virtual_loss_count",
        "_actions",
        "_priors",
        "_visits",
        "_value_sums",
        "_vloss",
        "_child_nodes",
    )

    def __init__(
        self,
        prior: float,
        parent: MCTSNode | None = None,
        action_from_parent: int | None = None,
        parent_idx: int = -1,
    ) -> None:
        self.prior: float = float(prior)
        self.parent: MCTSNode | None = parent
        self.parent_idx: int = parent_idx
        self.action_from_parent: int | None = action_from_parent
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.virtual_loss_count: int = 0

        self._actions: np.ndarray | None = None
        self._priors: np.ndarray | None = None
        self._visits: np.ndarray | None = None
        self._value_sums: np.ndarray | None = None
        self._vloss: np.ndarray | None = None
        self._child_nodes: dict[int, MCTSNode] = {}

    @property
    def is_expanded(self) -> bool:
        return self._actions is not None and self._actions.size > 0

    @property
    def num_children(self) -> int:
        return 0 if self._actions is None else int(self._actions.size)

    @property
    def children(self) -> dict[int, MCTSNode]:
        """回傳已實際造訪／建立的子節點字典（供測試與子樹重用介面相容）。"""
        if self._actions is None:
            return {}
        return {int(self._actions[idx]): child for idx, child in self._child_nodes.items()}

    @property
    def q_value(self) -> float:
        """平均動作價值 Q(s, a)（父節點玩家視角）。"""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def expand_arrays(self, legal_actions: np.ndarray, legal_priors: np.ndarray) -> None:
        """以向量化陣列直接展開節點（零子節點物件配置）。"""
        if self._actions is not None:
            return
        n = legal_actions.size
        if n == 0:
            return
        self._actions = np.ascontiguousarray(legal_actions, dtype=np.int16)
        self._priors = np.ascontiguousarray(legal_priors, dtype=np.float32)
        self._visits = np.zeros(n, dtype=np.int32)
        self._value_sums = np.zeros(n, dtype=np.float32)
        self._vloss = np.zeros(n, dtype=np.int32)

    def expand(self, action_priors: dict[int, float]) -> None:
        """從 `{action: prior}` 字典展開子節點（相容介面）。"""
        if self._actions is not None or not action_priors:
            return
        actions = np.fromiter(action_priors.keys(), dtype=np.int16, count=len(action_priors))
        priors = np.fromiter(action_priors.values(), dtype=np.float32, count=len(action_priors))
        self.expand_arrays(actions, priors)

    def select_child(
        self,
        c_puct: float,
        virtual_loss: float = 1.0,
        fpu_reduction: float = 0.15,
    ) -> tuple[int, MCTSNode]:
        """以向量化 PUCT + FPU 公式挑選最佳子節點並按需懶建立 MCTSNode。"""
        if self._actions is None or self._priors is None:
            raise RuntimeError("無法在未展開的葉節點呼叫 select_child")
        assert self._visits is not None
        assert self._value_sums is not None
        assert self._vloss is not None

        parent_n = max(1, self.visit_count + self.virtual_loss_count)
        u_factor = c_puct * math.sqrt(parent_n)

        if virtual_loss > 0.0 and self.virtual_loss_count > 0:
            eff_n = self._visits + self._vloss
            eff_w = self._value_sums - virtual_loss * self._vloss
        else:
            eff_n = self._visits
            eff_w = self._value_sums

        # KataGo 風格動態 FPU：根節點不做 FPU 懲罰；非根節點依已探索先驗總和縮放，
        # 網路確定度高時集中搜尋，先驗平坦時仍保持充分探索。
        if self.parent is None or self.visit_count == 0 or fpu_reduction <= 0.0:
            fpu_val = 0.0
        else:
            visited_policy = float(self._priors[eff_n > 0].sum())
            fpu_val = -self.q_value - fpu_reduction * math.sqrt(max(0.0, visited_policy))

        eff_q = np.where(eff_n > 0, eff_w / np.maximum(eff_n, 1), fpu_val)
        scores = eff_q + (u_factor * self._priors) / (1.0 + eff_n)
        best_idx = int(np.argmax(scores))

        action = int(self._actions[best_idx])
        child = self._child_nodes.get(best_idx)
        if child is None:
            child = MCTSNode(
                prior=float(self._priors[best_idx]),
                parent=self,
                action_from_parent=action,
                parent_idx=best_idx,
            )
            self._child_nodes[best_idx] = child
        return action, child

    def apply_virtual_loss(self) -> None:
        self.virtual_loss_count += 1
        if self.parent is not None and self.parent._vloss is not None and self.parent_idx >= 0:
            self.parent._vloss[self.parent_idx] += 1

    def revert_virtual_loss(self) -> None:
        self.virtual_loss_count -= 1
        if self.parent is not None and self.parent._vloss is not None and self.parent_idx >= 0:
            self.parent._vloss[self.parent_idx] -= 1

    def record_visit(self, value: float) -> None:
        """同步更新自身與父節點平面陣列的造訪次數與累計價值。"""
        self.visit_count += 1
        self.value_sum += value
        if self.parent is not None and self.parent._visits is not None and self.parent_idx >= 0:
            self.parent._visits[self.parent_idx] += 1
            self.parent._value_sums[self.parent_idx] += value  # type: ignore[index]

    def add_dirichlet_noise(
        self,
        noise: np.ndarray | list[float] | tuple[float, ...],
        epsilon: float,
    ) -> None:
        """向量化將 Dirichlet 雜訊混入根節點先驗機率。"""
        if self._priors is None or self._priors.size == 0:
            return
        noise_arr = np.asarray(noise, dtype=np.float32)
        if noise_arr.size != self._priors.size:
            raise ValueError("Dirichlet 雜訊長度與子節點數量不一致")
        self._priors = (1.0 - epsilon) * self._priors + epsilon * noise_arr

    def extract_policy(self, action_size: int) -> np.ndarray:
        """直接從平面造訪陣列抽出策略分佈 π（無迴圈配置）。"""
        policy = np.zeros(action_size, dtype=np.float32)
        if self._actions is None or self._visits is None or self._priors is None:
            return policy
        total = int(self._visits.sum())
        if total > 0:
            policy[self._actions] = self._visits.astype(np.float32) / float(total)
        else:
            s = float(self._priors.sum())
            if s > 0.0:
                policy[self._actions] = self._priors / s
        return policy

    def get_child_by_action(self, action: int) -> MCTSNode | None:
        if self._actions is None:
            return None
        matches = np.flatnonzero(self._actions == action)
        if matches.size == 0:
            return None
        return self._child_nodes.get(int(matches[0]))
