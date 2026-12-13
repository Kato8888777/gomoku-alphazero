"""經驗回放緩衝區（低記憶體壓縮儲存、即時 8 倍對稱增強與 .npz 持久化）。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class TrainingSample:
    """單一訓練樣本：(編碼後棋盤, MCTS 策略分佈 π, 終局勝負回饋 z)。

    `state` 可於儲存時壓縮為 uint8（因所有特徵平面皆為 0/1），大幅節省記憶體。
    """

    state: np.ndarray
    policy: np.ndarray
    value: float


def _random_d4_transform(
    state: np.ndarray,
    policy: np.ndarray,
    board_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """對單一樣本隨機套用 D4 對稱群（4 種旋轉 × 2 種翻轉 = 8 種等價盤面）。"""
    k = int(rng.integers(0, 4))
    do_flip = bool(rng.integers(0, 2))

    if k > 0:
        state = np.rot90(state, k=k, axes=(1, 2))
        policy_2d = np.rot90(policy.reshape(board_size, board_size), k=k)
    else:
        policy_2d = policy.reshape(board_size, board_size)

    if do_flip:
        state = np.flip(state, axis=2)
        policy_2d = np.fliplr(policy_2d)

    return np.ascontiguousarray(state, dtype=np.float32), np.ascontiguousarray(
        policy_2d.ravel(), dtype=np.float32
    )


class ReplayBuffer:
    """固定容量的環狀經驗回放緩衝區。"""

    def __init__(
        self,
        max_size: int = 200_000,
        board_size: int = 15,
        use_symmetry_augmentation: bool = True,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.max_size = max_size
        self.board_size = board_size
        self.use_symmetry_augmentation = use_symmetry_augmentation
        self.rng = rng or np.random.default_rng()
        self._buffer: deque[TrainingSample] = deque(maxlen=max_size)

    def __len__(self) -> int:
        return len(self._buffer)

    def extend(self, samples: list[TrainingSample]) -> None:
        """批次加入自我對弈樣本（將 0/1 棋盤特徵轉為 uint8 以節省 4 倍 RAM）。"""
        for s in samples:
            compact_state = np.ascontiguousarray(s.state, dtype=np.uint8)
            compact_policy = np.ascontiguousarray(s.policy, dtype=np.float32)
            self._buffer.append(
                TrainingSample(
                    state=compact_state,
                    policy=compact_policy,
                    value=float(s.value),
                )
            )

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """隨機抽樣一個 Mini-batch（支援抽樣時即時套用隨機 D4 對稱增強）。"""
        n = len(self._buffer)
        if n == 0:
            raise ValueError("ReplayBuffer 為空，無法抽樣")

        replace = batch_size > n
        indices = self.rng.choice(n, size=batch_size, replace=replace)

        first = self._buffer[int(indices[0])]
        c, h, w = first.state.shape
        action_size = first.policy.shape[0]

        states = np.empty((batch_size, c, h, w), dtype=np.float32)
        policies = np.empty((batch_size, action_size), dtype=np.float32)
        values = np.empty((batch_size,), dtype=np.float32)

        for i, idx in enumerate(indices):
            sample = self._buffer[int(idx)]
            s_arr = sample.state.astype(np.float32, copy=False)
            p_arr = sample.policy
            if self.use_symmetry_augmentation:
                s_arr, p_arr = _random_d4_transform(s_arr, p_arr, self.board_size, self.rng)
            states[i] = s_arr
            policies[i] = p_arr
            values[i] = sample.value

        return states, policies, values

    def save(self, path: str | Path) -> None:
        """以安全的 .npz 格式儲存 Replay Buffer，方便中斷後續訓。"""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if len(self._buffer) == 0:
            np.savez_compressed(
                out_path,
                states=np.empty((0,), dtype=np.uint8),
                policies=np.empty((0,), dtype=np.float32),
                values=np.empty((0,), dtype=np.float32),
            )
            return

        states = np.stack([s.state for s in self._buffer], axis=0)
        policies = np.stack([s.policy for s in self._buffer], axis=0)
        values = np.array([s.value for s in self._buffer], dtype=np.float32)
        np.savez_compressed(out_path, states=states, policies=policies, values=values)

    def load(self, path: str | Path) -> int:
        """從 .npz 載入既有 Replay Buffer，回傳載入的樣本數。"""
        in_path = Path(path)
        with np.load(in_path) as data:
            states = data["states"]
            policies = data["policies"]
            values = data["values"]

        self._buffer.clear()
        count = int(values.shape[0])
        # 若檔案樣本數大於 max_size，保留最新的 max_size 筆
        start = max(0, count - self.max_size)
        for i in range(start, count):
            self._buffer.append(
                TrainingSample(
                    state=np.ascontiguousarray(states[i], dtype=np.uint8),
                    policy=np.ascontiguousarray(policies[i], dtype=np.float32),
                    value=float(values[i]),
                )
            )
        return len(self._buffer)
