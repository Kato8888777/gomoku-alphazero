"""從 logs/training_metrics.jsonl 印出精簡里程碑摘要（供定期巡檢與報告更新）。"""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    path = Path("logs/training_metrics.jsonl")
    if not path.exists():
        print("找不到 logs/training_metrics.jsonl")
        return

    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    print(f"總紀錄筆數：{len(rows)}（最新 Iter {rows[-1]['iteration']}）")
    for d in rows:
        it = d["iteration"]
        if it % 5 == 0 or it >= rows[-1]["iteration"] - 2:
            b = d.get("benchmark", {})
            a = d.get("arena", {})
            sp = d.get("self_play", {})
            tr = d.get("train", {})
            vl = d.get("val", {})
            bw = f"{sp.get('black_wins', 0)}:{sp.get('white_wins', 0)}" if sp else "-"
            ar = f"{a['win_rate']:.0%}{'*' if a.get('promoted') else ''}" if a else "-"
            pz = f"{b['policy_puzzles']}/{b['mcts_puzzles']}" if b else "-"
            det = b.get("puzzle_details", "")
            hr = b.get("vs_heuristic_record", "-")
            print(
                f"Iter {it:3d} | g={d.get('total_games', 0):5d} | BW={bw:6s} | "
                f"len={sp.get('avg_len', 0):4.1f} | buf={d.get('buffer_size', 0):5d} | "
                f"TrP={tr.get('policy_loss', 0):.3f} TrV={tr.get('value_loss', 0):.3f} | "
                f"ValP={vl.get('policy_loss', 0):.3f} ValV={vl.get('value_loss', 0):.3f} "
                f"Ent={vl.get('policy_entropy', 0):.2f} VGap={tr.get('val_value_gap', 0):+.3f} "
                f"[{tr.get('overfit_status', '-')}] | Ar={ar:5s} | Pz={pz:5s} {det} | Heur={hr}"
            )


if __name__ == "__main__":
    main()
