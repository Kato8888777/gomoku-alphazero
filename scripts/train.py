"""AlphaZero 15x15 五子棋持續強化學習主程式（含過擬合監控、客觀棋力評測與自動存檔）。

範例用法：
    # 持續訓練直到按 Ctrl+C 或建立 checkpoints/STOP 檔案
    uv run python scripts/train.py --iterations 0 --no-web

    # 帶極簡網頁進度條的持續訓練
    uv run python scripts/train.py --iterations 0 --open-browser
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from gomoku.config import AppConfig, load_config
from gomoku.eval.benchmark import evaluate_model_strength
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet
from gomoku.training.arena import Arena
from gomoku.training.replay_buffer import ReplayBuffer
from gomoku.training.self_play import SelfPlayWorker
from gomoku.training.trainer import Trainer
from gomoku.ui.monitor import TrainingMonitor
from gomoku.ui.web.server import WebDashboardServer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 15x15 Gomoku AlphaZero model")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--resume", type=Path, default=None, help="續訓用 Checkpoint 路徑")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="網頁監控綁定位址")
    parser.add_argument("--port", type=int, default=8765, help="網頁監控連接埠")
    parser.add_argument("--no-web", action="store_true", help="關閉即時網頁監控介面")
    parser.add_argument("--open-browser", action="store_true", help="啟動後自動開啟瀏覽器")
    parser.add_argument(
        "--no-progress", action="store_true", help="關閉 tqdm 動態進度條（適合背景日誌）"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="總迭代次數（設為 0 表示持續無限訓練直到手動停止）",
    )
    parser.add_argument("--games", type=int, default=None, help="覆寫每輪自我對弈局數")
    parser.add_argument("--parallel", type=int, default=None, help="覆寫並行對弈局數")
    parser.add_argument("--sims", type=int, default=None, help="覆寫完整 MCTS 模擬次數")
    parser.add_argument("--fast-sims", type=int, default=None, help="覆寫 Playout Cap 快速模擬數")
    parser.add_argument("--eval-interval", type=int, default=None, help="覆寫 Arena 評測間隔")
    parser.add_argument("--eval-games", type=int, default=None, help="覆寫 Arena 評測局數")
    parser.add_argument(
        "--bench-interval", type=int, default=5, help="每 N 輪執行外部戰術與啟發式棋力評測"
    )
    parser.add_argument("--bench-sims", type=int, default=160, help="外部棋力評測用 MCTS 模擬數")
    parser.add_argument(
        "--strict-gating",
        action="store_true",
        help="僅用 Best Model 自我對弈（預設採用 AlphaZero 2018 連續最新權重自我對弈以加速進化）",
    )
    parser.add_argument(
        "--stop-at-iter",
        type=int,
        default=0,
        help="持續模式下的精準停機迭代上限（例如 625 代表累計 80,000 局後自動存檔並優雅停機）",
    )
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _append_jsonl(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_training(config: AppConfig, args: argparse.Namespace) -> None:
    _seed_everything(config.project.seed)

    continuous_mode = config.training.total_iterations <= 0
    ckpt_dir = Path(config.project.checkpoint_dir)
    data_dir = Path(config.project.data_dir)
    log_dir = Path(config.project.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = log_dir / "training_metrics.jsonl"
    stop_file = ckpt_dir / "STOP"

    best_model = PolicyValueNet.from_config(config.game, config.model)
    candidate_model = copy.deepcopy(best_model)

    monitor = TrainingMonitor(config)
    dashboard: WebDashboardServer | None = None
    if not args.no_web:
        dashboard = WebDashboardServer(monitor, host=args.host, port=args.port)
        url = dashboard.start()
        monitor.log("success", f"即時進度監控網頁已啟動：{url}")
        print(f"即時進度監控網頁：{url}", flush=True)
        if args.open_browser:
            webbrowser.open(url)

    show_pbar = not args.no_progress
    trainer = Trainer(
        config,
        candidate_model,
        monitor=monitor,
        show_progress=show_pbar,
        continuous_mode=continuous_mode,
    )
    replay_buffer = ReplayBuffer(
        max_size=config.training.replay_buffer_size,
        board_size=config.game.board_size,
        use_symmetry_augmentation=config.self_play.use_symmetry_augmentation,
    )

    start_iter = 0
    if args.resume is not None and args.resume.exists():
        start_iter = trainer.load_checkpoint(args.resume)
        best_model.load_state_dict(copy.deepcopy(candidate_model.state_dict()))
        monitor.set_best_generation(trainer.best_generation)
        msg = f"已載入續訓權重 {args.resume}（Iter {start_iter}, Gen #{trainer.best_generation}）"
        monitor.log("info", msg)
        print(msg, flush=True)

    buffer_path = data_dir / "replay_buffer.npz"
    if args.resume is not None and buffer_path.exists():
        loaded = replay_buffer.load(buffer_path)
        monitor.update_buffer(loaded)
        print(f"已載入既有 Replay Buffer（{loaded:,} 筆樣本）", flush=True)

    best_ckpt = ckpt_dir / "best.pt"
    if not best_ckpt.exists():
        trainer.save_checkpoint(best_ckpt, iteration=start_iter)

    arena = Arena(config, monitor=monitor, show_progress=show_pbar)
    replay_ratio = 4.0
    total_games_cum = start_iter * config.self_play.games_per_iteration if start_iter > 0 else 0
    run_t0 = time.perf_counter()

    # 若為全新啟動，先測一次 Iter 0 基準棋力記錄進 metrics_jsonl
    if start_iter == 0 and args.bench_interval > 0:
        init_eng = BatchedInferenceEngine(
            best_model, device=config.training.device, precision=config.training.precision
        )
        b0 = evaluate_model_strength(
            init_eng,
            history_planes=config.game.history_planes,
            puzzle_sims=args.bench_sims,
            match_sims=args.bench_sims,
            random_games=6,
            heuristic_games=6,
        )
        b0_msg = (
            f"[Iter 0 基準] 戰術題庫 Policy={b0.policy_puzzle_hits}/{b0.total_puzzles}, "
            f"MCTS={b0.mcts_puzzle_hits}/{b0.total_puzzles} | "
            f"vs Random={b0.vs_random_win_rate:.0%} | vs Heuristic={b0.vs_heuristic_win_rate:.0%}"
        )
        monitor.log("info", b0_msg)
        print(b0_msg, flush=True)
        _append_jsonl(
            metrics_jsonl,
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "iteration": 0,
                "total_games": 0,
                "benchmark": {
                    "policy_puzzles": b0.policy_puzzle_hits,
                    "mcts_puzzles": b0.mcts_puzzle_hits,
                    "total_puzzles": b0.total_puzzles,
                    "puzzle_details": b0.puzzle_details,
                    "vs_random_wr": round(b0.vs_random_win_rate, 4),
                    "vs_heuristic_wr": round(b0.vs_heuristic_win_rate, 4),
                    "vs_heuristic_record": (
                        f"{b0.vs_heuristic_wins}W-{b0.vs_heuristic_losses}L-"
                        f"{b0.vs_heuristic_draws}D"
                    ),
                },
            },
        )

    iteration = start_iter
    try:
        while True:
            iteration += 1
            if not continuous_mode and iteration > config.training.total_iterations:
                break
            if args.stop_at_iter > 0 and iteration > args.stop_at_iter:
                print(
                    f"\n已達成設定上限 Iter {args.stop_at_iter}（累計 {total_games_cum:,} 局），"
                    "正在儲存 Replay Buffer 並安全結束訓練。",
                    flush=True,
                )
                if len(replay_buffer) > 0:
                    replay_buffer.save(buffer_path)
                break
            if stop_file.exists():
                print(f"\n偵測到停止標記檔 {stop_file}，準備安全結束訓練。", flush=True)
                break

            iter_label = (
                f"Iter {iteration} (持續模式)"
                if continuous_mode
                else f"Iter {iteration}/{config.training.total_iterations} "
                f"({100.0 * (iteration - 1) / max(1, config.training.total_iterations):.1f}%)"
            )
            print(
                f"\n=== {iter_label} | 累計 {total_games_cum:,} 局 | "
                f"Best Gen #{trainer.best_generation} ===",
                flush=True,
            )

            # 1. Self-Play
            monitor.set_phase("self_play", iteration=iteration)
            sp_model = best_model if args.strict_gating else candidate_model
            sp_engine = BatchedInferenceEngine(
                sp_model,
                device=config.training.device,
                precision=config.training.precision,
            )
            sp_worker = SelfPlayWorker(
                config, sp_engine, monitor=monitor, show_progress=show_pbar
            )
            new_samples, sp_stats = sp_worker.generate_games(iteration=iteration)
            total_games_cum += sp_stats.games_played

            # 2. 過擬合防禦：在把新樣本加入 Buffer 前，先量測模型對這批「全新未見對局」的泛化 Loss
            val_metrics = trainer.evaluate_samples(new_samples)

            replay_buffer.extend(new_samples)
            monitor.update_buffer(len(replay_buffer))
            monitor.record_self_play_iteration(
                iteration=iteration,
                avg_length=sp_stats.avg_game_length,
                black_wins=sp_stats.black_wins,
                white_wins=sp_stats.white_wins,
                draws=sp_stats.draws,
                positions_per_sec=sp_stats.positions_per_second,
            )

            sp_msg = (
                f"[Iter {iteration}] Self-Play: {sp_stats.games_played} 局 "
                f"(B={sp_stats.black_wins}/W={sp_stats.white_wins}/D={sp_stats.draws}) | "
                f"+{sp_stats.total_samples:,} 樣本 | 均長 {sp_stats.avg_game_length:.1f} 手 | "
                f"{sp_stats.positions_per_second:,.0f} pos/s ({sp_stats.elapsed_seconds:.1f}s) | "
                f"Buffer={len(replay_buffer):,}"
            )
            monitor.log("info", sp_msg)
            print(sp_msg, flush=True)

            iter_record: dict[str, object] = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "elapsed_s": round(time.perf_counter() - run_t0, 1),
                "iteration": iteration,
                "total_games": total_games_cum,
                "buffer_size": len(replay_buffer),
                "self_play": {
                    "games": sp_stats.games_played,
                    "samples": sp_stats.total_samples,
                    "avg_len": round(sp_stats.avg_game_length, 1),
                    "black_wins": sp_stats.black_wins,
                    "white_wins": sp_stats.white_wins,
                    "draws": sp_stats.draws,
                    "pos_per_sec": round(sp_stats.positions_per_second, 1),
                    "elapsed_s": round(sp_stats.elapsed_seconds, 1),
                },
                "val": {
                    "total_loss": round(val_metrics.total_loss, 4),
                    "policy_loss": round(val_metrics.policy_loss, 4),
                    "value_loss": round(val_metrics.value_loss, 4),
                    "policy_entropy": round(val_metrics.policy_entropy, 4),
                },
            }

            # 3. Training（依新增樣本數動態調整更新步數防過擬合）
            if len(replay_buffer) < config.training.min_buffer_size:
                skip_msg = (
                    f"[Iter {iteration}] Buffer ({len(replay_buffer):,}) 未達門檻 "
                    f"{config.training.min_buffer_size:,}，先跳過訓練。"
                )
                monitor.log("warn", skip_msg)
                print(skip_msg, flush=True)
                _append_jsonl(metrics_jsonl, iter_record)
                continue

            monitor.set_phase("training", iteration=iteration)
            metrics = trainer.train_iteration(
                replay_buffer,
                iteration=iteration,
                new_samples_count=len(new_samples),
                replay_ratio=replay_ratio,
            )
            monitor.record_training_iteration(
                iteration=iteration,
                total_loss=metrics.total_loss,
                policy_loss=metrics.policy_loss,
                value_loss=metrics.value_loss,
                learning_rate=metrics.learning_rate,
            )

            val_gap = val_metrics.value_loss - metrics.value_loss
            pol_gap = val_metrics.policy_loss - metrics.policy_loss
            black_rate = sp_stats.black_wins / max(1, sp_stats.games_played)
            overfit_status = "OK"
            if val_gap > 0.22:
                overfit_status = "OVERFIT_GUARD"
                replay_ratio = max(1.5, replay_ratio * 0.75)
            elif abs(black_rate - 0.5) > 0.38:
                overfit_status = "BW_IMBALANCE_WARN"
            elif val_gap < 0.08 and replay_ratio < 4.0:
                replay_ratio = min(4.0, replay_ratio + 0.25)

            tr_msg = (
                f"[Iter {iteration}] Train ({metrics.steps} steps, rr={replay_ratio:.2f}, "
                f"lr={metrics.learning_rate:.1e}): "
                f"Train[Tot={metrics.total_loss:.4f} P={metrics.policy_loss:.4f} "
                f"V={metrics.value_loss:.4f}] | "
                f"UnseenVal[P={val_metrics.policy_loss:.4f} V={val_metrics.value_loss:.4f} "
                f"Ent={val_metrics.policy_entropy:.2f}] | "
                f"V-Gap={val_gap:+.3f} [{overfit_status}]"
            )
            monitor.log("warn" if overfit_status != "OK" else "info", tr_msg)
            print(tr_msg, flush=True)

            iter_record["train"] = {
                "steps": metrics.steps,
                "replay_ratio": round(replay_ratio, 2),
                "lr": metrics.learning_rate,
                "total_loss": round(metrics.total_loss, 4),
                "policy_loss": round(metrics.policy_loss, 4),
                "value_loss": round(metrics.value_loss, 4),
                "val_value_gap": round(val_gap, 4),
                "val_policy_gap": round(pol_gap, 4),
                "overfit_status": overfit_status,
            }

            latest_ckpt = ckpt_dir / "latest.pt"
            trainer.save_checkpoint(latest_ckpt, iteration=iteration)

            # 4. Arena 評測與模型晉升／防崩潰回滾
            if iteration % config.arena.eval_interval == 0:
                monitor.set_phase("arena", iteration=iteration)
                res = arena.evaluate(
                    candidate_model=candidate_model,
                    best_model=best_model,
                    iteration=iteration,
                )
                promoted = res.candidate_win_rate >= config.arena.win_rate_threshold
                monitor.record_arena_result(
                    iteration=iteration,
                    candidate_wins=res.candidate_wins,
                    best_wins=res.best_wins,
                    draws=res.draws,
                    win_rate=res.candidate_win_rate,
                    promoted=promoted,
                )

                iter_record["arena"] = {
                    "cand_wins": res.candidate_wins,
                    "best_wins": res.best_wins,
                    "draws": res.draws,
                    "win_rate": round(res.candidate_win_rate, 4),
                    "promoted": promoted,
                }

                if promoted:
                    trainer.best_generation += 1
                    best_model.load_state_dict(copy.deepcopy(candidate_model.state_dict()))
                    trainer.save_checkpoint(best_ckpt, iteration=iteration)
                    trainer.save_checkpoint(
                        ckpt_dir / f"best_gen_{trainer.best_generation}.pt",
                        iteration=iteration,
                    )
                    monitor.set_best_generation(trainer.best_generation)
                    promo_msg = (
                        f"[Iter {iteration}] 晉升 Best Gen #{trainer.best_generation}！"
                        f"Arena 勝率 {res.candidate_win_rate:.1%} "
                        f"({res.candidate_wins}W-{res.best_wins}L-{res.draws}D)"
                    )
                    monitor.log("success", promo_msg)
                    print(promo_msg, flush=True)
                elif res.candidate_win_rate < 0.35 and trainer.best_generation > 0:
                    # 防止策略崩潰或嚴重過擬合退化：自動回滾至 Best Model 並降低學習率
                    candidate_model.load_state_dict(copy.deepcopy(best_model.state_dict()))
                    new_lr = max(config.training.min_learning_rate, trainer.current_lr * 0.7)
                    trainer.set_learning_rate(new_lr)
                    rb_msg = (
                        f"[Iter {iteration}] 偵測到棋力退化 ({res.candidate_win_rate:.1%} < 35%)，"
                        f"已自動回滾至 Best Gen #{trainer.best_generation} 並調降 LR={new_lr:.1e}"
                    )
                    monitor.log("warn", rb_msg)
                    print(rb_msg, flush=True)
                else:
                    stay_msg = (
                        f"[Iter {iteration}] Arena 勝率 {res.candidate_win_rate:.1%} "
                        f"({res.candidate_wins}W-{res.best_wins}L-{res.draws}D)，"
                        f"維持 Best Gen #{trainer.best_generation}"
                    )
                    monitor.log("info", stay_msg)
                    print(stay_msg, flush=True)

                replay_buffer.save(buffer_path)

            # 5. 外部客觀棋力評測（12 戰術題庫 + vs HeuristicBot）
            if args.bench_interval > 0 and iteration % args.bench_interval == 0:
                eval_eng = BatchedInferenceEngine(
                    best_model if trainer.best_generation > 0 else candidate_model,
                    device=config.training.device,
                    precision=config.training.precision,
                )
                bench = evaluate_model_strength(
                    eval_eng,
                    history_planes=config.game.history_planes,
                    puzzle_sims=args.bench_sims,
                    match_sims=args.bench_sims,
                    random_games=6,
                    heuristic_games=8,
                )
                b_msg = (
                    f"[Iter {iteration} 棋力檢驗] 戰術題庫 "
                    f"Policy={bench.policy_puzzle_hits}/{bench.total_puzzles}, "
                    f"MCTS={bench.mcts_puzzle_hits}/{bench.total_puzzles} {bench.puzzle_details} | "
                    f"vs Random={bench.vs_random_win_rate:.0%} | "
                    f"vs Heuristic={bench.vs_heuristic_win_rate:.0%} "
                    f"({bench.vs_heuristic_wins}W-{bench.vs_heuristic_losses}L-"
                    f"{bench.vs_heuristic_draws}D)"
                )
                monitor.log("success", b_msg)
                print(b_msg, flush=True)
                iter_record["benchmark"] = {
                    "policy_puzzles": bench.policy_puzzle_hits,
                    "mcts_puzzles": bench.mcts_puzzle_hits,
                    "total_puzzles": bench.total_puzzles,
                    "puzzle_details": bench.puzzle_details,
                    "vs_random_wr": round(bench.vs_random_win_rate, 4),
                    "vs_heuristic_wr": round(bench.vs_heuristic_win_rate, 4),
                    "vs_heuristic_record": (
                        f"{bench.vs_heuristic_wins}W-{bench.vs_heuristic_losses}L-"
                        f"{bench.vs_heuristic_draws}D"
                    ),
                }

            _append_jsonl(metrics_jsonl, iter_record)

        monitor.set_phase("completed", iteration=iteration - 1)
        monitor.log("success", "訓練已完成！")
        print("\n所有設定輪數已完成！", flush=True)
    except KeyboardInterrupt:
        monitor.log("warn", "收到中斷訊號，正在儲存最新 Checkpoint 與 Replay Buffer...")
        trainer.save_checkpoint(ckpt_dir / "interrupted.pt", iteration=iteration)
        if len(replay_buffer) > 0:
            replay_buffer.save(buffer_path)
        print("\n已安全儲存中斷點權重至 checkpoints/interrupted.pt。", flush=True)
    finally:
        trainer.close()
        if dashboard is not None:
            dashboard.stop()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    if args.iterations is not None:
        config.training.total_iterations = args.iterations
    if args.games is not None:
        config.self_play.games_per_iteration = args.games
    if args.parallel is not None:
        config.self_play.num_parallel_games = args.parallel
    if args.sims is not None:
        config.mcts.num_simulations = args.sims
    if args.fast_sims is not None:
        config.self_play.fast_simulations = args.fast_sims
    if args.eval_interval is not None:
        config.arena.eval_interval = args.eval_interval
    if args.eval_games is not None:
        config.arena.num_eval_games = args.eval_games

    run_training(config, args)


if __name__ == "__main__":
    main()
