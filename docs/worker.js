/**
 * 瀏覽器端 AlphaZero 五子棋推論 Web Worker（ONNX Runtime Web：WebGPU 優先、自動降級 WASM）。
 * 所有神經網路與 MCTS 運算皆在背景執行緒完成，主介面完全不卡頓。
 */
/* global importScripts, ort, GomokuEngine */
"use strict";

const ORT_VERSION = "1.21.0";
const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

importScripts(`${ORT_CDN_BASE}ort.webgpu.min.js`);
importScripts("./engine.js");

const { BLACK, WHITE, EMPTY, coordLabel, GomokuBoard, encodeBoardInto, MCTS } = GomokuEngine;

let session = null;
let mcts = null;
let board = new GomokuBoard(15, 5, "freestyle");
let humanColor = BLACK;
let mctsRoot = null;
let currentSims = 160;
let historyPlanes = 4;
let inputChannels = 7;
let backendName = "wasm";
let openingBlackWinRate = 0.5;
let winRateHistory = [0.5];
let hintMoves = [];
let checkpointInfo = {
  name: "v2_best_gen50.onnx",
  model_tag: "V2 Gen #50",
  architecture: "12B×192C + 棋型特徵層",
  iteration: 510,
  generation: 50,
  device: "wasm",
  precision: "fp32",
};
let lastAiInfo = {
  black_win_rate: 0.5,
  opening_black_win_rate: 0.5,
  think_ms: 0.0,
  sims: currentSims,
  tactical_tag: "",
  top_moves: [],
};

async function predictBatch(statesFloat32, batchSize) {
  const inputTensor = new ort.Tensor("float32", statesFloat32, [
    batchSize,
    inputChannels,
    board.boardSize,
    board.boardSize,
  ]);
  const outputs = await session.run({ board: inputTensor });
  const logits = new Float32Array(outputs.policy_logits.data);
  const values = new Float32Array(outputs.value.data);
  if (typeof inputTensor.dispose === "function") inputTensor.dispose();
  if (typeof outputs.policy_logits.dispose === "function") outputs.policy_logits.dispose();
  if (typeof outputs.value.dispose === "function") outputs.value.dispose();
  return { logits, values };
}

async function evalRawBlackWinRate() {
  if (board.isTerminal) {
    if (board.winner === BLACK) return 1.0;
    if (board.winner === WHITE) return 0.0;
    return 0.5;
  }
  const buf = new Float32Array(inputChannels * board.actionSize);
  encodeBoardInto(board, buf, 0, historyPlanes);
  const { values } = await predictBatch(buf, 1);
  const rawV = values[0];
  const qBlack = board.currentPlayer === BLACK ? rawV : -rawV;
  return Math.max(0.0, Math.min(1.0, (qBlack + 1.0) * 0.5));
}

function buildSnapshot() {
  const size = board.boardSize;
  const moves = board.moveHistory.map((act, idx) => {
    const [r, c] = board.actionToCoord(act);
    return {
      ply: idx + 1,
      row: r,
      col: c,
      coord: coordLabel(r, c, size),
      player: idx % 2 === 0 ? BLACK : WHITE,
    };
  });
  let lastMove = null;
  if (board.lastMove >= 0) {
    const [lr, lc] = board.actionToCoord(board.lastMove);
    lastMove = { row: lr, col: lc, coord: coordLabel(lr, lc, size) };
  }
  return {
    board_size: size,
    grid: board.grid2D(),
    moves,
    move_count: moves.length,
    last_move: lastMove,
    current_player: board.currentPlayer,
    human_color: humanColor,
    is_terminal: board.isTerminal,
    winner: board.winner !== null ? board.winner : 0,
    winning_line: board.findWinningLine(),
    sims: currentSims,
    ai_info: lastAiInfo,
    hint_moves: hintMoves,
    checkpoint: checkpointInfo,
  };
}

async function playAiTurn() {
  if (board.isTerminal) return;
  const mover = board.currentPlayer;
  const t0 = performance.now();
  const { action, policy, root, decision } = await mcts.searchTactical(board, currentSims, mctsRoot);
  const thinkMs = performance.now() - t0;

  const topMoves = MCTS.extractTopMoves(policy, root, board.boardSize, 6);
  let blackWr = null;
  if (decision.forcedValue !== null) {
    const qBlack = mover === BLACK ? decision.forcedValue : -decision.forcedValue;
    blackWr = Math.max(0.0, Math.min(1.0, (qBlack + 1.0) * 0.5));
  } else if (root !== null) {
    blackWr = MCTS.computeBlackWinRate(root, mover, action);
  }

  const [r, c] = board.actionToCoord(action);
  board.play(action);
  mctsRoot = MCTS.advanceRoot(root, action);
  hintMoves = [];

  if (board.isTerminal) {
    if (board.winner === BLACK) blackWr = 1.0;
    else if (board.winner === WHITE) blackWr = 0.0;
    else blackWr = 0.5;
  } else if (blackWr === null) {
    blackWr = await evalRawBlackWinRate();
  }

  winRateHistory.push(blackWr);
  lastAiInfo = {
    black_win_rate: Math.round(blackWr * 10000) / 10000,
    opening_black_win_rate: Math.round(openingBlackWinRate * 10000) / 10000,
    think_ms: Math.round(thinkMs * 10) / 10,
    sims: decision.forcedAction >= 0 ? 0 : currentSims,
    tactical_tag: decision.tag || "",
    last_action: {
      row: r,
      col: c,
      coord: coordLabel(r, c, board.boardSize),
      player: mover,
    },
    top_moves: topMoves,
  };
}

async function fetchModelWithProgress(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`模型下載失敗（HTTP ${resp.status}）`);
  }
  const contentLength = Number(resp.headers.get("Content-Length") || 0);
  if (!resp.body || !contentLength) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    self.postMessage({ type: "progress", percent: 100, text: "模型下載完成，正在初始化推論引擎..." });
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const pct = Math.min(99, Math.round((received / contentLength) * 100));
    const mbDone = (received / (1024 * 1024)).toFixed(1);
    const mbTot = (contentLength / (1024 * 1024)).toFixed(1);
    self.postMessage({
      type: "progress",
      percent: pct,
      text: `正在下載模型權重 (${mbDone} / ${mbTot} MB)...`,
    });
  }
  const combined = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  self.postMessage({ type: "progress", percent: 100, text: "模型下載完成，正在初始化推論引擎..." });
  return combined;
}

async function initEngine() {
  // 1. 讀取模型中繼資訊
  let meta = {
    model_file: "v2_best_gen50.onnx",
    model_tag: "V2 Gen #50",
    architecture: "12B×192C + 棋型特徵層",
    generation: 50,
    iteration: 510,
    board_size: 15,
    win_length: 5,
    rule_variant: "freestyle",
    history_planes: 4,
    input_channels: 7,
    c_puct: 1.5,
  };
  try {
    const metaResp = await fetch("./model/meta.json");
    if (metaResp.ok) {
      meta = Object.assign(meta, await metaResp.json());
    }
  } catch (_) {}

  historyPlanes = meta.history_planes || 4;
  inputChannels = meta.input_channels || 7;
  board = new GomokuBoard(meta.board_size || 15, meta.win_length || 5, meta.rule_variant || "freestyle");

  // 2. 設定 ONNX Runtime Web（GitHub Pages 無 SharedArrayBuffer，預設單執行緒 WASM 確保 100% 相容）
  ort.env.wasm.wasmPaths = ORT_CDN_BASE;
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

  // 3. 下載單一 ONNX 模型檔
  const modelBytes = await fetchModelWithProgress(`./model/${meta.model_file}`);

  // 4. 優先嘗試 WebGPU，若瀏覽器不支援則無縫退回 WASM CPU
  let created = false;
  if (typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        self.postMessage({ type: "progress", percent: 100, text: "偵測到 WebGPU，正在編譯 GPU 著色器..." });
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        backendName = "webgpu";
        currentSims = 400;
        created = true;
      }
    } catch (err) {
      console.warn("[Gomoku Worker] WebGPU 初始化失敗，自動退回 WASM CPU：", err);
      created = false;
    }
  }

  if (!created) {
    self.postMessage({ type: "progress", percent: 100, text: "正在初始化 WASM CPU 推論引擎..." });
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    backendName = "wasm";
    currentSims = 120;
  }

  mcts = new MCTS(predictBatch, {
    cPuct: meta.c_puct || 1.5,
    virtualLoss: 1.0,
    historyPlanes,
    batchSize: backendName === "webgpu" ? 8 : 4,
  });

  checkpointInfo = {
    name: meta.model_file,
    model_tag: meta.model_tag || `Best Gen #${meta.generation}`,
    architecture: meta.architecture || "",
    iteration: meta.iteration,
    generation: meta.generation,
    device: backendName === "webgpu" ? "WebGPU" : "WASM CPU",
    precision: "fp32",
  };

  // 5. 預熱推論並計算空盤開局先手基準
  openingBlackWinRate = await evalRawBlackWinRate();
  winRateHistory = [openingBlackWinRate];
  lastAiInfo = {
    black_win_rate: Math.round(openingBlackWinRate * 10000) / 10000,
    opening_black_win_rate: Math.round(openingBlackWinRate * 10000) / 10000,
    think_ms: 0.0,
    sims: currentSims,
    tactical_tag: "",
    top_moves: [],
  };

  return buildSnapshot();
}

self.onmessage = async (event) => {
  const { id, type, payload } = event.data || {};
  try {
    if (type === "init") {
      const state = await initEngine();
      self.postMessage({ id, ok: true, state });
      return;
    }

    if (!session) {
      throw new Error("模型尚未載入完成，請稍候。");
    }

    if (type === "set_config") {
      if (payload && payload.sims) {
        currentSims = Math.max(16, Math.min(1000, Number(payload.sims) | 0));
        lastAiInfo.sims = currentSims;
      }
      self.postMessage({ id, ok: true, state: buildSnapshot() });
      return;
    }

    if (type === "new_game") {
      if (payload && payload.sims) {
        currentSims = Math.max(16, Math.min(1000, Number(payload.sims) | 0));
      }
      board.reset();
      mctsRoot = null;
      hintMoves = [];
      humanColor = payload && String(payload.human_color).toLowerCase() === "white" ? WHITE : BLACK;
      winRateHistory = [openingBlackWinRate];
      lastAiInfo = {
        black_win_rate: Math.round(openingBlackWinRate * 10000) / 10000,
        opening_black_win_rate: Math.round(openingBlackWinRate * 10000) / 10000,
        think_ms: 0.0,
        sims: currentSims,
        tactical_tag: "",
        top_moves: [],
      };
      if (humanColor === WHITE) {
        await playAiTurn();
      }
      self.postMessage({ id, ok: true, state: buildSnapshot() });
      return;
    }

    if (type === "human_move") {
      if (payload && payload.sims) {
        currentSims = Math.max(16, Math.min(1000, Number(payload.sims) | 0));
      }
      if (board.isTerminal) {
        throw new Error("對局已結束，請開新局或悔棋。");
      }
      if (board.currentPlayer !== humanColor) {
        throw new Error("目前輪到 AI 思考，請稍候。");
      }
      const row = Number(payload.row) | 0;
      const col = Number(payload.col) | 0;
      if (row < 0 || row >= board.boardSize || col < 0 || col >= board.boardSize) {
        throw new Error("座標超出 15×15 棋盤範圍。");
      }
      const action = board.coordToAction(row, col);
      if (!board.play(action)) {
        throw new Error("該位置已有棋子，請選擇空位。");
      }
      mctsRoot = MCTS.advanceRoot(mctsRoot, action);
      hintMoves = [];

      if (board.isTerminal) {
        const termWr = board.winner === BLACK ? 1.0 : board.winner === WHITE ? 0.0 : 0.5;
        winRateHistory.push(termWr);
        lastAiInfo.black_win_rate = termWr;
        self.postMessage({ id, ok: true, state: buildSnapshot() });
        return;
      }

      winRateHistory.push(
        winRateHistory.length > 0 ? winRateHistory[winRateHistory.length - 1] : openingBlackWinRate
      );
      await playAiTurn();
      self.postMessage({ id, ok: true, state: buildSnapshot() });
      return;
    }

    if (type === "undo") {
      if (board.moveHistory.length === 0) {
        self.postMessage({ id, ok: true, state: buildSnapshot() });
        return;
      }
      if (humanColor === WHITE && board.moveHistory.length <= 1) {
        self.postMessage({ id, ok: true, state: buildSnapshot() });
        return;
      }
      board.undo();
      if (winRateHistory.length > 1) winRateHistory.pop();
      if (
        board.moveHistory.length > 0 &&
        board.currentPlayer !== humanColor &&
        !(humanColor === WHITE && board.moveHistory.length === 0)
      ) {
        board.undo();
        if (winRateHistory.length > 1) winRateHistory.pop();
      }
      mctsRoot = null;
      hintMoves = [];
      const restoredWr =
        winRateHistory.length > 0
          ? winRateHistory[winRateHistory.length - 1]
          : await evalRawBlackWinRate();
      lastAiInfo = {
        black_win_rate: Math.round(restoredWr * 10000) / 10000,
        opening_black_win_rate: Math.round(openingBlackWinRate * 10000) / 10000,
        think_ms: 0.0,
        sims: currentSims,
        tactical_tag: "",
        top_moves: [],
      };
      self.postMessage({ id, ok: true, state: buildSnapshot() });
      return;
    }

    if (type === "hint") {
      if (payload && payload.sims) {
        currentSims = Math.max(16, Math.min(1000, Number(payload.sims) | 0));
      }
      if (board.isTerminal || board.currentPlayer !== humanColor) {
        self.postMessage({ id, ok: true, state: buildSnapshot() });
        return;
      }
      const mover = board.currentPlayer;
      const t0 = performance.now();
      const { action: bestAct, policy, root, decision } = await mcts.searchTactical(
        board,
        currentSims,
        mctsRoot
      );
      const thinkMs = performance.now() - t0;
      mctsRoot = root;
      hintMoves = MCTS.extractTopMoves(policy, root, board.boardSize, 3);
      let hintWr = null;
      if (decision.forcedValue !== null) {
        const qBlack = mover === BLACK ? decision.forcedValue : -decision.forcedValue;
        hintWr = Math.max(0.0, Math.min(1.0, (qBlack + 1.0) * 0.5));
      } else if (root !== null) {
        hintWr = MCTS.computeBlackWinRate(root, mover, bestAct);
      } else {
        hintWr = await evalRawBlackWinRate();
      }
      if (winRateHistory.length > 0) winRateHistory[winRateHistory.length - 1] = hintWr;
      lastAiInfo.black_win_rate = Math.round(hintWr * 10000) / 10000;
      lastAiInfo.opening_black_win_rate = Math.round(openingBlackWinRate * 10000) / 10000;
      lastAiInfo.think_ms = Math.round(thinkMs * 10) / 10;
      lastAiInfo.sims = decision.forcedAction >= 0 ? 0 : currentSims;
      lastAiInfo.tactical_tag = decision.tag || "";
      self.postMessage({ id, ok: true, state: buildSnapshot() });
      return;
    }

    throw new Error(`未知指令：${type}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err && err.message ? err.message : String(err),
    });
  }
};
