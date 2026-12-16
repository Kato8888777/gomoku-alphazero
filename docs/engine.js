/**
 * 15x15 五子棋規則引擎、特徵編碼與高速 MCTS（與 Python 版位元級一致）。
 * 相容 Web Worker (importScripts)、瀏覽器與 Node.js。
 */
(function (rootScope) {
  "use strict";

  const EMPTY = 0;
  const BLACK = 1;
  const WHITE = -1;
  const COL_LABELS = "ABCDEFGHIJKLMNO";
  const DIRECTIONS = [
    [0, 1],
    [1, 0],
    [1, 1],
    [1, -1],
  ];

  function coordLabel(row, col, boardSize = 15) {
    return `${COL_LABELS[col]}${boardSize - row}`;
  }

  class GomokuBoard {
    constructor(boardSize = 15, winLength = 5, ruleVariant = "freestyle") {
      this.boardSize = boardSize;
      this.winLength = winLength;
      this.ruleVariant = ruleVariant;
      this.actionSize = boardSize * boardSize;
      this.cells = new Int8Array(this.actionSize);
      this.currentPlayer = BLACK;
      this.lastMove = -1;
      this.moveHistory = [];
      this.winner = null; // null: 未終局, 0: 和局, 1: 黑勝, -1: 白勝
      this.isTerminal = false;
    }

    reset() {
      this.cells.fill(0);
      this.currentPlayer = BLACK;
      this.lastMove = -1;
      this.moveHistory.length = 0;
      this.winner = null;
      this.isTerminal = false;
    }

    clone() {
      const b = new GomokuBoard(this.boardSize, this.winLength, this.ruleVariant);
      b.cells.set(this.cells);
      b.currentPlayer = this.currentPlayer;
      b.lastMove = this.lastMove;
      b.moveHistory = this.moveHistory.slice();
      b.winner = this.winner;
      b.isTerminal = this.isTerminal;
      return b;
    }

    coordToAction(row, col) {
      return row * this.boardSize + col;
    }

    actionToCoord(action) {
      const r = (action / this.boardSize) | 0;
      const c = action % this.boardSize;
      return [r, c];
    }

    activeMovesMask(radius = 2) {
      const mask = new Uint8Array(this.actionSize);
      if (this.isTerminal) return mask;
      const size = this.boardSize;
      if (size < 9 || radius <= 0) {
        for (let i = 0; i < this.actionSize; i++) {
          mask[i] = this.cells[i] === 0 ? 1 : 0;
        }
        return mask;
      }
      if (this.moveHistory.length === 0) {
        const c = size >> 1;
        const span = Math.min(3, c);
        for (let r = c - span; r <= c + span; r++) {
          const rowOff = r * size;
          for (let col = c - span; col <= c + span; col++) {
            mask[rowOff + col] = 1;
          }
        }
        return mask;
      }

      let anyActive = false;
      for (let i = 0; i < this.moveHistory.length; i++) {
        const act = this.moveHistory[i];
        const r = (act / size) | 0;
        const c = act % size;
        const r0 = r < radius ? 0 : r - radius;
        const r1 = r + radius + 1 > size ? size : r + radius + 1;
        const c0 = c < radius ? 0 : c - radius;
        const c1 = c + radius + 1 > size ? size : c + radius + 1;
        for (let rr = r0; rr < r1; rr++) {
          const off = rr * size;
          for (let cc = c0; cc < c1; cc++) {
            const idx = off + cc;
            if (this.cells[idx] === 0 && mask[idx] === 0) {
              mask[idx] = 1;
              anyActive = true;
            }
          }
        }
      }
      if (!anyActive) {
        for (let i = 0; i < this.actionSize; i++) {
          mask[i] = this.cells[i] === 0 ? 1 : 0;
        }
      }
      return mask;
    }

    play(action) {
      if (this.isTerminal) return false;
      if (action < 0 || action >= this.actionSize) return false;
      if (this.cells[action] !== 0) return false;

      const row = (action / this.boardSize) | 0;
      const col = action % this.boardSize;
      const player = this.currentPlayer;
      this.cells[action] = player;
      this.lastMove = action;
      this.moveHistory.push(action);

      if (this.checkWin(row, col, player)) {
        this.winner = player;
        this.isTerminal = true;
      } else if (this.moveHistory.length >= this.actionSize) {
        this.winner = EMPTY;
        this.isTerminal = true;
      }

      this.currentPlayer = player === BLACK ? WHITE : BLACK;
      return true;
    }

    undo() {
      if (this.moveHistory.length === 0) {
        throw new Error("無法對空棋盤執行 undo");
      }
      const action = this.moveHistory.pop();
      this.cells[action] = 0;
      this.lastMove =
        this.moveHistory.length > 0 ? this.moveHistory[this.moveHistory.length - 1] : -1;
      this.winner = null;
      this.isTerminal = false;
      this.currentPlayer = this.currentPlayer === BLACK ? WHITE : BLACK;
      return action;
    }

    checkWin(row, col, player) {
      const size = this.boardSize;
      const winLen = this.winLength;
      const cells = this.cells;
      const freestyle = this.ruleVariant === "freestyle";

      for (let d = 0; d < 4; d++) {
        const dr = DIRECTIONS[d][0];
        const dc = DIRECTIONS[d][1];
        let count = 1;

        let r = row + dr;
        let c = col + dc;
        while (r >= 0 && r < size && c >= 0 && c < size && cells[r * size + c] === player) {
          count++;
          r += dr;
          c += dc;
        }

        r = row - dr;
        c = col - dc;
        while (r >= 0 && r < size && c >= 0 && c < size && cells[r * size + c] === player) {
          count++;
          r -= dr;
          c -= dc;
        }

        if (freestyle) {
          if (count >= winLen) return true;
        } else if (count === winLen) {
          return true;
        }
      }
      return false;
    }

    findWinningLine() {
      if (!this.isTerminal || this.winner === null || this.winner === EMPTY || this.lastMove < 0) {
        return [];
      }
      const size = this.boardSize;
      const lastR = (this.lastMove / size) | 0;
      const lastC = this.lastMove % size;
      const target = this.winner;
      const freestyle = this.ruleVariant === "freestyle";

      for (let d = 0; d < 4; d++) {
        const dr = DIRECTIONS[d][0];
        const dc = DIRECTIONS[d][1];
        const coords = [[lastR, lastC]];
        for (const sign of [1, -1]) {
          let r = lastR + sign * dr;
          let c = lastC + sign * dc;
          while (r >= 0 && r < size && c >= 0 && c < size && this.cells[r * size + c] === target) {
            coords.push([r, c]);
            r += sign * dr;
            c += sign * dc;
          }
        }
        const ok = freestyle ? coords.length >= this.winLength : coords.length === this.winLength;
        if (ok) {
          coords.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
          return coords;
        }
      }
      return [];
    }

    outcomeFor(player) {
      if (!this.isTerminal) return null;
      if (this.winner === EMPTY || this.winner === null) return 0.0;
      return this.winner === player ? 1.0 : -1.0;
    }

    grid2D() {
      const size = this.boardSize;
      const out = [];
      for (let r = 0; r < size; r++) {
        const row = [];
        const off = r * size;
        for (let c = 0; c < size; c++) {
          row.push(this.cells[off + c]);
        }
        out.push(row);
      }
      return out;
    }
  }

  function encodeBoardInto(board, outFloat32, offsetFloats, historyPlanes = 4) {
    const size = board.boardSize;
    const planeSize = size * size;
    const numChannels = 2 + historyPlanes + 1;
    outFloat32.fill(0, offsetFloats, offsetFloats + numChannels * planeSize);

    const current = board.currentPlayer;
    const opponent = -current;
    const cells = board.cells;
    const p0 = offsetFloats;
    const p1 = offsetFloats + planeSize;

    for (let i = 0; i < planeSize; i++) {
      const v = cells[i];
      if (v === current) outFloat32[p0 + i] = 1.0;
      else if (v === opponent) outFloat32[p1 + i] = 1.0;
    }

    if (historyPlanes > 0 && board.moveHistory.length > 0) {
      const histLen = board.moveHistory.length;
      const count = Math.min(historyPlanes, histLen);
      for (let k = 0; k < count; k++) {
        const act = board.moveHistory[histLen - 1 - k];
        outFloat32[offsetFloats + (2 + k) * planeSize + act] = 1.0;
      }
    }

    if (current === BLACK) {
      const lastPlane = offsetFloats + (numChannels - 1) * planeSize;
      outFloat32.fill(1.0, lastPlane, lastPlane + planeSize);
    }
  }

  function maskedSoftmax(logits, logitsOffset, legalMask, actionSize) {
    let maxLogit = -Infinity;
    let legalCount = 0;
    for (let i = 0; i < actionSize; i++) {
      if (legalMask[i]) {
        legalCount++;
        const v = logits[logitsOffset + i];
        if (v > maxLogit) maxLogit = v;
      }
    }
    const legalActions = new Int16Array(legalCount);
    const legalPriors = new Float32Array(legalCount);
    if (legalCount === 0) return { legalActions, legalPriors };

    let sumExp = 0.0;
    let k = 0;
    for (let i = 0; i < actionSize; i++) {
      if (legalMask[i]) {
        const e = Math.exp(logits[logitsOffset + i] - maxLogit);
        legalActions[k] = i;
        legalPriors[k] = e;
        sumExp += e;
        k++;
      }
    }
    if (sumExp > 0.0 && Number.isFinite(sumExp)) {
      const inv = 1.0 / sumExp;
      for (let i = 0; i < legalCount; i++) legalPriors[i] *= inv;
    } else {
      const inv = 1.0 / legalCount;
      for (let i = 0; i < legalCount; i++) legalPriors[i] = inv;
    }
    return { legalActions, legalPriors };
  }

  class MCTSNode {
    constructor(prior, parent = null, actionFromParent = -1, parentIdx = -1) {
      this.prior = prior;
      this.parent = parent;
      this.actionFromParent = actionFromParent;
      this.parentIdx = parentIdx;
      this.visitCount = 0;
      this.valueSum = 0.0;
      this.virtualLossCount = 0;

      this.actions = null;
      this.priors = null;
      this.visits = null;
      this.valueSums = null;
      this.vloss = null;
      this.childNodes = new Map();
    }

    get isExpanded() {
      return this.actions !== null && this.actions.length > 0;
    }

    get qValue() {
      return this.visitCount === 0 ? 0.0 : this.valueSum / this.visitCount;
    }

    expandArrays(legalActions, legalPriors) {
      if (this.actions !== null || legalActions.length === 0) return;
      const n = legalActions.length;
      this.actions = legalActions;
      this.priors = legalPriors;
      this.visits = new Int32Array(n);
      this.valueSums = new Float32Array(n);
      this.vloss = new Int32Array(n);
    }

    selectChild(cPuct, virtualLoss = 1.0, fpuReduction = 0.15) {
      const n = this.actions.length;
      const parentN = Math.max(1, this.visitCount + this.virtualLossCount);
      const uFactor = cPuct * Math.sqrt(parentN);
      const useVloss = virtualLoss > 0.0 && this.virtualLossCount > 0;

      let fpuVal = 0.0;
      if (this.parent !== null && this.visitCount > 0 && fpuReduction > 0.0) {
        let visitedPolicy = 0.0;
        for (let i = 0; i < n; i++) {
          const effN = useVloss ? this.visits[i] + this.vloss[i] : this.visits[i];
          if (effN > 0) visitedPolicy += this.priors[i];
        }
        fpuVal = -this.qValue - fpuReduction * Math.sqrt(Math.max(0.0, visitedPolicy));
      }

      let bestIdx = 0;
      let bestScore = -Infinity;
      for (let i = 0; i < n; i++) {
        const effN = useVloss ? this.visits[i] + this.vloss[i] : this.visits[i];
        const effQ =
          effN > 0
            ? (useVloss
                ? this.valueSums[i] - virtualLoss * this.vloss[i]
                : this.valueSums[i]) / effN
            : fpuVal;
        const score = effQ + (uFactor * this.priors[i]) / (1.0 + effN);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }

      const action = this.actions[bestIdx];
      let child = this.childNodes.get(bestIdx);
      if (!child) {
        child = new MCTSNode(this.priors[bestIdx], this, action, bestIdx);
        this.childNodes.set(bestIdx, child);
      }
      return { action, child };
    }

    applyVirtualLoss() {
      this.virtualLossCount++;
      if (this.parent !== null && this.parent.vloss !== null && this.parentIdx >= 0) {
        this.parent.vloss[this.parentIdx]++;
      }
    }

    revertVirtualLoss() {
      this.virtualLossCount--;
      if (this.parent !== null && this.parent.vloss !== null && this.parentIdx >= 0) {
        this.parent.vloss[this.parentIdx]--;
      }
    }

    recordVisit(value) {
      this.visitCount++;
      this.valueSum += value;
      if (this.parent !== null && this.parent.visits !== null && this.parentIdx >= 0) {
        this.parent.visits[this.parentIdx]++;
        this.parent.valueSums[this.parentIdx] += value;
      }
    }

    extractPolicy(actionSize) {
      const policy = new Float32Array(actionSize);
      if (!this.actions || !this.visits || !this.priors) return policy;
      let total = 0;
      for (let i = 0; i < this.visits.length; i++) total += this.visits[i];
      if (total > 0) {
        const inv = 1.0 / total;
        for (let i = 0; i < this.actions.length; i++) {
          policy[this.actions[i]] = this.visits[i] * inv;
        }
      } else {
        let s = 0.0;
        for (let i = 0; i < this.priors.length; i++) s += this.priors[i];
        if (s > 0.0) {
          const inv = 1.0 / s;
          for (let i = 0; i < this.actions.length; i++) {
            policy[this.actions[i]] = this.priors[i] * inv;
          }
        }
      }
      return policy;
    }

    getChildByAction(action) {
      if (!this.actions) return null;
      for (let i = 0; i < this.actions.length; i++) {
        if (this.actions[i] === action) {
          return this.childNodes.get(i) || null;
        }
      }
      return null;
    }
  }

  class MCTS {
    constructor(predictBatchFn, opts = {}) {
      this.predictBatchFn = predictBatchFn;
      this.cPuct = opts.cPuct ?? 1.5;
      this.virtualLoss = opts.virtualLoss ?? 1.0;
      this.historyPlanes = opts.historyPlanes ?? 4;
      this.batchSize = opts.batchSize ?? 8;
    }

    async search(board, numSimulations, root = null, allowedActions = null) {
      if (board.isTerminal) {
        throw new Error("無法對已終局的棋盤執行 MCTS 搜尋");
      }
      const numChannels = 2 + this.historyPlanes + 1;
      const stateSize = numChannels * board.actionSize;

      if (allowedActions && allowedActions.length > 0) {
        root = new MCTSNode(1.0);
        const mask = new Uint8Array(board.actionSize);
        let anyValid = false;
        for (let i = 0; i < allowedActions.length; i++) {
          const act = allowedActions[i];
          if (act >= 0 && act < board.actionSize && board.cells[act] === EMPTY) {
            mask[act] = 1;
            anyValid = true;
          }
        }
        const finalMask = anyValid ? mask : board.activeMovesMask(2);
        const singleState = new Float32Array(stateSize);
        encodeBoardInto(board, singleState, 0, this.historyPlanes);
        const { logits } = await this.predictBatchFn(singleState, 1);
        const { legalActions, legalPriors } = maskedSoftmax(logits, 0, finalMask, board.actionSize);
        root.expandArrays(legalActions, legalPriors);
      } else {
        if (root === null) {
          root = new MCTSNode(1.0);
        } else {
          root.parent = null;
          root.parentIdx = -1;
          root.actionFromParent = -1;
        }

        if (!root.isExpanded) {
          const singleState = new Float32Array(stateSize);
          encodeBoardInto(board, singleState, 0, this.historyPlanes);
          const mask = board.activeMovesMask(2);
          const { logits } = await this.predictBatchFn(singleState, 1);
          const { legalActions, legalPriors } = maskedSoftmax(logits, 0, mask, board.actionSize);
          root.expandArrays(legalActions, legalPriors);
        }
      }

      const workBoard = board.clone();
      let remaining = numSimulations;
      const batchLimit = Math.max(1, this.batchSize);
      const statesBuf = new Float32Array(batchLimit * stateSize);

      while (remaining > 0) {
        const batchN = Math.min(batchLimit, remaining);
        await this._runSimulationBatch(root, workBoard, batchN, statesBuf, stateSize);
        remaining -= batchN;
      }

      return { policy: root.extractPolicy(board.actionSize), root };
    }

    async searchTactical(board, numSimulations, root = null, opts = {}) {
      const vcfDepth = opts.vcfDepth ?? 16;
      const vcfNodes = opts.vcfNodes ?? 2500;
      const vcfTimeMs = opts.vcfTimeMs ?? 45.0;
      const decision = Tactics.analyzeTactics(board, vcfDepth, vcfNodes, vcfTimeMs);
      if (decision.forcedAction >= 0) {
        const policy = new Float32Array(board.actionSize);
        policy[decision.forcedAction] = 1.0;
        return {
          action: decision.forcedAction,
          policy,
          root: null,
          decision,
        };
      }

      const { policy, root: newRoot } = await this.search(
        board,
        numSimulations,
        root,
        decision.safeActions
      );

      const ordered = [];
      for (let i = 0; i < policy.length; i++) {
        if (policy[i] > 0) ordered.push(i);
      }
      if (ordered.length === 0) {
        return {
          action: MCTS.selectBestAction(policy),
          policy,
          root: newRoot,
          decision,
        };
      }
      ordered.sort((a, b) => policy[b] - policy[a]);

      let chosen = ordered[0];
      if (!decision.safeActions) {
        const res = Tactics.filterMctsBlunder(
          board,
          ordered,
          8,
          Math.min(12, vcfDepth),
          Math.min(600, vcfNodes)
        );
        chosen = res.action;
        if (res.avoided) {
          decision.tag = "避開對手殺招";
        }
      }
      return { action: chosen, policy, root: newRoot, decision };
    }

    async _runSimulationBatch(root, workBoard, batchN, statesBuf, stateSize) {
      const uniqueLeaves = [];
      const uniqueMasks = [];
      const leafToIdx = new Map();
      const pendingPaths = [];

      for (let s = 0; s < batchN; s++) {
        let node = root;
        const path = [node];
        let depth = 0;

        while (node.isExpanded && !workBoard.isTerminal) {
          const next = node.selectChild(this.cPuct, this.virtualLoss);
          workBoard.play(next.action);
          depth++;
          node = next.child;
          path.push(node);
        }

        for (let i = 0; i < path.length; i++) path[i].applyVirtualLoss();

        if (workBoard.isTerminal) {
          const termVal = workBoard.outcomeFor(workBoard.currentPlayer);
          pendingPaths.push({ path, leafIdx: -1, termVal });
        } else {
          let leafIdx = leafToIdx.get(node);
          if (leafIdx === undefined) {
            leafIdx = uniqueLeaves.length;
            leafToIdx.set(node, leafIdx);
            uniqueLeaves.push(node);
            encodeBoardInto(workBoard, statesBuf, leafIdx * stateSize, this.historyPlanes);
            uniqueMasks.push(workBoard.activeMovesMask(2));
          }
          pendingPaths.push({ path, leafIdx, termVal: null });
        }

        for (let d = 0; d < depth; d++) workBoard.undo();
      }

      let evalValues = null;
      const numUnique = uniqueLeaves.length;
      if (numUnique > 0) {
        const subStates =
          numUnique === this.batchSize
            ? statesBuf
            : statesBuf.subarray(0, numUnique * stateSize);
        const { logits, values } = await this.predictBatchFn(subStates, numUnique);
        evalValues = values;
        for (let idx = 0; idx < numUnique; idx++) {
          const leafNode = uniqueLeaves[idx];
          if (!leafNode.isExpanded) {
            const { legalActions, legalPriors } = maskedSoftmax(
              logits,
              idx * workBoard.actionSize,
              uniqueMasks[idx],
              workBoard.actionSize
            );
            leafNode.expandArrays(legalActions, legalPriors);
          }
        }
      }

      for (let i = 0; i < pendingPaths.length; i++) {
        const item = pendingPaths[i];
        for (let j = 0; j < item.path.length; j++) item.path[j].revertVirtualLoss();
        const leafVal = item.termVal !== null ? item.termVal : evalValues[item.leafIdx];
        MCTS.backpropagate(item.path, leafVal);
      }
    }

    static backpropagate(path, leafValue) {
      let val = -leafValue;
      for (let i = path.length - 1; i >= 0; i--) {
        path[i].recordVisit(val);
        val = -val;
      }
    }

    static selectBestAction(policy) {
      let bestVal = -1;
      for (let i = 0; i < policy.length; i++) {
        if (policy[i] > bestVal) bestVal = policy[i];
      }
      const tied = [];
      for (let i = 0; i < policy.length; i++) {
        if (Math.abs(policy[i] - bestVal) <= 1e-6) tied.push(i);
      }
      return tied[(Math.random() * tied.length) | 0];
    }

    static advanceRoot(root, action) {
      if (!root) return null;
      const next = root.getChildByAction(action);
      if (!next) return null;
      next.parent = null;
      next.parentIdx = -1;
      next.actionFromParent = -1;
      return next;
    }

    static computeBlackWinRate(root, playerToMove, selectedAction = -1) {
      let qMover = null;
      if (root && root.actions && root.visits && root.valueSums) {
        if (selectedAction >= 0) {
          for (let i = 0; i < root.actions.length; i++) {
            if (root.actions[i] === selectedAction && root.visits[i] > 0) {
              qMover = root.valueSums[i] / root.visits[i];
              break;
            }
          }
        }
        if (qMover === null) {
          let bestIdx = -1;
          let maxV = 0;
          for (let i = 0; i < root.visits.length; i++) {
            if (root.visits[i] > maxV) {
              maxV = root.visits[i];
              bestIdx = i;
            }
          }
          if (bestIdx >= 0) qMover = root.valueSums[bestIdx] / root.visits[bestIdx];
        }
      }
      if (qMover === null) qMover = 0.0;
      const qBlack = playerToMove === BLACK ? qMover : -qMover;
      return Math.max(0.0, Math.min(1.0, (qBlack + 1.0) * 0.5));
    }

    static extractTopMoves(policy, root, boardSize = 15, topK = 6) {
      const cands = [];
      for (let i = 0; i < policy.length; i++) {
        if (policy[i] > 0) cands.push(i);
      }
      cands.sort((a, b) => policy[b] - policy[a]);
      const visitMap = new Map();
      if (root && root.actions && root.visits && root.valueSums) {
        for (let i = 0; i < root.actions.length; i++) {
          const v = root.visits[i];
          const q = v > 0 ? root.valueSums[i] / v : 0.0;
          visitMap.set(root.actions[i], [v, q]);
        }
      }
      const res = [];
      const limit = Math.min(topK, cands.length);
      for (let i = 0; i < limit; i++) {
        const act = cands[i];
        const r = (act / boardSize) | 0;
        const c = act % boardSize;
        const info = visitMap.get(act) || [0, 0.0];
        res.push({
          row: r,
          col: c,
          coord: coordLabel(r, c, boardSize),
          prob: Math.round(policy[act] * 10000) / 10000,
          visits: info[0],
          q: Math.round(info[1] * 10000) / 10000,
        });
      }
      return res;
    }
  }

  // ======================== 戰術分析與 VCF 算殺／防殺引擎（與 Python 1:1 對應） ========================
  const _zobristCache = new Map();

  function _getZobrist(actionSize) {
    let entry = _zobristCache.get(actionSize);
    if (entry) return entry;
    let seed = (20261216 + actionSize) >>> 0;
    function nextU32() {
      seed ^= (seed << 13) >>> 0;
      seed ^= seed >>> 17;
      seed ^= (seed << 5) >>> 0;
      return seed >>> 0;
    }
    const bLo = new Uint32Array(actionSize);
    const bHi = new Uint32Array(actionSize);
    const wLo = new Uint32Array(actionSize);
    const wHi = new Uint32Array(actionSize);
    for (let i = 0; i < actionSize; i++) {
      bLo[i] = nextU32();
      bHi[i] = nextU32() & 0x1fffff;
      wLo[i] = nextU32();
      wHi[i] = nextU32() & 0x1fffff;
    }
    entry = { bLo, bHi, wLo, wHi };
    _zobristCache.set(actionSize, entry);
    return entry;
  }

  function _isFiveDir(cells, size, winLen, freestyle, row, col, dr, dc, target) {
    let count = 1;
    let r = row + dr;
    let c = col + dc;
    while (r >= 0 && r < size && c >= 0 && c < size && cells[r * size + c] === target) {
      count++;
      r += dr;
      c += dc;
    }
    r = row - dr;
    c = col - dc;
    while (r >= 0 && r < size && c >= 0 && c < size && cells[r * size + c] === target) {
      count++;
      r -= dr;
      c -= dc;
    }
    return freestyle ? count >= winLen : count === winLen;
  }

  function _isFiveAt(cells, size, winLen, freestyle, pos, target) {
    const row = (pos / size) | 0;
    const col = pos % size;
    for (let d = 0; d < 4; d++) {
      if (_isFiveDir(cells, size, winLen, freestyle, row, col, DIRECTIONS[d][0], DIRECTIONS[d][1], target)) {
        return true;
      }
    }
    return false;
  }

  function _candidateCells(cells, size, radius = 2) {
    const actionSize = size * size;
    const out = [];
    if (size < 9) {
      for (let i = 0; i < actionSize; i++) {
        if (cells[i] === EMPTY) out.push(i);
      }
      return out;
    }
    const seen = new Uint8Array(actionSize);
    let anyStone = false;
    for (let idx = 0; idx < actionSize; idx++) {
      if (cells[idx] === EMPTY) continue;
      anyStone = true;
      const r = (idx / size) | 0;
      const c = idx % size;
      const r0 = r < radius ? 0 : r - radius;
      const r1 = r + radius + 1 > size ? size : r + radius + 1;
      const c0 = c < radius ? 0 : c - radius;
      const c1 = c + radius + 1 > size ? size : c + radius + 1;
      for (let nr = r0; nr < r1; nr++) {
        const off = nr * size;
        for (let nc = c0; nc < c1; nc++) {
          const pos = off + nc;
          if (cells[pos] === EMPTY && !seen[pos]) {
            seen[pos] = 1;
            out.push(pos);
          }
        }
      }
    }
    return anyStone ? out : [];
  }

  function _findImmediateWins(cells, size, winLen, freestyle, target, cands) {
    const list = cands || _candidateCells(cells, size, 2);
    const wins = [];
    for (let i = 0; i < list.length; i++) {
      const pos = list[i];
      if (cells[pos] === EMPTY && _isFiveAt(cells, size, winLen, freestyle, pos, target)) {
        wins.push(pos);
      }
    }
    return wins;
  }

  function _winTargetsAfterMove(cells, size, winLen, freestyle, pos, target) {
    const row = (pos / size) | 0;
    const col = pos % size;
    cells[pos] = target;
    const targets = [];
    const span = winLen - 1;
    for (let d = 0; d < 4; d++) {
      const dr = DIRECTIONS[d][0];
      const dc = DIRECTIONS[d][1];
      for (let k = -span; k <= span; k++) {
        if (k === 0) continue;
        const nr = row + k * dr;
        const nc = col + k * dc;
        if (nr >= 0 && nr < size && nc >= 0 && nc < size) {
          const epos = nr * size + nc;
          if (
            cells[epos] === EMPTY &&
            targets.indexOf(epos) === -1 &&
            _isFiveDir(cells, size, winLen, freestyle, nr, nc, dr, dc, target)
          ) {
            targets.push(epos);
          }
        }
      }
    }
    cells[pos] = EMPTY;
    return targets;
  }

  function _createsOpenThreeDirs(cells, size, winLen, freestyle, pos, target) {
    const row = (pos / size) | 0;
    const col = pos % size;
    cells[pos] = target;
    let openThreeCount = 0;
    const spanFour = winLen - 1;
    const spanThree = winLen - 2;

    for (let d = 0; d < 4; d++) {
      const dr = DIRECTIONS[d][0];
      const dc = DIRECTIONS[d][1];
      let hasFour = false;
      for (let k = -spanFour; k <= spanFour; k++) {
        if (k === 0) continue;
        const nr = row + k * dr;
        const nc = col + k * dc;
        if (nr >= 0 && nr < size && nc >= 0 && nc < size) {
          const epos = nr * size + nc;
          if (cells[epos] === EMPTY && _isFiveDir(cells, size, winLen, freestyle, nr, nc, dr, dc, target)) {
            hasFour = true;
            break;
          }
        }
      }
      if (hasFour) continue;

      let foundO3 = false;
      for (let k = -spanThree; k <= spanThree; k++) {
        if (k === 0) continue;
        const er = row + k * dr;
        const ec = col + k * dc;
        if (er < 0 || er >= size || ec < 0 || ec >= size) continue;
        const epos = er * size + ec;
        if (cells[epos] !== EMPTY) continue;

        cells[epos] = target;
        let sawPos = false;
        let runLen = 1;

        let rr = er + dr;
        let cc = ec + dc;
        while (rr >= 0 && rr < size && cc >= 0 && cc < size && cells[rr * size + cc] === target) {
          if (rr === row && cc === col) sawPos = true;
          runLen++;
          rr += dr;
          cc += dc;
        }
        const posEndR = rr;
        const posEndC = cc;

        rr = er - dr;
        cc = ec - dc;
        while (rr >= 0 && rr < size && cc >= 0 && cc < size && cells[rr * size + cc] === target) {
          if (rr === row && cc === col) sawPos = true;
          runLen++;
          rr -= dr;
          cc -= dc;
        }
        const negEndR = rr;
        const negEndC = cc;

        if (
          sawPos &&
          runLen === winLen - 1 &&
          posEndR >= 0 &&
          posEndR < size &&
          posEndC >= 0 &&
          posEndC < size &&
          negEndR >= 0 &&
          negEndR < size &&
          negEndC >= 0 &&
          negEndC < size &&
          cells[posEndR * size + posEndC] === EMPTY &&
          cells[negEndR * size + negEndC] === EMPTY &&
          _isFiveDir(cells, size, winLen, freestyle, posEndR, posEndC, dr, dc, target) &&
          _isFiveDir(cells, size, winLen, freestyle, negEndR, negEndC, dr, dc, target)
        ) {
          foundO3 = true;
        }
        cells[epos] = EMPTY;
        if (foundO3) break;
      }
      if (foundO3) openThreeCount++;
    }

    cells[pos] = EMPTY;
    return openThreeCount;
  }

  function _findUnstoppableFours(cells, size, winLen, freestyle, target, cands) {
    const list = cands || _candidateCells(cells, size, 2);
    const out = [];
    for (let i = 0; i < list.length; i++) {
      const pos = list[i];
      if (cells[pos] !== EMPTY) continue;
      if (_winTargetsAfterMove(cells, size, winLen, freestyle, pos, target).length >= 2) {
        out.push(pos);
      }
    }
    return out;
  }

  function _findDoubleThrees(cells, size, winLen, freestyle, target, cands) {
    const list = cands || _candidateCells(cells, size, 2);
    const out = [];
    for (let i = 0; i < list.length; i++) {
      const pos = list[i];
      if (cells[pos] !== EMPTY) continue;
      if (_createsOpenThreeDirs(cells, size, winLen, freestyle, pos, target) >= 2) {
        out.push(pos);
      }
    }
    return out;
  }

  function _nowMs() {
    return typeof performance !== "undefined" ? performance.now() : Date.now();
  }

  function findVcf(
    cells,
    size,
    winLen,
    freestyle,
    attacker,
    maxDepth = 16,
    maxNodes = 2500,
    timeLimitMs = 45.0
  ) {
    const defender = -attacker;
    const z = _getZobrist(size * size);
    let hLo = 0;
    let hHi = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === BLACK) {
        hLo = (hLo ^ z.bLo[i]) >>> 0;
        hHi = (hHi ^ z.bHi[i]) & 0x1fffff;
      } else if (cells[i] === WHITE) {
        hLo = (hLo ^ z.wLo[i]) >>> 0;
        hHi = (hHi ^ z.wHi[i]) & 0x1fffff;
      }
    }
    const atkLo = attacker === BLACK ? z.bLo : z.wLo;
    const atkHi = attacker === BLACK ? z.bHi : z.wHi;
    const defLo = defender === BLACK ? z.bLo : z.wLo;
    const defHi = defender === BLACK ? z.bHi : z.wHi;

    const failedDepth = new Map();
    const deadline = _nowMs() + timeLimitMs;
    let nodes = 0;

    function dfs(remDepth, curLo, curHi) {
      if (remDepth <= 0 || nodes >= maxNodes || _nowMs() >= deadline) return null;
      const hashKey = curHi * 4294967296 + curLo;
      const prevFail = failedDepth.get(hashKey);
      if (prevFail !== undefined && prevFail >= remDepth) return null;

      nodes++;
      const cands = _candidateCells(cells, size, 2);

      for (let i = 0; i < cands.length; i++) {
        if (_isFiveAt(cells, size, winLen, freestyle, cands[i], attacker)) {
          return [cands[i]];
        }
      }

      for (let i = 0; i < cands.length; i++) {
        if (_isFiveAt(cells, size, winLen, freestyle, cands[i], defender)) {
          failedDepth.set(hashKey, remDepth);
          return null;
        }
      }

      const simpleFours = [];
      for (let i = 0; i < cands.length; i++) {
        const pos = cands[i];
        const targets = _winTargetsAfterMove(cells, size, winLen, freestyle, pos, attacker);
        if (targets.length >= 2) {
          return [pos];
        }
        if (targets.length === 1 && remDepth >= 3) {
          const prio = _createsOpenThreeDirs(cells, size, winLen, freestyle, pos, attacker);
          simpleFours.push([prio, pos, targets[0]]);
        }
      }

      if (simpleFours.length === 0) {
        failedDepth.set(hashKey, remDepth);
        return null;
      }

      simpleFours.sort((a, b) => b[0] - a[0]);

      for (let i = 0; i < simpleFours.length; i++) {
        if (nodes >= maxNodes || _nowMs() >= deadline) break;
        const move = simpleFours[i][1];
        const forcedReply = simpleFours[i][2];
        cells[move] = attacker;
        if (_isFiveAt(cells, size, winLen, freestyle, forcedReply, defender)) {
          cells[move] = EMPTY;
          continue;
        }
        cells[forcedReply] = defender;
        const nLo = (curLo ^ atkLo[move] ^ defLo[forcedReply]) >>> 0;
        const nHi = (curHi ^ atkHi[move] ^ defHi[forcedReply]) & 0x1fffff;
        const sub = dfs(remDepth - 2, nLo, nHi);
        cells[forcedReply] = EMPTY;
        cells[move] = EMPTY;
        if (sub !== null) {
          return [move, forcedReply, ...sub];
        }
      }

      failedDepth.set(hashKey, remDepth);
      return null;
    }

    return dfs(maxDepth, hLo, hHi);
  }

  function _opponentHasImmediateKill(
    cells,
    size,
    winLen,
    freestyle,
    mover,
    move,
    vcfDepth = 12,
    vcfNodes = 800,
    vcfTimeMs = 12.0
  ) {
    const opp = -mover;
    const moverTargets = _winTargetsAfterMove(cells, size, winLen, freestyle, move, mover);
    cells[move] = mover;
    try {
      const cands = _candidateCells(cells, size, 2);
      if (_findImmediateWins(cells, size, winLen, freestyle, opp, cands).length > 0) {
        return true;
      }
      if (moverTargets.length >= 2) {
        return false;
      }
      if (moverTargets.length === 1) {
        const forcedReply = moverTargets[0];
        if (_isFiveAt(cells, size, winLen, freestyle, forcedReply, opp)) {
          return true;
        }
        cells[forcedReply] = opp;
        try {
          const cands2 = _candidateCells(cells, size, 2);
          if (_findImmediateWins(cells, size, winLen, freestyle, opp, cands2).length > 0) {
            return _findImmediateWins(cells, size, winLen, freestyle, mover, cands2).length === 0;
          }
          if (_findImmediateWins(cells, size, winLen, freestyle, mover, cands2).length > 0) {
            return false;
          }
          if (_findUnstoppableFours(cells, size, winLen, freestyle, mover, cands2).length > 0) {
            return false;
          }
          if (_findUnstoppableFours(cells, size, winLen, freestyle, opp, cands2).length > 0) {
            return true;
          }
          if (
            vcfDepth > 0 &&
            findVcf(cells, size, winLen, freestyle, opp, vcfDepth, vcfNodes, vcfTimeMs) !== null
          ) {
            return true;
          }
          return false;
        } finally {
          cells[forcedReply] = EMPTY;
        }
      }
      if (_findUnstoppableFours(cells, size, winLen, freestyle, opp, cands).length > 0) {
        return true;
      }
      if (
        vcfDepth > 0 &&
        findVcf(cells, size, winLen, freestyle, opp, vcfDepth, vcfNodes, vcfTimeMs) !== null
      ) {
        return true;
      }
      return false;
    } finally {
      cells[move] = EMPTY;
    }
  }

  function analyzeTactics(board, vcfDepth = 16, vcfNodes = 2500, vcfTimeMs = 45.0) {
    const emptyRes = { forcedAction: -1, forcedValue: null, safeActions: null, tag: "", vcfLine: [] };
    if (board.isTerminal || board.moveHistory.length === 0) return emptyRes;

    const size = board.boardSize;
    const winLen = board.winLength;
    const freestyle = board.ruleVariant === "freestyle";
    const mover = board.currentPlayer;
    const opp = -mover;
    const cells = new Int8Array(board.cells);

    const cands = _candidateCells(cells, size, 2);
    if (cands.length === 0) return emptyRes;

    // Level 1：己方一步成五
    const myWins = _findImmediateWins(cells, size, winLen, freestyle, mover, cands);
    if (myWins.length > 0) {
      return {
        forcedAction: myWins[0],
        forcedValue: 1.0,
        safeActions: null,
        tag: "連五必勝",
        vcfLine: [myWins[0]],
      };
    }

    // Level 2：對手一步成五 → 強制必防
    const oppWins = _findImmediateWins(cells, size, winLen, freestyle, opp, cands);
    if (oppWins.length > 0) {
      return {
        forcedAction: oppWins[0],
        forcedValue: oppWins.length === 1 ? null : -1.0,
        safeActions: null,
        tag: oppWins.length === 1 ? "必防對手成五" : "對手已成雙四／活四",
        vcfLine: [],
      };
    }

    // Level 3A：己方一步活四／雙四
    const myUnstoppable = _findUnstoppableFours(cells, size, winLen, freestyle, mover, cands);
    if (myUnstoppable.length > 0) {
      return {
        forcedAction: myUnstoppable[0],
        forcedValue: 1.0,
        safeActions: null,
        tag: "活四／雙四必勝",
        vcfLine: [myUnstoppable[0]],
      };
    }

    // Level 3B：己方 VCF 連衝四／四三必殺
    const myVcf = findVcf(cells, size, winLen, freestyle, mover, vcfDepth, vcfNodes, vcfTimeMs);
    if (myVcf !== null) {
      return {
        forcedAction: myVcf[0],
        forcedValue: 1.0,
        safeActions: null,
        tag: `VCF ${myVcf.length} 手必殺`,
        vcfLine: myVcf,
      };
    }

    // Level 4A：對手已有活三（下一步活四／雙四）→ 只允許能封堵威脅的安全手
    const oppUnstoppable = _findUnstoppableFours(cells, size, winLen, freestyle, opp, cands);
    if (oppUnstoppable.length > 0) {
      const safe = [];
      for (let i = 0; i < cands.length; i++) {
        if (!_opponentHasImmediateKill(cells, size, winLen, freestyle, mover, cands[i], 10, 500, 8.0)) {
          safe.push(cands[i]);
        }
      }
      if (safe.length === 1) {
        return {
          forcedAction: safe[0],
          forcedValue: null,
          safeActions: safe,
          tag: "唯一防點（封堵活四）",
          vcfLine: [],
        };
      }
      if (safe.length > 1) {
        return {
          forcedAction: -1,
          forcedValue: null,
          safeActions: safe,
          tag: "必防剪枝（封堵活三／活四）",
          vcfLine: [],
        };
      }
      return {
        forcedAction: -1,
        forcedValue: null,
        safeActions: oppUnstoppable,
        tag: "險境防守（對手多點威脅）",
        vcfLine: [],
      };
    }

    // Level 4B：對手目前已有 VCF 必殺 → 找出破解殺招的防點
    const oppVcf = findVcf(
      cells,
      size,
      winLen,
      freestyle,
      opp,
      Math.min(14, vcfDepth),
      Math.min(1800, vcfNodes),
      Math.min(30.0, vcfTimeMs)
    );
    if (oppVcf !== null) {
      const safe = [];
      for (let i = 0; i < cands.length; i++) {
        if (
          !_opponentHasImmediateKill(
            cells,
            size,
            winLen,
            freestyle,
            mover,
            cands[i],
            Math.min(12, vcfDepth),
            800,
            10.0
          )
        ) {
          safe.push(cands[i]);
        }
      }
      if (safe.length === 1) {
        return {
          forcedAction: safe[0],
          forcedValue: null,
          safeActions: safe,
          tag: "唯一防點（破解 VCF）",
          vcfLine: [],
        };
      }
      if (safe.length > 1) {
        return {
          forcedAction: -1,
          forcedValue: null,
          safeActions: safe,
          tag: "必防剪枝（破解對手 VCF）",
          vcfLine: [],
        };
      }
    }

    // Level 4C：對手下一步可造雙活三 → 僅保留拆解雙活三或己方先手造活三／衝四的安全手
    const oppD3 = _findDoubleThrees(cells, size, winLen, freestyle, opp, cands);
    if (oppD3.length > 0) {
      const safeD3 = [];
      for (let i = 0; i < cands.length; i++) {
        const m = cands[i];
        const myTargets = _winTargetsAfterMove(cells, size, winLen, freestyle, m, mover);
        const myO3 = _createsOpenThreeDirs(cells, size, winLen, freestyle, m, mover);
        if (
          (myTargets.length >= 1 || myO3 >= 1) &&
          !_opponentHasImmediateKill(cells, size, winLen, freestyle, mover, m, 10, 400, 6.0)
        ) {
          safeD3.push(m);
          continue;
        }
        cells[m] = mover;
        let stillD3 = false;
        for (let j = 0; j < oppD3.length; j++) {
          const d3Pos = oppD3[j];
          if (d3Pos === m) continue;
          if (cells[d3Pos] === EMPTY && _createsOpenThreeDirs(cells, size, winLen, freestyle, d3Pos, opp) >= 2) {
            stillD3 = true;
            break;
          }
        }
        cells[m] = EMPTY;
        if (!stillD3 && !_opponentHasImmediateKill(cells, size, winLen, freestyle, mover, m, 10, 400, 6.0)) {
          safeD3.push(m);
        }
      }
      if (safeD3.length > 0) {
        return {
          forcedAction: -1,
          forcedValue: null,
          safeActions: safeD3,
          tag: "必防剪枝（封堵雙活三）",
          vcfLine: [],
        };
      }
    }

    return emptyRes;
  }

  function filterMctsBlunder(board, orderedActions, maxCheck = 8, vcfDepth = 12, vcfNodes = 600) {
    if (!orderedActions || orderedActions.length === 0 || board.isTerminal) {
      return { action: orderedActions ? orderedActions[0] : -1, avoided: false };
    }
    const size = board.boardSize;
    const winLen = board.winLength;
    const freestyle = board.ruleVariant === "freestyle";
    const mover = board.currentPlayer;
    const cells = new Int8Array(board.cells);
    const limit = Math.min(maxCheck, orderedActions.length);
    for (let i = 0; i < limit; i++) {
      const act = orderedActions[i];
      if (cells[act] !== EMPTY) continue;
      if (!_opponentHasImmediateKill(cells, size, winLen, freestyle, mover, act, vcfDepth, vcfNodes, 8.0)) {
        return { action: act, avoided: i > 0 };
      }
    }
    return { action: orderedActions[0], avoided: false };
  }

  const Tactics = {
    findVcf,
    analyzeTactics,
    filterMctsBlunder,
  };

  const exportsObj = {
    EMPTY,
    BLACK,
    WHITE,
    COL_LABELS,
    coordLabel,
    GomokuBoard,
    encodeBoardInto,
    maskedSoftmax,
    MCTSNode,
    MCTS,
    Tactics,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsObj;
  } else {
    rootScope.GomokuEngine = exportsObj;
  }
})(typeof self !== "undefined" ? self : globalThis);
