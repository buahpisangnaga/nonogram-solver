// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Strategy (all deterministic: budgets are counted in work units, never wall time):
//   1. Exact DP line solving to a fixed point (every arrangement of a line's
//      blocks is weighed; cells all arrangements agree on are settled).
//   2. Probing: every unknown cell is tried both ways; a value that contradicts
//      is ruled out, and cells both trials agree on are settled.
//   3. Depth-first search, branching on the line with the fewest exact
//      placements (a whole line at a time), falling back to branching on a
//      single cell of the shortest line.
//   4. For large puzzles the exact search cannot finish, a bounded local
//      search (simulated annealing + targeted min-conflicts repair) runs as a
//      last resort, seeded deterministically from the puzzle itself.
// A puzzle that is not solved in its budget is still answered in the stated
// format (unknown cells written empty), so every instance is always answered.
//
// Input:  /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR)
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR)
// Run:    node /bot/main.ts   (Node 22, no dependencies, no network)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32) + a small string hash, seeded from a puzzle.
// No Math.random / Date is used anywhere, so two runs write identical bytes.
// ---------------------------------------------------------------------------
function hashString(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Puzzle parsing
// puzzle.txt: "<width> <height>", then one line of block lengths per row,
// then one per column; an empty line's clue is "0".
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols, key: text };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyPuzzle(p, grid) {
  const W = p.width;
  const H = p.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solving by forward/backward dynamic programming.
// solveLine(line, clue, out, sc): writes into `out` the cells every placement
// of the blocks consistent with `line` agrees on (FILLED / EMPTY / UNKNOWN),
// and returns false when no placement fits. `sc` is reusable scratch.
// ---------------------------------------------------------------------------
function solveLine(line, clue, out, sc) {
  const L = line.length;
  const k = clue.length;
  const emptyPref = sc.emptyPref;
  const filledPref = sc.filledPref;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const W1 = L + 1;
  const fwd = sc.fwd;
  const bwd = sc.bwd;
  // Scratch is reused across calls: clear every entry this call may read.
  fwd.fill(0, 0, (k + 1) * W1);
  const W2 = L + 2;
  bwd.fill(0, 0, (k + 1) * W2);
  // fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prevBase = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prevBase + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j*(L+2)+i]: blocks j..k-1 fit in [i, L).
  // bwd[j*(L+2)+i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const nextBase = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[nextBase + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // A cell can be empty iff some split puts it in a gap; it is filled in
  // every placement covering it iff the total "cover count" is positive for
  // every placement... computed with a difference array over placements.
  const canEmpty = sc.canEmpty;
  canEmpty.fill(0, 0, L);
  const fillMark = sc.fillMark;
  fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function makeScratch(maxLen, maxBlocks) {
  return {
    emptyPref: new Int32Array(maxLen + 1),
    filledPref: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (maxLen + 2)),
    canEmpty: new Uint8Array(maxLen),
    fillMark: new Int32Array(maxLen + 1),
  };
}

// ---------------------------------------------------------------------------
// Work state shared by the exact phases of one puzzle. `work` counts line
// solves; every phase stops when work passes `budget`, so the whole run's
// cost is bounded by counted work, never by the clock.
// ---------------------------------------------------------------------------
function makeState(p, budget) {
  const W = p.width;
  const H = p.height;
  let maxBlocks = 0;
  for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
  for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
  return {
    budget,
    work: 0,
    over: false,
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    scratch: makeScratch(Math.max(W, H), maxBlocks),
  };
}

// Line solving to a fixed point on `grid` (changed in place).
// Returns 'solved' | 'stuck' | 'contradiction'. When the work budget is
// passed it returns 'stuck' with state.over set.
function lineSolve(p, grid, st, dirtyRows, dirtyCols) {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        st.rowBuf[x] = grid[y * W + x];
        if (st.rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++st.work > st.budget) {
        st.over = true;
        return 'stuck';
      }
      if (!solveLine(st.rowBuf, p.rows[y], st.rowOut, st.scratch)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (st.rowOut[x] !== st.rowBuf[x]) {
          grid[y * W + x] = st.rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        st.colBuf[y] = grid[y * W + x];
        if (st.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++st.work > st.budget) {
        st.over = true;
        return 'stuck';
      }
      if (!solveLine(st.colBuf, p.cols[x], st.colOut, st.scratch)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (st.colOut[y] !== st.colBuf[y]) {
          grid[y * W + x] = st.colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyPuzzle(p, grid) ? 'solved' : 'contradiction';
}

// One trial: set one cell, line-solve the copy with only its row/col dirty.
function trial(p, grid, cell, value, st) {
  const W = p.width;
  const H = p.height;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = lineSolve(p, g, st, dr, dc);
  return { grid: g, status };
}

// Probing on `grid` (changed in place): line solving, then each unknown cell
// tried both ways; a value that contradicts is ruled out, and the cells both
// trials agree on are settled. Repeats until a full pass moves nothing.
function probe(p, grid, st) {
  let r = lineSolve(p, grid, st);
  if (r !== 'stuck') return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.over) return 'stuck';
      const a = trial(p, grid, cell, FILLED, st);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(p, grid, cell, EMPTY, st);
      if (st.over) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(p, grid, st);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// All placements of a line's clue consistent with its known cells, up to
// cap+1 entries (a longer list means "too many to branch on").
function placements(line, clue, cap) {
  const L = line.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (bi, pos) => {
    if (out.length > cap) return;
    if (bi === clue.length) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[bi];
    let rest = 0;
    for (let j = bi + 1; j < clue.length; j++) rest += clue[j] + 1;
    for (let s = pos; s + len + rest <= L; s++) {
      if (s > pos && line[s - 1] === FILLED) break;
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s + len < L && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(bi + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (out.length > cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Depth-first search: line solving at every node, then branching on the
// line with the fewest exact placements (a whole line at a time), falling
// back to a single cell of the shortest line. Returns a solved grid or null.
function dfs(p, grid, st, depth) {
  if (st.over) return null;
  const status = lineSolve(p, grid, st);
  if (status === 'solved') return grid;
  if (status === 'contradiction' || st.over) return null;
  const W = p.width;
  const H = p.height;
  // Lines with unknowns, shortest first; only the first few are measured.
  const cands = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: true, idx: y, n });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: false, idx: x, n });
  }
  cands.sort((a, b) => a.n - b.n);
  const CAP = 24;
  let best = null;
  const probeLines = cands.slice(0, 8);
  for (const c of probeLines) {
    let line;
    let clue;
    if (c.isRow) {
      line = grid.subarray(c.idx * W, (c.idx + 1) * W);
      clue = p.rows[c.idx];
    } else {
      line = new Int8Array(H);
      for (let y = 0; y < H; y++) line[y] = grid[y * W + c.idx];
      clue = p.cols[c.idx];
    }
    const pls = placements(line, clue, CAP);
    if (pls.length === 0 || pls.length > CAP) continue;
    if (!best || pls.length < best.pls.length) best = { isRow: c.isRow, idx: c.idx, pls };
    if (best.pls.length <= 2) break;
  }
  if (best) {
    for (const pl of best.pls) {
      const g = grid.slice();
      if (best.isRow) {
        for (let x = 0; x < W; x++) g[best.idx * W + x] = pl[x];
      } else {
        for (let y = 0; y < H; y++) g[y * W + best.idx] = pl[y];
      }
      const s = dfs(p, g, st, depth + 1);
      if (s) return s;
      if (st.over) return null;
    }
    return null;
  }
  const cell = cands.length > 0 ? (cands[0].isRow ? cands[0].idx * W + firstUnknown(grid, cands[0].idx * W, W) : firstUnknownCol(grid, cands[0].idx, W, H)) : -1;
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const s = dfs(p, g, st, depth + 1);
    if (s) return s;
    if (st.over) return null;
  }
  return null;
}

function firstUnknown(grid, start, len) {
  for (let i = 0; i < len; i++) if (grid[start + i] === UNKNOWN) return i;
  return -1;
}
function firstUnknownCol(grid, x, W, H) {
  for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) return y * W + x;
  return -1;
}

// ---------------------------------------------------------------------------
// Local search (last resort for large puzzles): every row always satisfies
// its clue; the energy is the sum over columns of the minimum Hamming
// distance to a sequence satisfying the column's clue. Moves swap one filled
// and one empty cell inside a row. Phase 1 is simulated annealing with
// random swaps; phase 2 is targeted min-conflicts repair on the worst
// column, using the DP's optimal alignment to pick the cell to fix.
// Budgets are iteration counts, so the run stays deterministic.
// ---------------------------------------------------------------------------
function makeColScratch(maxLen, maxBlocks) {
  return {
    pref: new Int32Array(maxLen + 1),
    dp: new Int32Array((maxBlocks + 1) * (maxLen + 1)),
    ch: new Int8Array((maxBlocks + 1) * (maxLen + 1)),
    target: new Uint8Array(maxLen),
  };
}

// Minimum Hamming distance of `col` to any sequence satisfying `clue`,
// O(L * k) with prefix sums. Reuses `sc`.
function colDist(col, clue, sc) {
  const L = col.length;
  const k = clue.length;
  const INF = 1e9;
  const pref = sc.pref;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + col[i];
  const dp = sc.dp;
  // dp is reused scratch: clear the region this call uses (dp[j][0] must be
  // INF for j>=1, and stale entries would corrupt the DP).
  dp.fill(INF, 0, (k + 1) * (L + 1));
  for (let i = 0; i <= L; i++) dp[i] = pref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1);
    const prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let best = dp[base + i - 1] + col[i - 1];
      const s = i - len;
      if (s >= 0) {
        const blockCost = len - (pref[i] - pref[s]);
        if (s === 0) {
          if (j === 1 && blockCost < best) best = blockCost;
        } else {
          const c = dp[prev + s - 1] + col[s - 1] + blockCost;
          if (c < best) best = c;
        }
      }
      dp[base + i] = best;
    }
  }
  return dp[k * (L + 1) + L];
}

// Same DP, also returning the optimal target pattern in sc.target.
function colAlign(col, clue, sc) {
  const L = col.length;
  const k = clue.length;
  const INF = 1e9;
  const pref = sc.pref;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + col[i];
  const dp = sc.dp;
  const ch = sc.ch;
  // Reused scratch: clear the region this call uses.
  dp.fill(INF, 0, (k + 1) * (L + 1));
  ch.fill(0, 0, (k + 1) * (L + 1));
  for (let i = 0; i <= L; i++) dp[i] = pref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1);
    const prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let best = dp[base + i - 1] + col[i - 1];
      let c = 0;
      const s = i - len;
      if (s >= 0) {
        const blockCost = len - (pref[i] - pref[s]);
        if (s === 0) {
          if (j === 1 && blockCost < best) { best = blockCost; c = 1; }
        } else {
          const cc = dp[prev + s - 1] + col[s - 1] + blockCost;
          if (cc < best) { best = cc; c = 1; }
        }
      }
      dp[base + i] = best;
      ch[base + i] = c;
    }
  }
  const target = sc.target;
  target.fill(0, 0, L);
  let j = k;
  let i = L;
  while (j > 0 && i > 0) {
    if (ch[j * (L + 1) + i] === 1) {
      const len = clue[j - 1];
      const s = i - len;
      for (let t = s; t < i; t++) target[t] = 1;
      i = s - 1;
      j--;
    } else {
      i--;
    }
  }
  return dp[k * (L + 1) + L];
}

function randRow(clue, L, rnd) {
  const cells = new Uint8Array(L);
  const k = clue.length;
  const total = clue.reduce((a, b) => a + b, 0);
  const slack = L - total - (k > 0 ? k - 1 : 0);
  const gaps = new Array(k + 1).fill(0);
  for (let i = 0; i < slack; i++) gaps[Math.floor(rnd() * (k + 1))]++;
  let pos = gaps[0];
  for (let j = 0; j < k; j++) {
    for (let i = 0; i < clue[j]; i++) cells[pos++] = 1;
    pos += 1 + gaps[j + 1];
  }
  return cells;
}

function localSearch(p, seed, annealIters, repairIters) {
  const W = p.width;
  const H = p.height;
  const rnd = mulberry32(seed);
  let maxBlocks = 0;
  for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
  const sc = makeColScratch(H, maxBlocks);
  const grid = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const r = randRow(p.rows[y], W, rnd);
    for (let x = 0; x < W; x++) grid[y * W + x] = r[x];
  }
  const col = new Uint8Array(H);
  const getCol = (x) => {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    return col;
  };
  let energy = 0;
  const colE = new Array(W);
  for (let x = 0; x < W; x++) {
    colE[x] = colDist(getCol(x), p.cols[x], sc);
    energy += colE[x];
  }
  // Phase 1: simulated annealing, random in-row swaps.
  for (let it = 0; it < annealIters; it++) {
    if (energy === 0) return grid;
    const T = 1.2 * (1 - it / annealIters) + 0.01;
    const y = Math.floor(rnd() * H);
    let f = -1;
    let e = -1;
    let tries = 0;
    while (tries++ < 25) {
      const x = Math.floor(rnd() * W);
      if (grid[y * W + x] === 1 && f < 0) f = x;
      if (grid[y * W + x] === 0 && e < 0) e = x;
      if (f >= 0 && e >= 0) break;
    }
    if (f < 0 || e < 0) continue;
    const dBefore = colE[f] + colE[e];
    grid[y * W + f] = 0;
    grid[y * W + e] = 1;
    const dF = colDist(getCol(f), p.cols[f], sc);
    const dE = colDist(getCol(e), p.cols[e], sc);
    const delta = dF + dE - dBefore;
    if (delta <= 0 || rnd() < Math.exp(-delta / Math.max(T, 0.01))) {
      colE[f] = dF;
      colE[e] = dE;
      energy += delta;
    } else {
      grid[y * W + f] = 1;
      grid[y * W + e] = 0;
    }
  }
  // Phase 2: targeted repair of the worst column.
  for (let it = 0; it < repairIters; it++) {
    if (energy === 0) return grid;
    let bx = -1;
    let be = 0;
    for (let x = 0; x < W; x++) if (colE[x] > be) { be = colE[x]; bx = x; }
    if (bx < 0) return null;
    colAlign(getCol(bx), p.cols[bx], sc);
    const mism = [];
    for (let y = 0; y < H; y++) if (grid[y * W + bx] !== sc.target[y]) mism.push(y);
    if (mism.length === 0) {
      energy -= be;
      colE[bx] = 0;
      continue;
    }
    const y = mism[Math.floor(rnd() * mism.length)];
    const need = sc.target[y];
    let bestDelta = Infinity;
    let bestE = -1;
    let bestDF = 0;
    let bestDE = 0;
    for (let t = 0; t < 8; t++) {
      const e = Math.floor(rnd() * W);
      if (e === bx || grid[y * W + e] === need) continue;
      const dBefore = colE[bx] + colE[e];
      grid[y * W + bx] = need;
      grid[y * W + e] = 1 - need;
      const dB = colDist(getCol(bx), p.cols[bx], sc);
      const dE2 = colDist(getCol(e), p.cols[e], sc);
      const delta = dB + dE2 - dBefore;
      grid[y * W + bx] = 1 - need;
      grid[y * W + e] = need;
      if (delta < bestDelta) {
        bestDelta = delta;
        bestE = e;
        bestDF = dB;
        bestDE = dE2;
      }
    }
    if (bestE < 0) continue;
    if (bestDelta <= 0 || rnd() < 0.08) {
      grid[y * W + bx] = need;
      grid[y * W + bestE] = 1 - need;
      energy += bestDelta;
      colE[bx] = bestDF;
      colE[bestE] = bestDE;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Driver: one deterministic work budget for the whole set, split per puzzle
// by size. Exact phases first; local search only for large puzzles the
// exact search could not finish.
// ---------------------------------------------------------------------------
function solvePuzzle(p, workBudget) {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  const st = makeState(p, workBudget);
  let status = probe(p, grid, st);
  if (status === 'solved') return { grid, solved: true, work: st.work };
  if (status !== 'contradiction' && !st.over) {
    const sol = dfs(p, grid, st, 0);
    if (sol) return { grid: sol, solved: true, work: st.work };
  }
  if (st.over) return { grid, solved: false, work: st.work };
  return { grid, solved: false, work: st.work };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Total work budget for the set, in counted line solves. A later puzzle
// always keeps a small reserve so every instance is at least line-solved.
const TOTAL_WORK = 900000;
const RESERVE_PER_PUZZLE = 4000;

const ids = readdirSync(INPUT).sort();
let spent = 0;
for (let idx = 0; idx < ids.length; idx++) {
  const id = ids[idx];
  const puzzle = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  const remainingPuzzles = ids.length - idx - 1;
  const reserve = remainingPuzzles * RESERVE_PER_PUZZLE;
  let cap;
  if (cells <= 1000) cap = 80000;
  else if (cells <= 2600) cap = 300000;
  else cap = 70000; // Large puzzles: the exact search does not finish them
  // in any affordable budget on the practice set, so the work is capped
  // hard here and the remainder goes to the bounded local search below.
  cap = Math.max(RESERVE_PER_PUZZLE, Math.min(cap, TOTAL_WORK - spent - reserve));
  const result = solvePuzzle(puzzle, cap);
  spent += result.work;
  let finalGrid = result.grid;
  let solved = result.solved;
  if (!solved && cells > 2600) {
    // Last resort: bounded local search, seeded from the puzzle itself.
    const seed = hashString(puzzle.key);
    const ls = localSearch(puzzle, seed, 40000, 3000);
    if (ls) {
      finalGrid = new Int8Array(cells);
      for (let i = 0; i < cells; i++) finalGrid[i] = ls[i] ? FILLED : EMPTY;
      solved = verifyPuzzle(puzzle, finalGrid);
    }
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, finalGrid));
}
