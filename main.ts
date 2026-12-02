// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (all original code, standard library only):
//   1. Exact line solving by forward/backward DP to a fixed point.
//   2. Probing: try every unknown cell both ways; a value that contradicts
//      is ruled out, cells both trials agree on are kept.
//   3. Depth-first search with backtracking when probing stalls:
//      - small/medium puzzles: probing at every node, branch on the first
//        unknown cell of the shortest line (as the classic trial-and-error
//        solvers do);
//      - large puzzles: branch on the unknown cell whose fill probability
//        (from DP placement counts on its row/column) is closest to 1/2,
//        trying the more likely value first.
//   4. Every budget is counted in line solves / search nodes, never in
//      wall-clock time, so two executions write identical bytes.
//   5. A puzzle that is not solved within its budget is still answered
//      with its best partial grid (unknown cells written '.'), so every
//      instance is answered in the stated format.
//
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction';
type Budget = { work: number; limit: number; out: boolean };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * One line solved exactly: `line` against `clue`. Writes the cells every
 * placement of the blocks agrees on into `out`, or answers false when no
 * placement fits. Forward/backward DP over the block positions.
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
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
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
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

function verify(p: Puzzle, grid: Int8Array): boolean {
  const lineClue = (cells: ArrayLike<number>): number[] => {
    const out: number[] = [];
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
  };
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const col: number[] = [];
    for (let y = 0; y < p.height; y++) col.push(grid[y * p.width + x]!);
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Only the
 * dirty lines are (re)solved; a line that changes marks the crossing lines
 * dirty. Work counts line solves against `b.limit`.
 */
function lineSolve(
  p: Puzzle,
  grid: Int8Array,
  b: Budget,
  dirtyR: Uint8Array | null = null,
  dirtyC: Uint8Array | null = null,
): Status {
  const { width: W, height: H } = p;
  const rowDirty = dirtyR ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyC ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++b.work > b.limit) {
        b.out = true;
        return 'stuck';
      }
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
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
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++b.work > b.limit) {
        b.out = true;
        return 'stuck';
      }
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/** Line solving with one cell set, on a copy, with only its row/column dirty. */
function trial(p: Puzzle, grid: Int8Array, cell: number, value: number, b: Budget) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[((cell / p.width) | 0)] = 1;
  dc[cell % p.width] = 1;
  return { grid: g, status: lineSolve(p, g, b, dr, dc) };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown
 * cell tried filled and empty; a value that contradicts is ruled out, and
 * the cells both trials agree on are set. Repeats until a full pass moves
 * nothing.
 */
function probe(p: Puzzle, grid: Int8Array, b: Budget): Status {
  const r = lineSolve(p, grid, b);
  if (r !== 'stuck' || b.out) return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, b);
      if (b.out) return 'stuck';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const c = trial(p, grid, cell, EMPTY, b);
      if (b.out) return 'stuck';
      if (c.status === 'solved' && a.status === 'contradiction') {
        grid.set(c.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && c.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(c.grid);
        changed = true;
      } else if (c.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === c.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = lineSolve(p, grid, b);
          if (rr !== 'stuck' || b.out) return rr;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

/** First unknown cell of the line (row or column) with the fewest unknowns. */
function branchCellSimple(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Per-cell fill probability of one line, from DP placement counts (capped,
 * so the counts stay finite). Returns the probability of each cell, or null
 * when the line has no placement at all.
 */
function lineFillProb(line: Int8Array, clue: number[]): Float64Array | null {
  const L = line.length;
  const k = clue.length;
  const BIG = 1e12;
  const emp = new Int32Array(L + 1);
  const fil = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emp[b] - emp[a] === 0;
  const noFilled = (a: number, b: number) => fil[b] - fil[a] === 0;
  const add = (a: number, c: number) => Math.min(BIG, a + c);
  const mul = (a: number, c: number) => Math.min(BIG, a * c);
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (fwd[j * W1 + i - 1] && line[i - 1] !== FILLED) v = fwd[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwd[s]) v = add(v, fwd[s]!);
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1]) {
          v = add(v, fwd[(j - 1) * W1 + s - 1]!);
        }
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[k * W1 + L]!;
  if (!total) return null;
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED && bwd[j * W2 + i + 1]) v = bwd[j * W2 + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwd[k * W2 + e]) v = add(v, bwd[k * W2 + e]!);
        } else if (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1]) {
          v = add(v, bwd[(j + 1) * W2 + e + 1]!);
        }
      }
      bwd[j * W2 + i] = v;
    }
  }
  const fill = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left = 0;
      if (j === 0) left = fwd[s]!;
      else if (s >= 1 && line[s - 1] !== FILLED) left = fwd[j * W1 + s - 1]!;
      if (!left) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = bwd[k * W2 + e]!;
      else if (e < L && line[e] !== FILLED) right = bwd[(j + 1) * W2 + e + 1]!;
      if (!right) continue;
      const a = mul(left, right);
      for (let c = s; c < e; c++) fill[c] = add(fill[c]!, a);
    }
  }
  const prob = new Float64Array(L);
  for (let c = 0; c < L; c++) prob[c] = fill[c]! / total;
  return prob;
}

/** Branch cell for large puzzles: unknown cell whose fill probability (over
 *  the shortest few lines) is closest to 1/2, with the likelier value first. */
function branchCellProb(p: Puzzle, grid: Int8Array): { cell: number; order: number[] } {
  const { width: W, height: H } = p;
  const cands: { n: number; isRow: boolean; i: number }[] = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n) cands.push({ n, isRow: true, i: y });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n) cands.push({ n, isRow: false, i: x });
  }
  cands.sort((a, b) => a.n - b.n);
  let bestCell = -1;
  let bestScore = Infinity;
  let bestP = 0.5;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (const c of cands.slice(0, 8)) {
    if (c.isRow) {
      for (let x = 0; x < W; x++) rowBuf[x] = grid[c.i * W + x]!;
      const pr = lineFillProb(rowBuf, p.rows[c.i]!);
      if (!pr) return { cell: -1, order: [FILLED, EMPTY] };
      for (let x = 0; x < W; x++) {
        if (grid[c.i * W + x] === UNKNOWN) {
          const s = Math.abs(pr[x]! - 0.5);
          if (s < bestScore) {
            bestScore = s;
            bestCell = c.i * W + x;
            bestP = pr[x]!;
          }
        }
      }
    } else {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + c.i]!;
      const pr = lineFillProb(colBuf, p.cols[c.i]!);
      if (!pr) return { cell: -1, order: [FILLED, EMPTY] };
      for (let y = 0; y < H; y++) {
        if (grid[y * W + c.i] === UNKNOWN) {
          const s = Math.abs(pr[y]! - 0.5);
          if (s < bestScore) {
            bestScore = s;
            bestCell = y * W + c.i;
            bestP = pr[y]!;
          }
        }
      }
    }
  }
  return { cell: bestCell, order: bestP >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED] };
}

/** Depth-first search for one solution, within `b` (work) and `nodeCap` (nodes). */
function search(
  p: Puzzle,
  b: Budget,
  useProbe: boolean,
  nodeCap: number,
): Int8Array | null {
  const { width: W, height: H } = p;
  let nodes = 0;
  const visit = (grid: Int8Array, dr: Uint8Array | null, dc: Uint8Array | null): Int8Array | null => {
    if (b.out || nodes >= nodeCap) {
      b.out = true;
      return null;
    }
    nodes++;
    const status = useProbe ? probe(p, grid, b) : lineSolve(p, grid, b, dr, dc);
    if (b.out) return null;
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    if (useProbe) {
      const cell = branchCellSimple(p, grid);
      if (cell < 0) return null;
      const y = (cell / W) | 0;
      const x = cell % W;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr2 = new Uint8Array(H);
        const dc2 = new Uint8Array(W);
        dr2[y] = 1;
        dc2[x] = 1;
        const sol = visit(g, dr2, dc2);
        if (sol) return sol;
        if (b.out) return null;
      }
      return null;
    }
    const pick = branchCellProb(p, grid);
    if (pick.cell < 0) return null;
    const y = (pick.cell / W) | 0;
    const x = pick.cell % W;
    for (const v of pick.order) {
      const g = grid.slice();
      g[pick.cell] = v;
      const dr2 = new Uint8Array(H);
      const dc2 = new Uint8Array(W);
      dr2[y] = 1;
      dc2[x] = 1;
      const sol = visit(g, dr2, dc2);
      if (sol) return sol;
      if (b.out) return null;
    }
    return null;
  };
  return visit(new Int8Array(W * H), null, null);
}

/** Solve one puzzle; returns the solved grid, or the best partial grid found. */
function solvePuzzle(p: Puzzle, global: Budget): { grid: Int8Array; solved: boolean } {
  const cells = p.width * p.height;
  const large = cells > 2600;
  // Fallback: line solving (and probing for small/medium puzzles) first.
  const fallback = new Int8Array(cells);
  const fb: Budget = { work: 0, limit: large ? 20000 : 100000, out: false };
  let status: Status = lineSolve(p, fallback, fb);
  if (status === 'stuck' && !large) status = probe(p, fallback, fb);
  if (status === 'solved') return { grid: fallback, solved: true };
  // Search with the remaining global budget.
  const perPuzzle = large ? 150000 : 300000;
  const remaining = global.limit - global.work;
  if (remaining < 20000) return { grid: fallback, solved: false };
  const b: Budget = { work: 0, limit: Math.min(perPuzzle, remaining), out: false };
  const sol = search(p, b, !large, large ? 1500 : 100000);
  global.work += b.work;
  if (sol) return { grid: sol, solved: true };
  return { grid: fallback, solved: false };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
// Small puzzles first: bank the easy solves before the large ones spend budget.
puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height || (a.id < b.id ? -1 : 1));
const global: Budget = { work: 0, limit: 900000, out: false };
for (const { id, p } of puzzles) {
  const { grid } = solvePuzzle(p, global);
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
