# Nonogram solver — make.fun bounty "Build the best nonogram solver, 2 December 2026"

One program (`main.ts`, Node 22, no dependencies) that answers all 10
instances of a set in one run.

## How it works

1. **Exact DP line solving** to a fixed point: for every row/column, the
   forward/backward DP weighs every placement of its blocks consistent with
   the known cells and settles the cells all placements agree on.
2. **Probing**: every unknown cell is tried both ways; a value that
   contradicts is ruled out, and cells both trials agree on are settled.
3. **Depth-first search**, branching on the line with the fewest exact
   placements (a whole line at a time), falling back to a single cell of the
   shortest line.
4. **Bounded local search** (simulated annealing + targeted min-conflicts
   repair) as a last resort for large puzzles the exact search cannot finish.

All budgets are counted in work units (line solves / search iterations),
never wall time, and all randomness is seeded from the puzzle itself — so
two executions write byte-identical outputs.

## Layout

- `main.ts` — the whole solver; this is the entrypoint the grader runs as
  `node /bot/main.ts`.
- `LICENSE` — MIT.

## Run locally (practice set from the kit)

```sh
MAKEFUN_INPUT_DIR=../kit/nonogram-solver-01-run-20261202-kit/practice/input \
MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```

## Measured results (local machine, Node 24)

| Set | Score | Time |
| --- | --- | --- |
| Practice set (kit) | 6000 / 10000 (i001–i006 solved) | ~20 s |
| Fresh set generated with the kit's own generator rules | 6000 / 10000 (i001–i006 solved) | ~20 s |
| House baseline `line-guess 1.0.0` on the practice set | 2000 / 10000 (i001, i003) | ~3 s |

The 60–70-a-side puzzles are not solved: on random planted grids of that
size, line solving + single-cell probing settle almost no cells, and the
search tree is far too large for the 60 s wall budget. The solver still
answers every instance in the stated format (unknown cells written `.`).

## Notes

- The `kit/` directory next to this entry is the competition kit downloaded
  from make.fun, kept only as a local reference for testing. It is **not**
  part of the entry; the entry is this directory alone (`main.ts` +
  `LICENSE` + this README, ~27 KB, far under the 1 MiB cap).
- Nothing was submitted to make.fun and no wallet or API key was used.
