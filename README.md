# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuzzally/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuzzally/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar: rank the Roblox games under 25,000 visits most likely to pass 100,000 visits within 30 days. A single-file Node.js program (stdlib only, no network) that reads one snapshot from `/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to `/output/<id>.out`.

## How it works

A logistic model scores every eligible game by its probability of breaking out, fitted on the 12 public practice snapshots and validated leave-one-snapshot-out. The features it learned to trust:

- **Clean growth, not spikes.** The log-slope of daily visits over the active window is the main signal, but one-day spikes that fade (last day far below the recent max, noisy log-trend residuals) are traps and get penalised. A despiking pass replaces single-day outliers before any slope is computed.
- **Staying power, capped.** Favorites share and session length help, but their effect saturates (capped at 0.10 and 22 minutes), so extreme values cannot dominate the ranking.
- **Age matters.** Games older than about 60 days essentially never break out.
- **New launches are lottery tickets.** Games with under 7 days of history get their own slope, level and staying-power features, and their base rate rises sharply in viral weeks.
- **The week kind is visible.** The median per-game drift (second half vs first half of the 14 days) and the share of established games with a positive slope separate quiet, normal and viral weeks from weeks where nothing broke out. In a nothing-broke-out week the program outputs an empty list, the only answer that passes those tests.

On top of the ranking, an expected-points policy chooses the list length (0-10): hidden breakout tests pay 6 points at bars 0.2 / 0.4 / 0.6, none-weeks pay 5 points for an empty list, so the policy maximises expected points over the breakout-count distribution implied by the week kind, not the raw DCG score.

## Practice results (leave-one-snapshot-out, honest estimate)

| case | kind | score | bar 0.4 |
| --- | --- | --- | --- |
| p01 | quiet | 0.235 | fail |
| p02 | quiet | 0.296 | fail |
| p03 | quiet | 0.765 | pass |
| p04 | normal | 0.601 | pass |
| p05 | quiet | 0.637 | pass |
| p06 | normal | 0.555 | pass |
| p07 | viral | 0.716 | pass |
| p08 | viral | 0.855 | pass |
| p09 | viral | 0.849 | pass |
| p10 | none | 1.000 | pass |
| p11 | none | 1.000 | pass |
| p12 | none | 1.000 | pass |

10 of 12 practice snapshots pass at bar 0.4 (12 of 12 at bar 0.2, 9 of 12 at bar 0.6), mean score 0.709. The brief's example scores 1.000. Quiet weeks with only 2 breakouts are the hard case: one of the two breakouts is usually a new launch or a flat game that only starts rising after the snapshot, which nothing in the data can show.

## Run it

```sh
node main.ts
```

Reads `$MAKEFUN_INPUT_DIR` (default `/input`) and writes `$MAKEFUN_OUTPUT_DIR` (default `/output`). Deterministic: two runs produce byte-identical output. Runs in about 0.25 s per case, well inside the 2 s cap.

---

<sub>Entered on [make.fun](https://make.fun/?ref=fsk7668w&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
