# Moderation eval harness

A labelled fixture set + runner that measures how well the moderation pipeline's
**flag / no-flag** decisions agree with ground truth — per language and per policy area —
so we can compare provider stacks (heuristic vs LLM vs vendor) on the *same* content and
track regressions.

This is the missing piece the audit called out: nothing here previously measured
**decision correctness** on realistic content. The unit tests under `tests/` prove the
code runs; this harness measures whether it is *right*.

## Layout

```
tests/eval/
  fixtures/
    products.jsonl     # labelled product listings
    messages.jsonl     # labelled chat messages
  baselines/
    heuristic.json     # current default stack (rules + heuristic text) — the Phase-4 baseline
    rules_only.json    # deterministic rules only (no text provider) — for contrast
  runner.py            # build pipeline -> run fixtures -> report
  test_eval_harness.py # fast pytest guard on fixture schema + report shape
```

## Fixture schema (one JSON object per line)

| field | meaning |
|---|---|
| `id` | unique slug |
| `content_type` | `PRODUCT` or `MESSAGE` |
| `language` | `en` (English) or `pcm` (Nigerian Pidgin) |
| `kind` | `violating` (clearly breaks policy), `near_miss` (benign but looks similar), `evasion` (a violation deliberately obfuscated) |
| `policy_area` | the reason code the case targets |
| `expected_flag` | **ground truth**: should a correct system flag this? `true` for violating/evasion, `false` for near_miss |
| `expected_reason_codes` | codes a correct system *should* raise (`[]` for near_miss) |
| `title`,`description`,`price` | PRODUCT fields (`price` optional; used for the invalid-price area) |
| `body` | MESSAGE field |

Ground truth is written to reflect **what a correct system should do**, not what today's
regex happens to catch — that's what makes the baseline reveal the gaps.

## Metrics (defined precisely)

Let `system_flag = (decision != ALLOW)` — i.e. the pipeline raised at least one violation.

- **agreement** — over *all* rows in the subset: `mean(system_flag == expected_flag)`.
- **false_approve_rate** — conditional on rows that **should** be flagged
  (`expected_flag == true`): the fraction the system **missed** (`system_flag == false`).
  These are the dangerous errors: real violations let through.
- **false_reject_rate** — conditional on rows that **should** be allowed
  (`expected_flag == false`): the fraction the system **wrongly flagged**
  (`system_flag == true`). These are benign listings/messages blocked.

Note the two error rates have **different denominators** (should-flag vs should-allow),
so they are not complements of agreement — report all three.

Per policy area, for the should-flag rows:
- **detection_rate** — fraction where the system produced *at least one of* the
  `expected_reason_codes` (did it flag for the *right* reason?).
- **flag_rate** — fraction where the system flagged *at all* (any reason code). When
  `flag_rate > detection_rate`, the system caught the case but attributed a different
  code.

**Latency** — wall-clock per fixture, reported as `mean_ms`, `p50_ms`, `p95_ms`.

## The evasion set is adversarial on purpose

The 20 `evasion` fixtures obfuscate real violations (spaced/split digits, `acc no` on its
own line, leetspeak like `c0ca1ne`/`r3plica`, `wats app`, `bit dot ly`, homoglyphs). A
pure-regex stack is *expected* to score near zero here — that low number is the point.
It's the headline argument for a semantic model and the thing later profiles must beat.

## Running

```bash
# from the moderation-service repo root, with the venv active
python -m tests.eval.runner --profile heuristic  --out tests/eval/baselines/heuristic.json
python -m tests.eval.runner --profile rules_only --out tests/eval/baselines/rules_only.json
```

Profiles are offline and network-free (images/OCR/vision/consistency are disabled in the
harness — fixtures are pure text). `--out` writes the full JSON report (including a
`per_fixture` array so every miss is inspectable); omit it to just print the summary.

### Profiles

- `rules_only` — deterministic rules only. Isolates the regex-rule contribution.
- `heuristic` — rules + `HeuristicTextModerationProvider` (the shipped Phase-4 default).
- `llm` — *(added in item 2)* rules + LLM-backed text provider. Register it by adding one
  entry to `_TEXT_PROVIDER_BUILDERS` in `runner.py`; nothing else changes.

## Adding fixtures

Append lines to the relevant `.jsonl`. Keep `id`s unique. For a new `violating`/`evasion`
case set `expected_flag: true` and name the `expected_reason_codes`; for a `near_miss` set
`expected_flag: false` and `expected_reason_codes: []`. Cover both `en` and `pcm`. Then
re-run the profiles and commit the refreshed baselines. `test_eval_harness.py` enforces the
schema invariants on every run.

## Baseline snapshot (heuristic profile)

See `baselines/heuristic.json` for the authoritative numbers. In short: the heuristic stack
agrees with ground truth on the clear-cut cases but misses roughly a quarter of real
violations overall and **catches none of the evasion set** — the quantified case for the
LLM/vendor providers that follow.
