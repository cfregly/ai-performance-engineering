# Serving trace analysis

Use `aisp tools serving-trace` to check latency targets on a recorded workload.
Add `--graded` when you have independent answer grades and want to count correct
answers that arrived on time. The [analyzer](serving_trace.py) works offline.

## Input and timing

Write one JSON object per attempt with a unique `request_id`, `arrival_s`,
`token_timestamps_s`, `finish_s` and `status` (`completed`, `failed` or
`cancelled`). Use the same clock and finite, ordered timestamps in seconds.
Give each retry its own ID. Keep each run, serving arm and repeat separate.

For the [serving comparison lab](../../labs/serving_comparison/README.md), use
the `serving_trace.requests` rows from one iteration in `summary.json`. The
lab's input prompts and raw event files use different schemas. Keep the event
grouping fields when exporting. For example, from `code/` you can analyze the
first iteration with these commands.

```bash
jq -c '.iterations[0].serving_trace.requests[]' summary.json > requests.jsonl
python -m cli.aisp tools serving-trace -- --trace requests.jsonl --ttft-ms 250 --tpot-ms 50 --max-itl-ms 100 --output metrics.json
```

Time to first token (TTFT) runs from arrival to the first observed token.
Time per output token (TPOT) averages the gaps between consecutive tokens.
The maximum inter-token latency (ITL) catches a stall hidden by the mean.
A single-token completion has no gaps and can qualify on TTFT alone.

When `max_token_ids_per_sse_event` exceeds one or `token_timing_scope` is
`observed_chunk_event_only`, the stream gives one timestamp for a group of
tokens. The report retains TTFT and token counts, sets TPOT and maximum ITL
to null and excludes the request from SLO goodput. Equal timestamps alone
do not establish grouping. Contradictory timing metadata fails validation.

Goodput counts completed attempts meeting every configured latency target
over the interval from earliest arrival to latest finish. Failed and cancelled
attempts stay in the attainment denominator. Their emitted tokens still count
toward throughput. The default report retains request rows and source fields,
recalculating derived metrics. Use `--summary-only` to print aggregates without
rows. It cannot be combined with `--output`.

## Cost per correct answer

These three illustrative attempts cost $0.06 in total. One correct answer
arrived on time. The second was correct but stalled. The last failed.

```jsonl
{"request_id":"a","arrival_s":0,"token_timestamps_s":[0.1,0.125],"finish_s":0.2,"status":"completed","grader_id":"exact-v1","answer_correct":true,"charged_usd":0.02}
{"request_id":"b","arrival_s":0,"token_timestamps_s":[0.1,0.8],"finish_s":1,"status":"completed","grader_id":"exact-v1","answer_correct":true,"charged_usd":0.03}
{"request_id":"c","arrival_s":0,"token_timestamps_s":[],"finish_s":0.4,"status":"failed","charged_usd":0.01}
```

Save them as `graded.jsonl` and run the following command.

```bash
python -m cli.aisp tools serving-trace -- --trace graded.jsonl --ttft-ms 250 --tpot-ms 50 --graded --summary-only
```

The `graded` section reports two correct answers at $0.03 each and one
correct answer meeting the latency targets at $0.06. The latter gives
one correct, on-time answer per second. Both prices include charges for
wrong, late, failed and cancelled attempts.

- Supply a boolean `answer_correct` and the same nonempty `grader_id` for
  every completion. Keep the grader version, request, output and billing
  evidence together. The analyzer trusts these inputs. Agreement between
  engines alone cannot establish answer quality.
- Supply the observed `charged_usd` for every attempt. An explicit zero counts.
  A missing or null charge increments `missing_charges` and leaves the total
  and both prices null. Each price is also null when its denominator is zero.
  The analyzer never substitutes a list price or estimates a charge from token counts.
- MCP `tools_diagnostics` requires `--summary-only` for analysis. The aggregate
  retains the grader ID, so choose a non-sensitive label.

For background on the limits of average latency metrics, see Amey Agrawal
and colleagues' [Etalon](https://arxiv.org/abs/2407.07000). Keep raw request
observations separate from GPU events, kernel traces and aggregate histograms.
