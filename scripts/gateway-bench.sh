#!/usr/bin/env bash
# Gateway benchmark (docs/gateway-benchmark.md): the fake upstream alone, then Omniference bare and
# with accounting, each with JSON and streamed replies at a fixed request rate.
#   RPS=300 DURATION=30 WARMUP=5 DELAY_MS=0 scripts/gateway-bench.sh
set -euo pipefail
cd "$(dirname "$0")/.."

RPS=${RPS:-300}
DURATION=${DURATION:-30}
WARMUP=${WARMUP:-5}
DELAY_MS=${DELAY_MS:-0}
OUT=${OUT:-target/gateway-bench}
UPSTREAM=127.0.0.1:4010
GATEWAY=127.0.0.1:4020
export OMNIFERENCE_OFFLINE=1 RUST_LOG=${RUST_LOG:-warn}

cargo build --release --example gateway_bench
BIN=target/release/examples/gateway_bench
mkdir -p "$OUT" && rm -f "$OUT"/{direct,omniference-accounting,omniference-bare}-{false,true}.json "$OUT/usage.jsonl" "$OUT/results.md"
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT

wait_for() {
	for _ in $(seq 100); do curl -s -o /dev/null "$1" && return; sleep 0.1; done
	echo "no answer from $1" >&2 && exit 1
}

load() {
	local label=$1 url=$2 model=$3 stream=$4
	"$BIN" load --url "$url" --model "$model" --rps "$RPS" --duration "$DURATION" --warmup "$WARMUP" --stream "$stream" \
		--label "$label" --out "$OUT/$label-$stream.json" 2>/dev/null | tee -a "$OUT/results.md"
}

{
	echo "Target $RPS RPS for ${DURATION}s after ${WARMUP}s warm-up, upstream delay ${DELAY_MS} ms. Latency in ms from the moment each request was due."
	echo
	echo "| Setup | Reply | Target RPS | Achieved RPS | OK | Errors | p50 | p90 | p99 | p99.9 | max | First byte p50 |"
	echo "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
} >"$OUT/results.md"

"$BIN" upstream --addr "$UPSTREAM" --delay-ms "$DELAY_MS" & PIDS+=($!)
wait_for "http://$UPSTREAM/v1/models"
for stream in false true; do load direct "http://$UPSTREAM/v1/chat/completions" bench-model "$stream"; done

for accounting in false true; do
	label=$([ "$accounting" = true ] && echo omniference-accounting || echo omniference-bare)
	"$BIN" gateway --addr "$GATEWAY" --upstream "http://$UPSTREAM" --accounting "$accounting" --usage-log "$OUT/usage.jsonl" & PIDS+=($!)
	wait_for "http://$GATEWAY/health"
	for stream in false true; do load "$label" "http://$GATEWAY/api/openai-compatible/v1/chat/completions" bench/bench-model "$stream"; done
	kill "${PIDS[-1]}" && wait "${PIDS[-1]}" 2>/dev/null || true
done

echo
sent=$(awk -v r="$RPS" -v d="$DURATION" -v w="$WARMUP" 'BEGIN { printf "%d", 2 * (int(w * r + 0.5) + int(d * r + 0.5)) }')
echo "Usage records written with accounting: $(wc -l <"$OUT/usage.jsonl") of $sent requests sent (warm-up included)" | tee -a "$OUT/results.md"
echo "Results: $OUT/results.md"
