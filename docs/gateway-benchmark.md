# Gateway benchmark with accounting switched on

Published gateway numbers usually measure bare overhead: logging and spend tracking are turned off. This benchmark measures Omniference with cost recording and usage logging on, and [OxideChat's gateway](https://github.com/NxtCore/OxideChat/blob/master/bench/README.md), which embeds Omniference, with cost recording, usage logging, budget reservation and rate limits on as well.

## Method

Everything is in [`examples/gateway_bench.rs`](../examples/gateway_bench.rs) and [`scripts/gateway-bench.sh`](../scripts/gateway-bench.sh):

```bash
RPS=300 DURATION=30 WARMUP=5 DELAY_MS=0 scripts/gateway-bench.sh
```

The script builds the example in release mode and starts three processes on loopback:

- **Fake upstream** (`gateway_bench upstream`): an OpenAI-compatible server answering `/v1/models` and `/v1/chat/completions`. Every reply has 24 prompt and 16 completion tokens. A JSON reply is one body. A streamed reply has seven SSE events: role, four text deltas, finish, usage, then `[DONE]`. `DELAY_MS` adds a fixed delay before each reply. It defaults to 0 so the result is the gateway's own cost.
- **Gateway** (`gateway_bench gateway`): `OmniferenceServer` with one `openai_compat` provider pointing at the fake upstream. The model has a price of USD 1 per 1M input tokens and USD 4 per 1M output tokens, so every request computes its cost.
- **Load generator** (`gateway_bench load`): open loop at a fixed rate. Request *i* is due at `start + i / RPS` and is sent then, whether or not earlier requests have finished. Latency runs from the moment a request was due until its body ends. A gateway that falls behind cannot hide its queue behind a waiting client (coordinated omission). The first `WARMUP` seconds are left out. A request counts as OK only with a 2xx status and, when streamed, a body that ends with `[DONE]`. Achieved RPS is the OK requests divided by the time from the first to the last completed request, so long replies do not count against it.

Hosts that benchmark closer to production (OxideChat's production profile does) can make both sides more realistic. These options are all off by default, and the results below use none of them:

- **Upstream `--tokens N --token-ms M`:** the upstream sends N text deltas M ms apart after `--delay-ms`, so a streamed reply stays open for as long as a real one. Its usage reports N completion tokens and a quarter of the request's message bytes as prompt tokens.
- **Load `--sizes-kb 1,4,16,64`:** requests cycle through bodies of these sizes, made of earlier conversation turns.
- **Load `--clients N --keys-file keys.txt`:** spreads requests round-robin over N clients. Each client has its own connection pool and its own source address (127.1.0.1 upwards, Linux only), so per-IP limits see separate callers, and uses key `i % keys`.
- **Load `--fresh-share F`:** that share of the clients keeps no idle connection, so each of their requests opens a new connection, including a TLS handshake.
- **Load `--ca ca.pem`:** trusts a bench certificate authority for `https` targets.
- **Load `--timeout S`:** the per-request timeout (default 30 s).

Each run sends one fixed chat request (`max_tokens: 16`) to three targets:

| Setup | What runs |
| --- | --- |
| `direct` | Load generator → fake upstream. This is the floor: the load generator's own cost and loopback. |
| `omniference-bare` | Through Omniference with the default cost sink, which only traces at `info` level and is filtered out. No bearer authentication. |
| `omniference-accounting` | Through Omniference with bearer authentication, `CostMiddleware` pricing every request, and a `QueuedCostSink` whose `AsyncCostSink` appends one JSON line per request (cost, usage, finish reason, time to first token) to a usage log with one `write` call each. The script checks that the log has one line per request sent. |

The gateway's overhead is its row minus the `direct` row of the same run.

Omniference has no budgets or rate limits of its own. Those are host features, measured in [OxideChat's benchmark](https://github.com/NxtCore/OxideChat/blob/master/bench/README.md). Both gateway modes run the server's concurrency cap (`ServerSecurityConfig::max_concurrent_requests`, set to 1024) and the logging middleware.

## Machine

One cloud VM: 4 vCPUs (Intel Xeon @ 2.30 GHz, one thread per core), 15 GB RAM, Linux 6.18, Rust 1.97, release build. The load generator, upstream and gateway share the 4 vCPUs. The script does not pin them to cores. The tables below come from one run each. Repeat runs on this VM moved the p50 by up to about 0.3 ms, so read smaller differences as noise.

## Results

All latencies are in milliseconds.

### 300 requests per second

| Setup | Reply | Target RPS | Achieved RPS | OK | Errors | p50 | p90 | p99 | p99.9 | max | First byte p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | json | 300 | 300.0 | 9000 | 0 | 1.31 | 1.86 | 2.21 | 3.01 | 7.81 | 1.31 |
| direct | stream | 300 | 300.0 | 9000 | 0 | 1.46 | 2.06 | 2.40 | 3.88 | 6.20 | 1.44 |
| omniference-bare | json | 300 | 300.0 | 9000 | 0 | 1.69 | 2.32 | 2.86 | 4.48 | 8.39 | 1.69 |
| omniference-bare | stream | 300 | 300.0 | 9000 | 0 | 1.95 | 2.61 | 3.16 | 4.18 | 5.54 | 1.71 |
| omniference-accounting | json | 300 | 300.0 | 9000 | 0 | 1.91 | 2.53 | 3.05 | 4.46 | 6.23 | 1.91 |
| omniference-accounting | stream | 300 | 300.0 | 9000 | 0 | 1.93 | 2.59 | 3.20 | 4.98 | 7.37 | 1.68 |

The usage log had 21,000 records for the 21,000 requests sent (warm-up included).

### 1000 requests per second

| Setup | Reply | Target RPS | Achieved RPS | OK | Errors | p50 | p90 | p99 | p99.9 | max | First byte p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | json | 1000 | 1000.0 | 30000 | 0 | 1.25 | 1.75 | 2.10 | 3.40 | 7.15 | 1.24 |
| direct | stream | 1000 | 1000.0 | 30000 | 0 | 1.70 | 2.21 | 2.70 | 4.47 | 10.04 | 1.68 |
| omniference-bare | json | 1000 | 1000.0 | 30000 | 0 | 1.04 | 1.68 | 2.10 | 3.45 | 6.38 | 1.04 |
| omniference-bare | stream | 1000 | 1000.0 | 30000 | 0 | 1.20 | 1.85 | 2.29 | 3.81 | 8.65 | 1.01 |
| omniference-accounting | json | 1000 | 1000.0 | 30000 | 0 | 1.91 | 2.49 | 2.95 | 4.36 | 7.18 | 1.91 |
| omniference-accounting | stream | 1000 | 1000.0 | 30000 | 0 | 2.06 | 2.70 | 3.28 | 5.11 | 7.14 | 1.87 |

The usage log had 70,000 records for the 70,000 requests sent.

### Reading the numbers

- With accounting on, Omniference adds 0.4–0.7 ms at p50 and 0.6–0.9 ms at p99 over `direct`, at 300 and at 1000 requests per second. No request failed and every request produced a usage record.
- The difference between bare and accounting is within the noise at 300 requests per second. At 1000 it is about 0.9 ms at p50. The bare rows at 1000 are faster than `direct`, which shows how large the noise is at this scale.
- These numbers cover the gateway alone. A real provider adds hundreds of milliseconds, and a host that writes usage to a database adds its own cost. See OxideChat's results.

## A bug the benchmark found

The first runs showed streamed replies through Omniference at about 42 ms p50, against 2 ms direct. `OmniferenceServer` accepted connections with Nagle's algorithm on. A stream is many small writes, and each write after the first waited for the client's delayed ACK, which is about 40 ms on Linux. `OmniferenceServer::run` and `serve_with_listener` now set `TCP_NODELAY` on every accepted connection through `omniference::server::no_delay`. Hosts that serve `OmniferenceServer::app()` with their own `axum::serve` should wrap their listener the same way, as `examples/embedded_axum.rs` does. Streamed p50 through Omniference fell from 42 ms to 2 ms.
