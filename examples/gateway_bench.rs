//! Gateway benchmark: a fake OpenAI-compatible upstream, an Omniference gateway with accounting
//! switched on or off, and an open-loop load generator. Method and results: docs/gateway-benchmark.md.
//!
//! ```text
//! gateway_bench upstream --addr 127.0.0.1:4010 [--delay-ms 0] [--tokens 4] [--token-ms 0]
//! gateway_bench gateway  --addr 127.0.0.1:4020 --upstream http://127.0.0.1:4010 [--accounting true] [--usage-log usage.jsonl]
//! gateway_bench load     --url http://127.0.0.1:4020/api/openai-compatible/v1/chat/completions --model bench/bench-model
//!                        [--key KEY] [--rps 300] [--duration 30] [--warmup 5] [--stream false] [--label NAME] [--out result.json]
//!                        [--keys-file keys.txt] [--clients 1] [--fresh-share 0] [--sizes-kb 0] [--ca ca.pem] [--timeout 30]
//! ```

use axum::{
	Json,
	body::{Body, Bytes},
	response::{IntoResponse, Response},
	routing::{get, post},
};
use futures_util::StreamExt;
use omniference::{
	catalog::ModelPricing,
	middleware::cost::{AsyncCostSink, CostRecord, QueuedCostSink},
	server::{OmniferenceServer, ServerSecurityConfig},
	service::OmniferenceService,
	types::{ProviderConfig, ProviderEndpoint, ProviderKind},
};
use serde_json::{Value, json};
use std::{
	collections::BTreeMap,
	fs::File,
	io::Write,
	str::FromStr,
	sync::Arc,
	time::{Duration, Instant},
};

const PROVIDER: &str = "bench";
const MODEL: &str = "bench-model";
const GATEWAY_KEY: &str = "bench-gateway-key";
const PROMPT_TOKENS: u32 = 24;
const COMPLETION_TOKENS: u32 = 16;
const WORDS: [&str; 4] = ["Hello", " from", " the", " bench."];

struct Args(BTreeMap<String, String>);

impl Args {
	fn parse(raw: impl Iterator<Item = String>) -> anyhow::Result<Self> {
		let raw: Vec<String> = raw.collect();
		if !raw.len().is_multiple_of(2) {
			anyhow::bail!("arguments come in pairs: --name value");
		}
		let mut args = BTreeMap::new();
		for pair in raw.chunks(2) {
			let name = pair[0].strip_prefix("--").ok_or_else(|| anyhow::anyhow!("expected --name, got {}", pair[0]))?;
			args.insert(name.to_string(), pair[1].clone());
		}
		Ok(Self(args))
	}

	fn get<T: FromStr>(&self, name: &str, default: T) -> anyhow::Result<T> {
		match self.0.get(name) {
			Some(value) => value.parse().map_err(|_| anyhow::anyhow!("invalid --{name}: {value}")),
			None => Ok(default),
		}
	}

	fn string(&self, name: &str, default: &str) -> String {
		self.0.get(name).cloned().unwrap_or_else(|| default.to_string())
	}
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
	tracing_subscriber::fmt()
		.with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()))
		.init();
	let mut raw = std::env::args().skip(1);
	let command = raw.next().unwrap_or_default();
	let args = Args::parse(raw)?;
	match command.as_str() {
		"upstream" => upstream(&args).await,
		"gateway" => gateway(&args).await,
		"load" => load(&args).await,
		_ => anyhow::bail!("usage: gateway_bench upstream|gateway|load [--name value ...]"),
	}
}

/// How the fake upstream answers: `delay` before the first event, then `tokens` text deltas
/// `token_gap` apart (the four bench words when `tokens` is 0).
#[derive(Clone, Copy)]
struct Pacing {
	delay: Duration,
	tokens: u32,
	token_gap: Duration,
}

async fn upstream(args: &Args) -> anyhow::Result<()> {
	let pacing = Pacing {
		delay: Duration::from_millis(args.get("delay-ms", 0)?),
		tokens: args.get("tokens", 0)?,
		token_gap: Duration::from_millis(args.get("token-ms", 0)?),
	};
	let app = axum::Router::new()
		.route(
			"/v1/models",
			get(|| async { Json(json!({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": PROVIDER}]})) }),
		)
		.route("/v1/chat/completions", post(move |Json(body): Json<Value>| completion(body, pacing)));
	let listener = tokio::net::TcpListener::bind(args.string("addr", "127.0.0.1:4010")).await?;
	axum::serve(omniference::server::no_delay(listener), app).await?;
	Ok(())
}

async fn completion(body: Value, pacing: Pacing) -> Response {
	let words: Vec<&str> = if pacing.tokens == 0 {
		WORDS.to_vec()
	} else {
		vec![" token"; pacing.tokens as usize]
	};
	let completion_tokens = if pacing.tokens == 0 { COMPLETION_TOKENS } else { pacing.tokens };
	let prompt_tokens = PROMPT_TOKENS.max(u32::try_from(body["messages"].to_string().len() / 4).unwrap_or(u32::MAX));
	let usage = json!({"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens});
	if body["stream"].as_bool() != Some(true) {
		tokio::time::sleep(pacing.delay + pacing.token_gap * words.len() as u32).await;
		return Json(json!({
			"id": "chatcmpl-bench",
			"object": "chat.completion",
			"created": 0,
			"model": MODEL,
			"choices": [{"index": 0, "message": {"role": "assistant", "content": words.concat()}, "finish_reason": "stop"}],
			"usage": usage,
		}))
		.into_response();
	}
	let chunk = |choices: Value, usage: Value| {
		let chunk = json!({"id": "chatcmpl-bench", "object": "chat.completion.chunk", "created": 0, "model": MODEL, "choices": choices, "usage": usage});
		Bytes::from(format!("data: {chunk}\n\n"))
	};
	let mut events = vec![(
		pacing.delay,
		chunk(
			json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]),
			Value::Null,
		),
	)];
	events.extend(words.iter().map(|word| {
		(
			pacing.token_gap,
			chunk(json!([{"index": 0, "delta": {"content": word}, "finish_reason": null}]), Value::Null),
		)
	}));
	events.push((Duration::ZERO, chunk(json!([{"index": 0, "delta": {}, "finish_reason": "stop"}]), Value::Null)));
	events.push((Duration::ZERO, chunk(json!([]), usage)));
	events.push((Duration::ZERO, Bytes::from_static(b"data: [DONE]\n\n")));
	let events = futures_util::stream::iter(events).then(|(wait, bytes)| async move {
		if !wait.is_zero() {
			tokio::time::sleep(wait).await;
		}
		Ok::<_, std::convert::Infallible>(bytes)
	});
	([("content-type", "text/event-stream")], Body::from_stream(events)).into_response()
}

/// Appends one JSON line per cost record, one `write` call each, like a host writing a usage row per request.
struct UsageLog(File);

#[async_trait::async_trait]
impl AsyncCostSink for UsageLog {
	async fn record(&self, record: CostRecord) {
		let line = json!({
			"provider": record.provider,
			"model": record.model,
			"finalization": format!("{:?}", record.finalization),
			"cost": record.cost.total,
			"usage": record.usage,
			"finish_reason": record.finish_reason.map(|reason| format!("{reason:?}")),
			"ttft_ms": record.time_to_first_token.map(|ttft| ttft.as_secs_f64() * 1000.0),
		});
		if let Err(error) = (&self.0).write_all(format!("{line}\n").as_bytes()) {
			tracing::error!(%error, "usage log write failed");
		}
	}
}

async fn gateway(args: &Args) -> anyhow::Result<()> {
	let accounting = args.get("accounting", true)?;
	let service = if accounting {
		let log = File::options().create(true).append(true).open(args.string("usage-log", "usage.jsonl"))?;
		OmniferenceService::with_cost_sink(QueuedCostSink::spawn(Arc::new(UsageLog(log))))
	} else {
		OmniferenceService::new()
	};
	let pricing = ModelPricing {
		input: 1.0,
		output: 4.0,
		..Default::default()
	};
	service.catalog().set_pricing_override(PROVIDER, MODEL, pricing).await;
	let security = ServerSecurityConfig {
		bearer_token: accounting.then(|| GATEWAY_KEY.to_string()),
		max_concurrent_requests: 1024,
		..Default::default()
	};
	let mut server = OmniferenceServer::with_service(service).with_security_config(security);
	server
		.add_provider(ProviderConfig {
			name: PROVIDER.to_string(),
			endpoint: ProviderEndpoint {
				kind: ProviderKind::OpenAICompat,
				base_url: args.string("upstream", "http://127.0.0.1:4010"),
				api_key: Some("upstream-key".to_string()),
				extra_headers: BTreeMap::new(),
				timeout: Some(30_000),
				reported_cost: None,
				protocols: Vec::new(),
				paths: Default::default(),
				chat_protocol: None,
				options: Default::default(),
			},
			enabled: true,
			catalog_provider_slug: None,
			profile: None,
			resolved_profile: None,
		})
		.await
		.map_err(|error| anyhow::anyhow!(error))?;
	server.run(&args.string("addr", "127.0.0.1:4020")).await
}

struct Sample {
	measured: bool,
	scheduled: Duration,
	latency: Duration,
	first_byte: Option<Duration>,
	outcome: Result<(), String>,
}

/// Request bodies of the given sizes in KiB, filled with earlier conversation turns; `0` is one short message.
fn bodies(args: &Args, stream: bool) -> anyhow::Result<Vec<Bytes>> {
	let model = args.string("model", "bench/bench-model");
	args.string("sizes-kb", "0")
		.split(',')
		.map(|size| {
			let size: usize = size.trim().parse().map_err(|_| anyhow::anyhow!("invalid --sizes-kb: {size}"))?;
			let mut messages = Vec::new();
			let turn = "The benchmark sends earlier turns of a conversation, like a chat client or a coding agent does. ".repeat(20);
			while messages.iter().map(|message: &Value| message.to_string().len()).sum::<usize>() < size * 1024 {
				let role = if messages.len() % 2 == 0 { "user" } else { "assistant" };
				messages.push(json!({"role": role, "content": turn}));
			}
			if messages.len() % 2 == 1 {
				messages.push(json!({"role": "assistant", "content": "Understood."}));
			}
			messages.push(json!({"role": "user", "content": "Say hello to the benchmark."}));
			Ok(Bytes::from(
				json!({"model": model, "messages": messages, "max_tokens": COMPLETION_TOKENS, "stream": stream}).to_string(),
			))
		})
		.collect()
}

/// One client per simulated caller: with `--clients` above 1 each sends from its own loopback address
/// (127.1.0.1 upwards, Linux only), so per-IP limits see separate callers, and a `--fresh-share` of them
/// keep no idle connection, so each of their requests opens a new connection (and TLS session).
fn clients(args: &Args) -> anyhow::Result<Vec<reqwest::Client>> {
	let count: u32 = args.get("clients", 1)?;
	let fresh_share: f64 = args.get("fresh-share", 0.0)?;
	let timeout = Duration::from_secs_f64(args.get("timeout", 30.0)?);
	let ca = match args.0.get("ca") {
		Some(path) => Some(reqwest::Certificate::from_pem(&std::fs::read(path)?)?),
		None => None,
	};
	(0..count.max(1))
		.map(|i| {
			let mut builder = reqwest::Client::builder().timeout(timeout);
			if count > 1 {
				builder = builder.local_address(std::net::IpAddr::V4(std::net::Ipv4Addr::from(u32::from(std::net::Ipv4Addr::new(127, 1, 0, 1)) + i)));
			}
			if f64::from(i) < f64::from(count) * fresh_share {
				builder = builder.pool_max_idle_per_host(0);
			}
			if let Some(ca) = &ca {
				builder = builder.add_root_certificate(ca.clone());
			}
			Ok(builder.build()?)
		})
		.collect()
}

async fn load(args: &Args) -> anyhow::Result<()> {
	let url = args.string("url", "http://127.0.0.1:4020/api/openai-compatible/v1/chat/completions");
	let keys: Vec<String> = match args.0.get("keys-file") {
		Some(path) => std::fs::read_to_string(path)?.lines().filter(|line| !line.is_empty()).map(str::to_string).collect(),
		None => vec![args.string("key", GATEWAY_KEY)],
	};
	let rps: f64 = args.get("rps", 300.0)?;
	let duration = Duration::from_secs_f64(args.get("duration", 30.0)?);
	let warmup = Duration::from_secs_f64(args.get("warmup", 5.0)?);
	let stream: bool = args.get("stream", false)?;
	if rps <= 0.0 || keys.is_empty() {
		anyhow::bail!("--rps must be positive and --keys-file must list a key");
	}
	let bodies = bodies(args, stream)?;
	let clients = clients(args)?;
	let period = Duration::from_secs_f64(1.0 / rps);
	let warm = (warmup.as_secs_f64() * rps).round() as u32;
	let total = warm + (duration.as_secs_f64() * rps).round() as u32;
	let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
	let start = Instant::now() + Duration::from_millis(100);
	for i in 0..total {
		let scheduled = start + period * i;
		tokio::time::sleep_until(scheduled.into()).await;
		let caller = i as usize % clients.len();
		let request = clients[caller]
			.post(&url)
			.bearer_auth(&keys[caller % keys.len()])
			.header("content-type", "application/json")
			.body(bodies[i as usize % bodies.len()].clone());
		let sender = sender.clone();
		tokio::spawn(async move {
			let (first_byte, outcome) = send(request, scheduled, stream).await;
			let _ = sender.send(Sample {
				measured: i >= warm,
				scheduled: scheduled - start,
				latency: scheduled.elapsed(),
				first_byte,
				outcome,
			});
		});
	}
	drop(sender);
	let mut samples = Vec::with_capacity(total as usize);
	while let Some(sample) = receiver.recv().await {
		if sample.measured {
			samples.push(sample);
		}
	}
	let report = report(&samples, rps, stream);
	eprintln!("{}", serde_json::to_string_pretty(&report)?);
	if let Some(path) = args.0.get("out") {
		std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
	}
	println!("{}", row(&args.string("label", &url), &report));
	Ok(())
}

/// Latency counts from the moment a request was due, not when it went out, so a slow gateway
/// cannot hide queueing behind a client that waits (coordinated omission).
async fn send(request: reqwest::RequestBuilder, scheduled: Instant, stream: bool) -> (Option<Duration>, Result<(), String>) {
	let response = match request.send().await {
		Ok(response) => response,
		Err(error) => return (None, Err(if error.is_timeout() { "timeout".into() } else { "connect".into() })),
	};
	let status = response.status();
	let mut body = response.bytes_stream();
	let mut first_byte = None;
	let mut received = Vec::new();
	while let Some(chunk) = body.next().await {
		match chunk {
			Ok(chunk) => {
				first_byte.get_or_insert_with(|| scheduled.elapsed());
				received.extend_from_slice(&chunk);
			}
			Err(_) => return (first_byte, Err("body".into())),
		}
	}
	let outcome = if !status.is_success() {
		Err(status.as_u16().to_string())
	} else if stream && !received.windows(6).any(|window| window == b"[DONE]") {
		Err("incomplete_stream".into())
	} else {
		Ok(())
	};
	(first_byte, outcome)
}

fn percentile(sorted: &[Duration], quantile: f64) -> f64 {
	if sorted.is_empty() {
		return f64::NAN;
	}
	let index = ((sorted.len() as f64 * quantile).ceil() as usize).clamp(1, sorted.len()) - 1;
	sorted[index].as_secs_f64() * 1000.0
}

fn report(samples: &[Sample], rps: f64, stream: bool) -> Value {
	let mut latencies: Vec<Duration> = samples.iter().filter(|sample| sample.outcome.is_ok()).map(|sample| sample.latency).collect();
	let mut first_bytes: Vec<Duration> = samples
		.iter()
		.filter(|sample| sample.outcome.is_ok())
		.filter_map(|sample| sample.first_byte)
		.collect();
	latencies.sort();
	first_bytes.sort();
	let mut errors = BTreeMap::<String, u32>::new();
	for sample in samples {
		if let Err(kind) = &sample.outcome {
			*errors.entry(kind.clone()).or_default() += 1;
		}
	}
	let first = samples.iter().map(|sample| sample.scheduled + sample.latency).min().unwrap_or_default();
	let last = samples.iter().map(|sample| sample.scheduled + sample.latency).max().unwrap_or_default();
	let window = (last - first).as_secs_f64();
	let mean = latencies.iter().sum::<Duration>().as_secs_f64() * 1000.0 / latencies.len().max(1) as f64;
	json!({
		"stream": stream,
		"target_rps": rps,
		"achieved_rps": if window > 0.0 { latencies.len() as f64 / window } else { 0.0 },
		"requests": samples.len(),
		"ok": latencies.len(),
		"errors": errors,
		"latency_ms": {
			"mean": mean,
			"p50": percentile(&latencies, 0.50),
			"p90": percentile(&latencies, 0.90),
			"p99": percentile(&latencies, 0.99),
			"p99_9": percentile(&latencies, 0.999),
			"max": percentile(&latencies, 1.0),
		},
		"first_byte_ms": {"p50": percentile(&first_bytes, 0.50), "p99": percentile(&first_bytes, 0.99)},
	})
}

fn row(label: &str, report: &Value) -> String {
	let ms = |section: &str, key: &str| format!("{:.2}", report[section][key].as_f64().unwrap_or(f64::NAN));
	let errors = report["requests"].as_u64().unwrap_or(0) - report["ok"].as_u64().unwrap_or(0);
	format!(
		"| {label} | {} | {:.0} | {:.1} | {} | {errors} | {} | {} | {} | {} | {} | {} |",
		if report["stream"].as_bool() == Some(true) { "stream" } else { "json" },
		report["target_rps"].as_f64().unwrap_or(0.0),
		report["achieved_rps"].as_f64().unwrap_or(0.0),
		report["ok"],
		ms("latency_ms", "p50"),
		ms("latency_ms", "p90"),
		ms("latency_ms", "p99"),
		ms("latency_ms", "p99_9"),
		ms("latency_ms", "max"),
		ms("first_byte_ms", "p50"),
	)
}
