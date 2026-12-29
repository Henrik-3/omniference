use crate::catalog::{Catalog, CostSkip, PricingLookup, UsageBreakdown, compute_cost};
use crate::middleware::{ChatStream, Middleware, RequestHandler};
use crate::stream::{CostDetails, FinishReason, StreamEvent};
use crate::types::ChatRequestIR;
use async_trait::async_trait;
use futures_util::StreamExt;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};
use tokio_util::sync::CancellationToken;

pub struct CostMiddleware {
	catalog: Arc<Catalog>,
	sink: Arc<dyn CostSink>,
}

impl CostMiddleware {
	pub fn new(catalog: Arc<Catalog>) -> Self {
		Self {
			catalog,
			sink: tracing_cost_sink(),
		}
	}

	pub fn with_sink(catalog: Arc<Catalog>, sink: Arc<dyn CostSink>) -> Self {
		Self { catalog, sink }
	}
}

#[derive(Clone, Copy, Debug)]
pub enum CostFinalization {
	ProviderReported,
	Done,
	Error,
	EndOfStream,
	Dropped,
}

pub trait CostSink: Send + Sync {
	fn terminal_usage(&self, _finalization: CostFinalization, _metadata: &BTreeMap<String, String>, _usage: &UsageBreakdown) {}
	/// Must return quickly and must not perform blocking I/O. Wrap asynchronous
	/// persistence with `QueuedCostSink`.
	fn record(&self, provider: &str, model: &str, cost: &CostDetails, finalization: CostFinalization);

	fn record_with_context(&self, record: &CostRecord) {
		self.record(&record.provider, &record.model, &record.cost, record.finalization);
	}

	fn record_usage(&self, _record: &CostRecord) {}
}

#[derive(Clone, Debug)]
pub struct CostRecord {
	pub provider: String,
	pub model: String,
	pub cost: CostDetails,
	pub finalization: CostFinalization,
	pub metadata: BTreeMap<String, String>,
	pub usage: UsageBreakdown,
	pub finish_reason: Option<FinishReason>,
	pub time_to_first_token: Option<Duration>,
	/// When the request started. Catalog prices are resolved at this time, not at completion.
	pub started_at: SystemTime,
	/// The service tier used for pricing: the one the provider reported, else the one requested
	/// (`auto` is ignored).
	pub service_tier: Option<String>,
}

#[async_trait::async_trait]
pub trait AsyncCostSink: Send + Sync + 'static {
	async fn record(&self, record: CostRecord);

	async fn terminal_usage(&self, _finalization: CostFinalization, _metadata: &BTreeMap<String, String>, _usage: &UsageBreakdown) {}
}

enum CostSinkMessage {
	Record(CostRecord),
	TerminalUsage {
		finalization: CostFinalization,
		metadata: BTreeMap<String, String>,
		usage: UsageBreakdown,
	},
	Shutdown,
}

pub struct QueuedCostSink {
	sender: tokio::sync::mpsc::UnboundedSender<CostSinkMessage>,
	closed: AtomicBool,
	drained: Arc<AtomicBool>,
	finished: CancellationToken,
}

/// The cost sink's worker stopped (a panic in the `AsyncCostSink`, or the runtime shut down)
/// before it had handed every queued message to the `AsyncCostSink`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("asynchronous cost sink stopped before every queued message was recorded")]
pub struct CostSinkStopped;

impl QueuedCostSink {
	pub fn spawn(sink: Arc<dyn AsyncCostSink>) -> Arc<dyn CostSink> {
		Self::start(sink)
	}

	/// Like `spawn`, but keeps the concrete type so the host can call `shutdown`.
	pub fn start(sink: Arc<dyn AsyncCostSink>) -> Arc<Self> {
		let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
		let finished = CancellationToken::new();
		let worker_finished = finished.clone().drop_guard();
		let drained = Arc::new(AtomicBool::new(false));
		let worker_drained = drained.clone();
		tokio::spawn(async move {
			let _finished = worker_finished;
			while let Some(message) = receiver.recv().await {
				match message {
					CostSinkMessage::Record(record) => sink.record(record).await,
					CostSinkMessage::TerminalUsage { finalization, metadata, usage } => sink.terminal_usage(finalization, &metadata, &usage).await,
					CostSinkMessage::Shutdown => receiver.close(),
				}
			}
			worker_drained.store(true, Ordering::Release);
		});
		Arc::new(Self {
			sender,
			closed: AtomicBool::new(false),
			drained,
			finished,
		})
	}

	/// Stops accepting messages and waits until every message queued before has been handed
	/// to the `AsyncCostSink`. Messages sent from the moment it is called are logged and dropped,
	/// so call it only once every response body and stream has been dropped: `CostMiddleware`
	/// records a dropped stream's cost when it drops.
	///
	/// # Errors
	///
	/// `CostSinkStopped` when the worker ended before draining the queue; every call, also one
	/// made after the worker ended, returns the same result.
	pub async fn shutdown(&self) -> Result<(), CostSinkStopped> {
		self.closed.store(true, Ordering::Release);
		let _ = self.sender.send(CostSinkMessage::Shutdown);
		self.finished.cancelled().await;
		if self.drained.load(Ordering::Acquire) { Ok(()) } else { Err(CostSinkStopped) }
	}

	fn send(&self, message: CostSinkMessage) -> bool {
		!self.closed.load(Ordering::Acquire) && self.sender.send(message).is_ok()
	}
}

impl CostSink for QueuedCostSink {
	fn terminal_usage(&self, finalization: CostFinalization, metadata: &BTreeMap<String, String>, usage: &UsageBreakdown) {
		let message = CostSinkMessage::TerminalUsage {
			finalization,
			metadata: metadata.clone(),
			usage: usage.clone(),
		};
		if !self.send(message) {
			tracing::error!("asynchronous cost sink stopped before terminal usage could be recorded");
		}
	}

	fn record(&self, provider: &str, model: &str, cost: &CostDetails, finalization: CostFinalization) {
		self.record_with_context(&CostRecord {
			provider: provider.to_string(),
			model: model.to_string(),
			cost: cost.clone(),
			finalization,
			metadata: BTreeMap::new(),
			usage: UsageBreakdown::default(),
			finish_reason: None,
			time_to_first_token: None,
			started_at: SystemTime::now(),
			service_tier: None,
		});
	}

	fn record_with_context(&self, record: &CostRecord) {
		if !self.send(CostSinkMessage::Record(record.clone())) {
			tracing::error!(provider = %record.provider, model = %record.model, "asynchronous cost sink stopped before cost could be recorded");
		}
	}

	fn record_usage(&self, record: &CostRecord) {
		self.record_with_context(record);
	}
}

struct TracingCostSink;

pub(crate) fn tracing_cost_sink() -> Arc<dyn CostSink> {
	Arc::new(TracingCostSink)
}

impl CostSink for TracingCostSink {
	fn record(&self, provider: &str, model: &str, cost: &CostDetails, finalization: CostFinalization) {
		tracing::info!(provider, model, total = cost.total, ?finalization, "request cost finalized");
	}
}

struct CostFinalizer {
	provider: String,
	model: String,
	pricing: PricingLookup,
	usage: UsageBreakdown,
	metadata: BTreeMap<String, String>,
	saw_usage: bool,
	finalized: bool,
	usage_finalized: bool,
	provider_cost: Option<CostDetails>,
	finish_reason: Option<FinishReason>,
	saw_tool_call: bool,
	started: Instant,
	started_at: SystemTime,
	service_tier: Option<String>,
	time_to_first_token: Option<Duration>,
	image_tokens: Option<u32>,
	sink: Arc<dyn CostSink>,
}

impl CostFinalizer {
	fn observe(&mut self, event: &StreamEvent) {
		match event {
			StreamEvent::Tokens { input, output } => {
				self.usage.input_tokens = *input;
				self.usage.output_tokens = *output;
				self.saw_usage = true;
			}
			StreamEvent::WebSearches { count } => self.usage.searches = *count,
			StreamEvent::OpenAIMetadata {
				service_tier,
				prompt_tokens_details,
				completion_tokens_details,
				..
			} => {
				if let Some(tier) = service_tier {
					self.service_tier = Some(tier.clone());
				}
				if let Some(details) = prompt_tokens_details {
					self.usage.cached_input_tokens = details.cached_tokens;
					self.usage.input_audio_tokens = details.audio_tokens;
					self.usage.cache_write_tokens = details.cache_write_tokens;
					self.usage.cache_write_1h_tokens = details.cache_write_1h_tokens;
				}
				if let Some(details) = completion_tokens_details {
					self.usage.reasoning_tokens = details.reasoning_tokens;
					self.usage.output_audio_tokens = details.audio_tokens;
					self.image_tokens = details.image_tokens;
				}
			}
			StreamEvent::Finish { reason } => self.finish_reason = Some(*reason),
			StreamEvent::Cost { cost } if self.provider_cost.is_none() => self.provider_cost = Some(cost.clone()),
			StreamEvent::ToolCallStart { .. } => {
				self.saw_tool_call = true;
				self.mark_first_token();
			}
			StreamEvent::TextDelta { content } | StreamEvent::ReasoningDelta { content } | StreamEvent::RefusalDelta { content } if !content.is_empty() => {
				self.mark_first_token();
			}
			StreamEvent::ReasoningBlock { .. } => self.mark_first_token(),
			_ => {}
		}
	}

	fn mark_first_token(&mut self) {
		if self.time_to_first_token.is_none() {
			self.time_to_first_token = Some(self.started.elapsed());
		}
	}

	fn resolved_finish_reason(&self, finalization: CostFinalization) -> Option<FinishReason> {
		match finalization {
			CostFinalization::Done | CostFinalization::ProviderReported => {
				self.finish_reason
					.or(Some(if self.saw_tool_call { FinishReason::ToolCalls } else { FinishReason::Stop }))
			}
			_ => self.finish_reason,
		}
	}

	fn build_record(&self, cost: CostDetails, finalization: CostFinalization, terminal: CostFinalization) -> CostRecord {
		CostRecord {
			provider: self.provider.clone(),
			model: self.model.clone(),
			cost,
			finalization,
			metadata: self.metadata.clone(),
			usage: self.usage.clone(),
			finish_reason: self.resolved_finish_reason(terminal),
			time_to_first_token: self.time_to_first_token,
			started_at: self.started_at,
			service_tier: self.service_tier.clone(),
		}
	}

	/// Only image models price text apart, so other models' records leave the split out.
	fn split_text_output(&mut self) {
		let (Some(image_tokens), PricingLookup::Found(pricing)) = (self.image_tokens, &self.pricing) else {
			return;
		};
		let input_tokens = self.usage.input_tokens.saturating_sub(self.usage.input_audio_tokens);
		let rates = pricing.resolve(input_tokens, self.started_at, self.service_tier.as_deref());
		if rates.optional.output_text.is_some() {
			let other_tokens = image_tokens.saturating_add(self.usage.output_audio_tokens);
			self.usage.output_text_tokens = self.usage.output_tokens.saturating_sub(other_tokens);
		}
	}

	fn compute_and_record(&mut self, finalization: CostFinalization, require_usage: bool) -> Option<CostDetails> {
		if self.saw_usage && !self.usage_finalized {
			self.split_text_output();
			self.sink.terminal_usage(finalization, &self.metadata, &self.usage);
			self.usage_finalized = true;
		}
		if self.finalized {
			return None;
		}
		if let Some(cost) = self.provider_cost.take() {
			self.finalized = true;
			self.sink
				.record_with_context(&self.build_record(cost, CostFinalization::ProviderReported, finalization));
			return None;
		}
		if require_usage && !self.saw_usage {
			return None;
		}

		self.finalized = true;
		let result = match &self.pricing {
			PricingLookup::Found(pricing) => {
				// Chat usage counts audio tokens inside prompt and completion tokens; compute_cost prices them apart.
				let priced = UsageBreakdown {
					input_tokens: self.usage.input_tokens.saturating_sub(self.usage.input_audio_tokens),
					output_tokens: self.usage.output_tokens.saturating_sub(self.usage.output_audio_tokens),
					..self.usage.clone()
				};
				compute_cost(Some(pricing), &priced, self.started_at, self.service_tier.as_deref())
			}
			PricingLookup::NoPricing => Err(CostSkip::NoPricing),
			PricingLookup::UnknownModel => Err(CostSkip::UnknownModel),
		};
		match result {
			Ok(cost) => {
				self.sink.record_with_context(&self.build_record(cost.clone(), finalization, finalization));
				Some(cost)
			}
			Err(skip) => {
				warn_skip(&self.provider, &self.model, skip);
				let zero = CostDetails {
					total: 0.0,
					prompt: None,
					completion: None,
					reasoning: None,
				};
				self.sink.record_usage(&self.build_record(zero, finalization, finalization));
				None
			}
		}
	}
}

impl Drop for CostFinalizer {
	fn drop(&mut self) {
		self.compute_and_record(CostFinalization::Dropped, true);
	}
}

#[async_trait]
impl Middleware for CostMiddleware {
	async fn handle(&self, request: ChatRequestIR, cancel: CancellationToken, next: &dyn RequestHandler) -> anyhow::Result<ChatStream> {
		let provider_name = request.model.provider.name.clone();
		let model_id = request.model.model_id.clone();
		let metadata = request.metadata.clone();
		let pricing = self
			.catalog
			.lookup_serving_pricing(&request.model.provider, &model_id, request.model.source_model.as_deref())
			.await;
		let started = Instant::now();
		let started_at = SystemTime::now();
		let service_tier = requested_service_tier(&metadata);
		let mut inner = next.handle(request, cancel).await?;

		let sink = self.sink.clone();
		let stream = async_stream::stream! {
			let mut finalizer = CostFinalizer {
				provider: provider_name,
				model: model_id,
				pricing,
				usage: UsageBreakdown::default(),
				metadata,
				saw_usage: false,
				finalized: false,
				usage_finalized: false,
				provider_cost: None,
				finish_reason: None,
				saw_tool_call: false,
				started,
				started_at,
				service_tier,
				time_to_first_token: None,
				image_tokens: None,
				sink,
			};

			while let Some(event) = inner.next().await {
				finalizer.observe(&event);
				match &event {
					StreamEvent::Done => {
						if let Some(cost) = finalizer.compute_and_record(CostFinalization::Done, true) {
							yield StreamEvent::Cost { cost };
						}
					}
					StreamEvent::Error { .. } => {
						if let Some(cost) = finalizer.compute_and_record(CostFinalization::Error, true) {
							yield StreamEvent::Cost { cost };
						}
					}
					_ => {}
				}

				yield event;
			}

			if let Some(cost) = finalizer.compute_and_record(CostFinalization::EndOfStream, true) {
				yield StreamEvent::Cost { cost };
			}
		};

		Ok(Box::new(Box::pin(stream)))
	}
}

fn requested_service_tier(metadata: &BTreeMap<String, String>) -> Option<String> {
	let raw = metadata.get("service_tier")?;
	let tier = serde_json::from_str::<String>(raw).unwrap_or_else(|_| raw.clone());
	is_service_tier(&tier).then_some(tier)
}

/// Whether a requested tier names one; `auto` leaves the choice to the provider.
pub(crate) fn is_service_tier(tier: &str) -> bool {
	!tier.is_empty() && !tier.eq_ignore_ascii_case("auto")
}

fn warn_skip(provider: &str, model: &str, skip: CostSkip) {
	tracing::warn!(
		provider = provider,
		model = model,
		reason = ?skip,
		"skipping catalog cost computation"
	);
}
