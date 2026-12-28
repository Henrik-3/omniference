use super::Catalog;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

pub const ENV_OFFLINE: &str = "OMNIFERENCE_OFFLINE";
pub const ENV_REFRESH_SECS: &str = "OMNIFERENCE_CATALOG_REFRESH_SECS";
pub const ENV_OVERRIDE_DIR: &str = "OMNIFERENCE_CATALOG_OVERRIDE_DIR";
pub const MODELS_DEV_API_URL: &str = "https://models.dev/api.json";
/// The primary models.dev feed; v1 only fills in models it lacks.
pub const MODELS_DEV_V2_API_URL: &str = "https://models.dev/experimental/v2.0/api.json";
/// OpenRouter's public list of image models and their options, which needs no key.
pub const OPENROUTER_IMAGES_URL: &str = "https://openrouter.ai/api/v1/images/models";

pub fn offline_mode() -> bool {
	std::env::var(ENV_OFFLINE)
		.map(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
		.unwrap_or(false)
}

pub fn refresh_interval() -> Duration {
	let seconds = std::env::var(ENV_REFRESH_SECS).ok().and_then(|value| value.parse::<u64>().ok()).unwrap_or(3600);
	Duration::from_secs(seconds.max(1))
}

pub struct CatalogRefreshRuntime {
	cancel: CancellationToken,
	task: JoinHandle<()>,
}

impl Drop for CatalogRefreshRuntime {
	fn drop(&mut self) {
		self.cancel.cancel();
		self.task.abort();
	}
}

pub fn spawn_refresh_task(catalog: Arc<Catalog>) -> Option<Arc<CatalogRefreshRuntime>> {
	if offline_mode() {
		return None;
	}

	let Ok(handle) = tokio::runtime::Handle::try_current() else {
		tracing::debug!("catalog online refresh not started because no Tokio runtime is active");
		return None;
	};

	let cancel = CancellationToken::new();
	let task_cancel = cancel.clone();
	let task = handle.spawn(async move {
		let interval_duration = refresh_interval();
		let mut interval = tokio::time::interval(interval_duration);
		interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
		interval.tick().await;
		loop {
			tokio::select! {
				_ = task_cancel.cancelled() => break,
				_ = interval.tick() => {}
			}
			if let Err(error) = refresh_once(&catalog).await {
				tracing::warn!(error = %error, "catalog refresh failed; retaining existing data");
			}
		}
	});
	Some(Arc::new(CatalogRefreshRuntime { cancel, task }))
}

async fn refresh_once(catalog: &Catalog) -> anyhow::Result<()> {
	match fetch(MODELS_DEV_V2_API_URL).await {
		Ok(json) => {
			if let Err(error) = catalog.replace_modelsdev_v2_json(&json).await {
				tracing::warn!(error = %error, "models.dev v2 feed unreadable; retaining existing entries");
			}
		}
		Err(error) => tracing::warn!(error = %error, "models.dev v2 feed unavailable; retaining existing entries"),
	}
	match fetch(OPENROUTER_IMAGES_URL).await {
		Ok(json) => {
			if let Err(error) = catalog.replace_openrouter_images_json(&json).await {
				tracing::warn!(error = %error, "OpenRouter image model list unreadable; retaining existing entries");
			}
		}
		Err(error) => tracing::warn!(error = %error, "OpenRouter image model list unavailable; retaining existing entries"),
	}
	catalog.replace_modelsdev_json(&fetch(MODELS_DEV_API_URL).await?).await
}

fn public_catalog_client() -> &'static reqwest::Client {
	static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
	CLIENT.get_or_init(|| {
		let policy = reqwest::redirect::Policy::custom(|attempt| {
			if attempt.previous().len() >= 5 {
				attempt.error("too many redirects fetching public catalog")
			} else if attempt.url().scheme() != "https" {
				attempt.error("refusing non-HTTPS redirect for public catalog")
			} else {
				attempt.follow()
			}
		});
		reqwest::Client::builder()
			.redirect(policy)
			.connect_timeout(Duration::from_secs(10))
			.pool_idle_timeout(Duration::from_secs(90))
			.build()
			.expect("public catalog HTTP client configuration is valid")
	})
}

async fn fetch(url: &str) -> anyhow::Result<String> {
	let response = public_catalog_client().get(url).timeout(Duration::from_secs(30)).send().await?.error_for_status()?;
	let body = crate::adapters::common::http::read_body_limited(response, crate::adapters::common::http::MAX_RESPONSE_BODY_BYTES).await?;
	Ok(String::from_utf8(body)?)
}
