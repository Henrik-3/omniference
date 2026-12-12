//! Exercise real CLIs against a loopback gateway with recorded upstream SSE.
use crate::common::{
	live::{self, LiveTarget},
	upstream::{FakeUpstream, Reply},
};
use serde_json::json;
use tokio::{
	net::TcpListener,
	process::Command,
	time::{Duration, timeout},
};

#[tokio::test]
#[ignore = "requires Claude Code on PATH"]
async fn claude_code() {
	smoke("claude", "anthropic").await;
	smoke("claude", "openai").await;
}

#[tokio::test]
#[ignore = "requires Codex CLI on PATH"]
async fn codex() {
	smoke("codex", "openai").await;
	smoke("codex", "anthropic").await;
}

async fn smoke(binary: &str, id: &str) {
	let (model, route, stream) = match id {
		"anthropic" => (
			"claude-haiku-5-5",
			"/v1/messages",
			include_str!("../cases/anthropic_messages/anthropic/plain_text/upstream_response.sse"),
		),
		"openai" => (
			"gpt-6-luna",
			"/v1/responses",
			include_str!("../cases/openai_responses/openai_responses/plain_text/upstream_response.sse"),
		),
		_ => unreachable!(),
	};
	let mut upstream = FakeUpstream::start(move |request| {
		if request.path == "/v1/models" {
			return Reply::json(json!({"data":[{"id":model,"display_name":model,"type":"model","created_at":"2026-01-01T00:00:00Z"}],"has_more":false}));
		}
		assert_eq!(request.path, route);
		Reply::sse(stream)
	})
	.await;
	let credentials = live::Credentials {
		api_key: "fake".into(),
		base_url: upstream.base_url(),
	};
	let mut harness = live::connect(LiveTarget::find(id).unwrap(), &credentials, vec![]).await.unwrap();
	assert!(harness.exposes(model).await);
	let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
	let base = format!("http://{}", listener.local_addr().unwrap());
	let app = harness.server.app();
	let gateway = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
	let home = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
	std::fs::create_dir(&home).unwrap();
	let mut cmd = Command::new(binary);
	cmd.env_clear()
		.env("PATH", std::env::var_os("PATH").unwrap())
		.env("HOME", &home)
		.current_dir(&home)
		.kill_on_drop(true);
	if binary == "claude" {
		cmd.env("ANTHROPIC_BASE_URL", format!("{base}/api/anthropic"))
			.env("ANTHROPIC_API_KEY", "fake")
			.env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
			.args(["-p", "--no-session-persistence", "--model", model, "--tools", "", "--"]);
	} else {
		cmd.env("CODEX_HOME", &home).env("OPENAI_API_KEY", "fake").args([
			"exec",
			"--ephemeral",
			"--skip-git-repo-check",
			"-m",
			model,
			"-c",
			"model_provider='local_test'",
			"-c",
			"model_providers.local_test.name='Local test'",
			"-c",
			&format!("model_providers.local_test.base_url='{base}/api/openai/v1'"),
			"-c",
			"model_providers.local_test.wire_api='responses'",
		]);
	}
	let result = timeout(Duration::from_secs(45), cmd.arg("Say hello in one short sentence.").output()).await;
	gateway.abort();
	std::fs::remove_dir_all(&home).unwrap();
	let output = result.unwrap().unwrap();
	let stdout = String::from_utf8_lossy(&output.stdout);
	assert!(
		output.status.success() && stdout.contains("Hello"),
		"{stdout} {}",
		String::from_utf8_lossy(&output.stderr)
	);
	assert!(upstream.requests_to(route).iter().any(|r| r.json["model"] == model && r.json["stream"] == true));
}
