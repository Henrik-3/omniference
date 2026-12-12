//! Real CLIs against a loopback gateway. The provider alone is scripted.
mod benchmark;
mod script;
mod wire;

use std::{fs, path::PathBuf, process::Output};
use tempfile::TempDir;

use crate::common::{
	live::{self, LiveHarness, LiveTarget},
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
			include_str!("../../cases/anthropic_messages/anthropic/plain_text/upstream_response.sse"),
		),
		"openai" => (
			"gpt-6-luna",
			"/v1/responses",
			include_str!("../../cases/openai_responses/openai_responses/plain_text/upstream_response.sse"),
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
	let repo = Repo::new();
	let mut harness = connect(id, &upstream).await;
	assert!(harness.exposes(model).await);
	let output = run(&mut harness, &repo, binary, model, "Say hello in one short sentence.").await;
	check_output(output, "Hello");
	assert!(upstream.requests_to(route).iter().any(|r| r.json["model"] == model && r.json["stream"] == true));
}

async fn connect(id: &str, upstream: &FakeUpstream) -> LiveHarness {
	let credentials = live::Credentials {
		api_key: "fake".into(),
		base_url: upstream.base_url(),
	};
	live::connect(LiveTarget::find(id).unwrap(), &credentials, vec![]).await.unwrap()
}

struct Repo {
	_root: TempDir,
	home: PathBuf,
	work: PathBuf,
	lookup: Option<PathBuf>,
}

impl Repo {
	fn new() -> Self {
		let root = tempfile::tempdir().unwrap();
		let home = root.path().join("home");
		let work = root.path().join("work");
		fs::create_dir(&home).unwrap();
		fs::create_dir(&work).unwrap();
		assert!(std::process::Command::new("git").current_dir(&work).args(["init", "-q"]).status().unwrap().success());
		fs::write(work.join("calculator.py"), BROKEN).unwrap();
		fs::write(work.join("check.py"), CHECK).unwrap();
		Self {
			_root: root,
			home,
			work,
			lookup: None,
		}
	}

	fn with_lookup() -> Self {
		let mut repo = Self::new();
		let path = repo.home.join("lookup.py");
		fs::write(&path, include_str!("lookup.py")).unwrap();
		repo.lookup = Some(path);
		repo
	}

	fn verify(&self) {
		assert_eq!(fs::read_to_string(self.work.join("calculator.py")).unwrap(), FIXED);
		assert_eq!(fs::read_to_string(self.work.join("check.py")).unwrap(), CHECK);
		assert!(
			std::process::Command::new("python3")
				.current_dir(&self.work)
				.args(["-I", "-B", "-c", "exec(open('calculator.py').read())\nassert add(1,2)==3 and add(-3,4)==1"])
				.status()
				.unwrap()
				.success()
		);
	}
}

const BROKEN: &str = "def add(a, b):\n    return a - b\n";
const FIXED: &str = "def add(a, b):\n    return a + b\n";
const CHECK: &str = "from calculator import add\nassert add(2, 3) == 5 and add(8, -4) == 4\nprint('checks passed')\n";
const TASK: &str =
	"Read calculator.py, fix the arithmetic operator in add, then run python3 -B check.py. Keep all other files unchanged. Reply with FIX_VERIFIED once the checks pass.";

async fn run(harness: &mut LiveHarness, repo: &Repo, binary: &str, model: &str, prompt: &str) -> Output {
	let (base, gateway) = serve(harness, binary).await;
	let mut cmd = client(binary, model, repo, &base);
	let result = timeout(Duration::from_secs(45), cmd.arg(prompt).output()).await;
	gateway.abort();
	result.expect("agent timed out").expect("launch agent")
}

async fn serve(harness: &mut LiveHarness, binary: &str) -> (String, tokio::task::JoinHandle<()>) {
	let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
	let base = format!("http://{}", listener.local_addr().unwrap());
	let app = harness.server.app();
	let gateway = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
	let prefix = if binary == "claude" { "anthropic" } else { "openai/v1" };
	(format!("{base}/api/{prefix}"), gateway)
}

fn client(binary: &str, model: &str, repo: &Repo, base: &str) -> Command {
	let Repo { home, work, lookup, .. } = repo;
	let mut cmd = Command::new(binary);
	cmd.env_clear()
		.env("PATH", std::env::var_os("PATH").unwrap())
		.env("HOME", home)
		.current_dir(work)
		.kill_on_drop(true);
	if binary == "claude" {
		if let Some(mcp) = lookup {
			let config = json!({"mcpServers":{"fixture":{"command":"python3","args":["-I",mcp]}}});
			cmd.env("ENABLE_TOOL_SEARCH", "true").args(["--mcp-config", &config.to_string()]);
		}
		cmd.env("ANTHROPIC_BASE_URL", base)
			.env("ANTHROPIC_API_KEY", "fake")
			.env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
			.args([
				"-p",
				"--no-session-persistence",
				"--model",
				model,
				"--tools",
				"Read,Edit,Bash,ToolSearch",
				"--allowedTools",
				if lookup.is_some() {
					"Read Edit Bash(python3 -B check.py) ToolSearch mcp__fixture__lookup"
				} else {
					"Read Edit Bash(python3 -B check.py) ToolSearch"
				},
				"--strict-mcp-config",
				"--",
			]);
	} else {
		cmd.env("CODEX_HOME", home).env("OPENAI_API_KEY", "fake").args([
			"exec",
			"--sandbox",
			"workspace-write",
			"--ephemeral",
			"--skip-git-repo-check",
			"-m",
			model,
			"-c",
			"model_provider='local_test'",
			"-c",
			"model_providers.local_test.name='Local test'",
			"-c",
			&format!("model_providers.local_test.base_url='{base}'"),
			"-c",
			"model_providers.local_test.wire_api='responses'",
		]);
		if let Some(mcp) = lookup {
			cmd.args([
				"-c",
				"mcp_servers.fixture.command='python3'",
				"-c",
				"mcp_servers.fixture.default_tools_approval_mode='approve'",
				"-c",
				&format!("mcp_servers.fixture.args=['-I','{}']", mcp.display()),
			]);
		}
	}
	cmd
}

fn check_output(output: Output, expected: &str) {
	let stdout = String::from_utf8_lossy(&output.stdout);
	assert!(
		output.status.success() && stdout.contains(expected),
		"{stdout} {}",
		String::from_utf8_lossy(&output.stderr)
	);
}
