use super::case_matrix::cases_root;
use crate::common::live;
use omniference::types::Protocol;
use serde_json::Value;

#[test]
fn documented_routes_and_saved_evidence_match_the_matrix() {
	let page = include_str!("../../docs/agent-compatibility.md");
	let rows = page.lines().filter(|line| line.starts_with("| `")).collect::<Vec<_>>();
	let targets = live::targets();
	assert_eq!(rows.len(), targets.len());
	for target in targets {
		let config = live::provider_config(target, target.base_url.clone(), String::new());
		let route = |protocol| if config.route(protocol).unwrap().native { "Native" } else { "Converted" };
		let row = format!(
			"| `{}` | `{}` | {} | {} |",
			target.id,
			target.adapter,
			route(Protocol::Messages),
			route(Protocol::Responses)
		);
		assert!(rows.contains(&row.as_str()), "missing route {row}");
	}
	let root = cases_root();
	for adapter in live::ADAPTERS {
		for inbound in ["anthropic_messages", "openai_responses"] {
			let path = format!("{inbound}/{adapter}");
			assert!(page.contains(&format!("| [{adapter}](../tests/cases/{path}) |")));
			for scenario in ["tool_call", "tool_result_roundtrip", "image_input"] {
				let case = root.join(&path).join(scenario);
				let snapshot = std::fs::read_to_string(case.join("client_response.snap")).unwrap();
				let reply: Value = serde_json::from_str(snapshot.split_once("\n---\n").unwrap().1).unwrap();
				assert_eq!(reply["status"], 200, "{path}/{scenario}");
				assert!(!case.join("known_bug.md").exists());
			}
		}
	}
	for link in page.split("](../tests/cases/").skip(1) {
		let path = link.split_once(')').unwrap().0;
		if path.split('/').count() == 3 {
			assert!(root.join(path).join("client_request.json").is_file(), "missing case {path}");
		}
	}
}
