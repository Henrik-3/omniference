use super::{ChatDialect, MessagesDialect, ResponsesDialect};
use crate::{
	adapters::AdapterError,
	types::{ChatRequestIR, OpenAIChatRequest},
};
use serde_json::{Value, json};

/// Cortecs (`api.cortecs.ai`), which routes to its upstream providers through `allowed_providers` on its
/// Responses, Chat and Messages APIs alike.
pub struct CortecsDialect;

/// Maps provider routing onto Cortecs: `only` becomes `allowed_providers`, and `order` becomes
/// `allowed_providers` in that order (followed by the rest of `only`), returned with `true` for
/// `provider_order: "custom"`. Cortecs never falls back beyond `allowed_providers`, so a caller that wants
/// fallbacks lists them in `order`. `None` when the request has nothing to route.
fn allowed_providers(ir: &ChatRequestIR) -> Result<Option<(Value, bool)>, AdapterError> {
	let Some(routing) = &ir.provider_routing else {
		return Ok(None);
	};
	let allowed: Vec<&String> = match (&routing.order, &routing.only) {
		(Some(order), only) => {
			let rest = only.iter().flatten().filter(|slug| !order.contains(slug));
			order.iter().filter(|slug| only.as_ref().is_none_or(|only| only.contains(slug))).chain(rest).collect()
		}
		(None, Some(only)) => only.iter().collect(),
		(None, None) => return Ok(None),
	};
	if allowed.is_empty() {
		return match routing.only {
			Some(_) => Err(AdapterError::Invalid("cortecs: no allowed provider left after routing".to_string())),
			None => Ok(None),
		};
	}
	Ok(Some((json!(allowed), routing.order.is_some())))
}

/// Writes the routing into a JSON body: it replaces the client's own `allowed_providers`; a `provider_order`
/// the client set is kept.
fn route_body(body: &mut Value, ir: &ChatRequestIR) -> Result<(), AdapterError> {
	let (Some((allowed, ordered)), Some(object)) = (allowed_providers(ir)?, body.as_object_mut()) else {
		return Ok(());
	};
	object.insert("allowed_providers".to_string(), allowed);
	if ordered {
		object.entry("provider_order").or_insert_with(|| json!("custom"));
	}
	Ok(())
}

impl ResponsesDialect for CortecsDialect {
	fn patch_request(&self, request: &mut Value, ir: &ChatRequestIR) -> Result<(), AdapterError> {
		route_body(request, ir)
	}
}

impl ChatDialect for CortecsDialect {
	fn patch_request(&self, request: &mut OpenAIChatRequest, ir: &ChatRequestIR) -> Result<(), AdapterError> {
		if let Some((allowed, ordered)) = allowed_providers(ir)? {
			request.extra.insert("allowed_providers".to_string(), allowed);
			if ordered {
				request.extra.entry("provider_order".to_string()).or_insert_with(|| json!("custom"));
			}
		}
		Ok(())
	}
}

impl MessagesDialect for CortecsDialect {
	fn route(&self, body: &mut Value, ir: &ChatRequestIR) -> Result<(), AdapterError> {
		route_body(body, ir)
	}
}
