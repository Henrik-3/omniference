//! IR → Chat Completions request body.

use super::*;

pub(super) fn parse_openai_voice(value: &str) -> Option<OpenAIVoice> {
	match value {
		"alloy" => Some(OpenAIVoice::Alloy),
		"ash" => Some(OpenAIVoice::Ash),
		"ballad" => Some(OpenAIVoice::Ballad),
		"coral" => Some(OpenAIVoice::Coral),
		"echo" => Some(OpenAIVoice::Echo),
		"fable" => Some(OpenAIVoice::Fable),
		"nova" => Some(OpenAIVoice::Nova),
		"onyx" => Some(OpenAIVoice::Onyx),
		"sage" => Some(OpenAIVoice::Sage),
		"shimmer" => Some(OpenAIVoice::Shimmer),
		"verse" => Some(OpenAIVoice::Verse),
		"marin" => Some(OpenAIVoice::Marin),
		"cedar" => Some(OpenAIVoice::Cedar),
		_ => None,
	}
}

pub(super) fn parse_openai_audio_format(value: &str) -> Option<OpenAIAudioFormat> {
	match value {
		"wav" => Some(OpenAIAudioFormat::Wav),
		"mp3" => Some(OpenAIAudioFormat::Mp3),
		"flac" => Some(OpenAIAudioFormat::Flac),
		"opus" => Some(OpenAIAudioFormat::Opus),
		"pcm16" => Some(OpenAIAudioFormat::Pcm16),
		_ => None,
	}
}

impl OpenAIAdapter {
	pub(super) fn build_openai_request(&self, ir: &ChatRequestIR) -> Result<OpenAIChatRequest, AdapterError> {
		crate::adapters::common::tools::reject_tool_references(ir, "OpenAI Chat Completions")?;
		if let Some(original) = &ir.openai_chat_request {
			let mut request = (**original).clone();
			request.extra.retain(|key, _| !crate::adapters::common::extra_body::selects_other_models(key));
			request.model = self.upstream_model_id(&ir.model);
			request.stream = Some(ir.stream);
			if ir.stream {
				// Without usage in the stream the request could not be billed; the skin relays it only to clients that asked.
				request.stream_options = Some(crate::types::providers::openai::OpenAIStreamOptions { include_usage: Some(true) });
			}
			return Ok(request);
		}

		let messages: Vec<OpenAIMessage> = crate::adapters::common::tools::hoist_tool_media(&ir.messages)
			.iter()
			.map(|msg| {
				let mut text_content = String::new();
				let mut has_multipart = false;
				let mut content_parts: Vec<OpenAIContentPart> = Vec::new();
				let mut tool_calls_out = Vec::new();
				let mut reasoning_content = String::new();
				let mut thinking_blocks: Vec<serde_json::Value> = Vec::new();
				for part in &msg.parts {
					match part {
						ContentPart::Reasoning(block) if block.is_unsigned() => {
							reasoning_content.push_str(&block.text);
						}
						ContentPart::Reasoning(block) => {
							thinking_blocks.extend(block.to_thinking_block());
						}
						_ => {}
					}
				}

				for part in &msg.parts {
					match part {
						ContentPart::Text(text) => {
							text_content.push_str(text);
							content_parts.push(OpenAIContentPart {
								kind: "text".to_string(),
								text: Some(text.clone()),
								image_url: None,
								audio: None,
								input_audio: None,
								file: None,
								extra: Default::default(),
							});
						}
						ContentPart::ImageUrl { url, mime: _ } => {
							has_multipart = true;
							content_parts.push(OpenAIContentPart {
								kind: "image_url".to_string(),
								text: None,
								image_url: Some(crate::OpenAIImageUrl::Obj {
									url: url.clone(),
									detail: Some("auto".to_string()),
								}),
								audio: None,
								input_audio: None,
								file: None,
								extra: Default::default(),
							});
						}
						ContentPart::BlobRef { id, .. } => {
							has_multipart = true;
							content_parts.push(OpenAIContentPart {
								kind: "file".to_string(),
								text: None,
								image_url: None,
								audio: None,
								input_audio: None,
								file: Some(OpenAIFileContent {
									filename: None,
									file_data: None,
									file_id: Some(id.clone()),
								}),
								extra: Default::default(),
							});
						}
						ContentPart::Audio { data, format } => {
							has_multipart = true;
							let format = match format.as_str() {
								"mp3" => OpenAIAudioFormat::Mp3,
								"flac" => OpenAIAudioFormat::Flac,
								"opus" => OpenAIAudioFormat::Opus,
								"pcm16" => OpenAIAudioFormat::Pcm16,
								_ => OpenAIAudioFormat::Wav,
							};
							content_parts.push(OpenAIContentPart {
								kind: "input_audio".to_string(),
								text: None,
								image_url: None,
								audio: None,
								input_audio: Some(OpenAIAudioContent { data: data.clone(), format }),
								file: None,
								extra: Default::default(),
							});
						}
						ContentPart::File { file_id, filename, file_data } => {
							has_multipart = true;
							content_parts.push(OpenAIContentPart {
								kind: "file".to_string(),
								text: None,
								image_url: None,
								audio: None,
								input_audio: None,
								file: Some(OpenAIFileContent {
									filename: filename.clone(),
									file_data: file_data.clone(),
									file_id: file_id.clone(),
								}),
								extra: Default::default(),
							});
						}
						ContentPart::ToolCall { id, name, arguments } => {
							tool_calls_out.push(OpenAIToolCall {
								id: id.clone(),
								r#type: "function".to_string(),
								function: OpenAIFunctionCall {
									name: crate::adapters::common::tools::shorten_to_64(name),
									arguments: if arguments.trim().is_empty() { "{}".to_string() } else { arguments.clone() },
								},
							});
						}
						ContentPart::Reasoning(_) | ContentPart::ToolReference { .. } => {}
					}
				}

				if msg.role == Role::Tool && msg.is_error == Some(true) {
					if has_multipart {
						if let Some(first_text) = content_parts.iter_mut().find_map(|p| (p.kind == "text").then_some(&mut p.text)).and_then(Option::as_mut) {
							*first_text = format!("Error: {first_text}");
						} else {
							content_parts.insert(
								0,
								OpenAIContentPart {
									kind: "text".to_string(),
									text: Some("Error: ".to_string()),
									image_url: None,
									audio: None,
									input_audio: None,
									file: None,
									extra: Default::default(),
								},
							);
						}
					} else {
						text_content = format!("Error: {text_content}");
					}
				}

				let content = if has_multipart {
					Some(crate::OpenAIMessageContent::Parts(content_parts))
				} else if !text_content.is_empty() {
					Some(crate::OpenAIMessageContent::Text(text_content))
				} else {
					None
				};

				// OpenAI-compatible servers such as vLLM refuse `developer`; OpenAI reads `system` as developer.
				let role = match msg.role {
					Role::System | Role::Developer => "system",
					Role::User => "user",
					Role::Assistant => "assistant",
					Role::Tool => "tool",
				};

				OpenAIMessage {
					role: role.to_string(),
					content,
					name: msg.name.clone(),
					tool_calls: if tool_calls_out.is_empty() { None } else { Some(tool_calls_out) },
					tool_call_id: if msg.role == Role::Tool { msg.name.clone() } else { None },
					function_call: None,
					refusal: None,
					audio: None,
					extra: {
						let mut extra = BTreeMap::new();
						if !reasoning_content.is_empty() {
							extra.insert("reasoning_content".to_string(), serde_json::Value::String(std::mem::take(&mut reasoning_content)));
						}
						if !thinking_blocks.is_empty() {
							extra.insert("thinking_blocks".to_string(), serde_json::Value::Array(std::mem::take(&mut thinking_blocks)));
						}
						extra
					},
				}
			})
			.collect();

		let tools = if ir.tools.is_empty() {
			None
		} else {
			Some(
				ir.tools
					.iter()
					.map(|tool| match tool {
						ToolSpec::JsonSchema {
							name,
							description,
							schema,
							strict,
							..
						} => OpenAITool {
							r#type: "function".to_string(),
							function: Some(OpenAIFunction {
								name: crate::adapters::common::tools::shorten_to_64(name),
								description: description.clone(),
								parameters: schema.clone(),
								strict: *strict,
								extra: Default::default(),
							}),
							custom: None,
							extra: Default::default(),
						},
					})
					.collect(),
			)
		};

		let tool_choice = match &ir.tool_choice {
			ToolChoice::Auto => Some(OpenAIToolChoice::String("auto".to_string())),
			ToolChoice::None => Some(OpenAIToolChoice::String("none".to_string())),
			ToolChoice::Required => Some(OpenAIToolChoice::String("required".to_string())),
			ToolChoice::Named(name) => Some(OpenAIToolChoice::Named {
				r#type: "function".to_string(),
				function: OpenAINamedFunction {
					name: crate::adapters::common::tools::shorten_to_64(name),
				},
			}),
			ToolChoice::Allowed { mode, tools } => Some(OpenAIToolChoice::Allowed {
				r#type: "allowed_tools".to_string(),
				allowed_tools: crate::types::OpenAIAllowedTools {
					mode: mode.clone(),
					tools: tools
						.iter()
						.map(|name| crate::types::OpenAIAllowedTool {
							r#type: "function".to_string(),
							function: OpenAINamedFunction {
								name: crate::adapters::common::tools::shorten_to_64(name),
							},
						})
						.collect(),
				},
			}),
		}
		.filter(|_| tools.is_some());

		Ok(OpenAIChatRequest {
			model: self.upstream_model_id(&ir.model),
			messages,
			temperature: ir.sampling.temperature,
			top_p: ir.sampling.top_p,
			max_tokens: None,
			max_completion_tokens: ir.sampling.max_tokens,
			stream: Some(ir.stream),
			stop: if ir.sampling.stop.is_empty() {
				None
			} else {
				Some(crate::OpenAIStop::Many(ir.sampling.stop.clone()))
			},
			presence_penalty: ir.sampling.presence_penalty,
			frequency_penalty: ir.sampling.frequency_penalty,
			tools: tools.clone(),
			tool_choice,
			functions: None,
			function_call: None,
			response_format: ir.response_format.as_ref().map(|format| match format {
				ResponseFormat::Text => OpenAIResponseFormat::Simple { r#type: "text".to_string() },
				ResponseFormat::JsonObject => OpenAIResponseFormat::Simple {
					r#type: "json_object".to_string(),
				},
				ResponseFormat::JsonSchema {
					name,
					description,
					schema,
					strict,
				} => OpenAIResponseFormat::JsonSchema {
					r#type: "json_schema".to_string(),
					json_schema: OpenAIJsonSchema {
						description: description.clone(),
						name: name.clone(),
						schema: schema.clone(),
						strict: *strict,
					},
				},
			}),
			logit_bias: ir.sampling.logit_bias.clone(),
			logprobs: ir.sampling.logprobs,
			top_logprobs: ir.sampling.top_logprobs,
			n: None,
			seed: ir.sampling.seed,
			user: ir.metadata.get("user").cloned(),
			// Without it OpenAI and vLLM send no usage on streams.
			stream_options: ir
				.stream
				.then_some(crate::types::providers::openai::OpenAIStreamOptions { include_usage: Some(true) }),
			modalities: ir.audio_output.as_ref().map(|_| vec!["text".to_string(), "audio".to_string()]),
			audio: ir.audio_output.as_ref().map(|audio| crate::types::providers::openai::OpenAIAudioParams {
				voice: audio.voice.as_deref().and_then(parse_openai_voice),
				format: audio.format.as_deref().and_then(parse_openai_audio_format),
			}),
			parallel_tool_calls: if tools.is_some() && !ir.tools.is_empty() {
				Some(ir.sampling.parallel_tool_calls.unwrap_or(true))
			} else {
				None
			},
			store: None,
			metadata: None,
			prediction: ir.prediction.as_ref().and_then(|prediction| {
				prediction.content.as_ref().map(|content| crate::types::providers::openai::OpenAIPredictionConfig {
					r#type: Some("content".to_string()),
					content: Some(match content {
						PredictionContent::Text(text) => serde_json::Value::String(text.clone()),
						PredictionContent::Parts(parts) => serde_json::to_value(parts).unwrap_or(serde_json::Value::Null),
					}),
				})
			}),
			service_tier: None,
			reasoning_effort: crate::adapters::common::reasoning::resolve_effort_for_target(
				ir,
				crate::adapters::common::reasoning::OPENAI_ALLOWED_EFFORTS,
				crate::adapters::common::reasoning::DEFAULT_EFFORT_LADDER,
				"Chat Completions does not support reasoning token budgets; use a reasoning effort",
			)?
			.and_then(|e| match e.as_str() {
				"none" => Some(crate::types::OpenAIReasoningEffort::None),
				"minimal" => Some(crate::types::OpenAIReasoningEffort::Minimal),
				"low" => Some(crate::types::OpenAIReasoningEffort::Low),
				"medium" => Some(crate::types::OpenAIReasoningEffort::Medium),
				"high" => Some(crate::types::OpenAIReasoningEffort::High),
				"xhigh" => Some(crate::types::OpenAIReasoningEffort::Xhigh),
				"max" => Some(crate::types::OpenAIReasoningEffort::Max),
				_ => None,
			}),
			verbosity: ir.metadata.get("verbosity").cloned(),
			web_search_options: ir.web_search_options.as_ref().map(|options| OpenAIWebSearchOptions {
				user_location: options.user_location.as_ref().map(|location| OpenAIUserLocation {
					r#type: "approximate".to_string(),
					approximate: Some(OpenAIApproximateLocation {
						country: location.country.clone(),
						region: location.region.clone(),
						city: location.city.clone(),
						timezone: location.timezone.clone(),
					}),
				}),
				search_context_size: options.search_context_size.clone(),
			}),
			prompt_cache_key: ir.cache_key.clone(),
			prompt_cache_options: None,
			prompt_cache_retention: None,
			safety_identifier: ir.safety_identifier.clone(),
			moderation: None,
			extra: Default::default(),
		})
	}
}
