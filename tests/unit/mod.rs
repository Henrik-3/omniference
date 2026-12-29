//! Unit tests for individual components
//!
//! These tests focus on testing single components in isolation,
//! without requiring external services or live API connections.

pub mod adapters;
pub mod bedrock_discovery;
pub mod bedrock_invoke;
pub mod bedrock_media;
pub mod bedrock_request;
pub mod bedrock_stream;
pub mod agent_compatibility;
pub mod cancellation;
pub mod case_matrix;
pub mod case_matrix_live;
pub mod catalog;
pub mod competitor_parity;
pub mod cost;
pub mod date_suffixed_models;
pub mod gateway_protocol;
pub mod image_options;
pub mod library;
pub mod messages_renderer;
pub mod middleware;
pub mod native_protocols;
pub mod openrouter_adapter;
pub mod openrouter_catalog;
pub mod pricing;
pub mod provider_timeout;
pub mod reasoning_flow;
pub mod reported_cost;
pub mod router;
pub mod sse;
pub mod stream_rechunking;
pub mod types;
pub mod upstream;
pub mod upstream_proxy;
pub mod vendor_profiles;
pub mod videos;
