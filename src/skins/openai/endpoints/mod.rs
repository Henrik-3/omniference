//! The OpenAI endpoints beyond chat: embeddings, rerank, OCR, images, audio, decisions, text
//! completions, moderations, videos and stored objects.

pub mod audio;
pub mod completions;
pub mod decisions;
pub mod media;
pub mod moderations;
pub mod stored;
pub mod videos;

pub use audio::{AudioSkinError, OpenAIAudioSkin};
pub use completions::OpenAICompletionsSkin;
pub use decisions::OpenAIDecisionsSkin;
pub use media::{ImageSkinError, OpenAIEmbeddingsSkin, OpenAIImagesSkin, OpenAIOcrSkin, OpenAIRerankSkin};
pub use moderations::{DEFAULT_MODERATION_MODEL, OpenAIModerationsSkin};
pub use stored::{OpenAIStoredSkin, PROVIDER_HEADER};
pub use videos::OpenAIVideosSkin;
