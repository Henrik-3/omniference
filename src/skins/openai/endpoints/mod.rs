//! The OpenAI endpoints beyond chat: embeddings, rerank, OCR, images, audio, decisions and text
//! completions.

pub mod audio;
pub mod completions;
pub mod decisions;
pub mod media;

pub use audio::{AudioSkinError, OpenAIAudioSkin};
pub use completions::OpenAICompletionsSkin;
pub use decisions::OpenAIDecisionsSkin;
pub use media::{ImageSkinError, OpenAIEmbeddingsSkin, OpenAIImagesSkin, OpenAIOcrSkin, OpenAIRerankSkin};
