#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod error;
mod kernel;
mod polyphase;
mod resampler;
mod special;

pub use error::ResamplerError;
pub use polyphase::PolyphaseResampler;
pub use resampler::Resampler;
