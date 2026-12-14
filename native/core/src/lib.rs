//! Doparc CPU kernels. No interpreter, file system or network is required.
//!
//! [scan] accepts a single mono 8 kHz window. The caller owns media decoding,
//! parallel work scheduling, and any comparison with external flight tracks.

mod fit;
mod lookup;
mod ridge;
mod scan;
mod spectrum;
mod tones;

pub use fit::Fit;
pub use lookup::{gather, Samples};
pub use ridge::ridge_path;
pub use scan::{scan, windows, Scan, Track, SAMPLE_RATE};
