//! Rust implementation of the core document model and partitioning behavior.
//!
//! The Python implementation remains the behavior reference while this crate is
//! ported incrementally.

pub mod chunking;
pub mod cleaners;
pub mod documents;
pub mod partition;
pub mod staging;
