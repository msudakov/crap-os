//! Checksums for detecting accidental data corruption.
//!
//! These algorithms provide integrity checks rather than cryptographic
//! authentication. Callers define the bytes covered and their disk encoding.
#![allow(unused_imports)]

mod crc32c;

pub use crc32c::{crc32c, Crc32c};
