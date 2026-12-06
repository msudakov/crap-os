//! CrapFS native filesystem implementation.
//!
//! The architecture covers explicit disk-field and record encoding, bootstrap
//! discovery, journal recovery and transactions, metadata storage, allocation,
//! directory and file mappings, shared access-control lists, formatting, and
//! integration with the Virtual File System (VFS) driver contracts.
//!
//! Disk structures use explicit byte encoding rather than Rust memory layout.
//! Storage access goes through the VFS block-device interface. Record codecs
//! validate disk representations; transaction and recovery code enforce the
//! ordering required for durable metadata changes.
#![allow(unused_imports)]

mod codec;
mod bootstrap;
mod journal;
pub mod tests;
