//! Durable CrapFS regression test suite.
//!
//! The kernel boot harness invokes one public entry point. Test groups live
//! in separate modules as implementation grows. Assertions panic on failure,
//! and serial messages identify the group being exercised.
//! 
//! Tests use isolated fixtures and do not modify the global VFS.
#![allow(unused_imports)]

mod codec;
mod bootstrap;
mod block_device;
mod journal;

/// Runs the implemented CrapFS regression groups.
///
/// Call after serial output and kernel heap initialization. Storage fixtures
/// allocate sparse memory pages without accessing hardware or the global VFS.
///
/// # Panics
///
/// Panics if any regression assertion fails.
pub fn run_crapfs_tests() {
    crate::sprintln!("[*] Running CrapFS regression tests...");

    codec::run();
    bootstrap::run();
    block_device::run();
    journal::run();

    crate::sprintln!("[+] All CrapFS regression tests passed!");
}
