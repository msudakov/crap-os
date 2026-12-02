//! Durable CrapFS regression test suite.
//!
//! The kernel boot harness invokes one public entry point. Test groups live
//! in separate modules as implementation grows. Assertions panic on failure,
//! and serial messages identify the group being exercised.
//! 
//! Current codec tests need no mounted filesystem or global VFS state.
#![allow(unused_imports)]

mod codec;
mod bootstrap;

/// Runs the implemented CrapFS regression groups.
///
/// Call after serial output initialization. Current groups allocate no heap
/// storage and do not access hardware devices or modify the global VFS.
///
/// # Panics
///
/// Panics if any regression assertion fails.
pub fn run_crapfs_tests() {
    crate::sprintln!("[*] Running CrapFS regression tests...");
    codec::run();
    bootstrap::run();
    crate::sprintln!("[+] All CrapFS regression tests passed!");
}
