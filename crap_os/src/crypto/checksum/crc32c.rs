//! CRC32C (Castagnoli) checksums for detecting accidental data corruption.
//!
//! This implements a reflected cyclic redundancy check using polynomial
//! 0x82F63B78, initial state 0xFFFFFFFF, and final XOR 0xFFFFFFFF. Bytes are
//! processed in slice order, with each byte's least significant bit first.
//! The implementation uses no allocation, lookup tables, or CPU extensions.
//!
//! Callers select the exact bytes covered by a checksum. Disk codecs must
//! explicitly encode the resulting u32 in little-endian order and handle
//! checksum-field zeroing according to their record format.
//!
//! CRC32C is not cryptographic authentication. Distinct inputs can share a
//! checksum, so candidate matches, such as shared ACLs, need full comparison.

#![allow(dead_code)]

/// Reflected representation of the Castagnoli polynomial.
const POLYNOMIAL: u32 = 0x82F63B78;

/// Unfinalized CRC32C state for a sequence of byte slices.
///
/// Chunk boundaries do not affect the result. The state retains its internal
/// complement between updates; the final XOR is applied only when reading
/// the checksum through [`Self::finalize`].
pub struct Crc32c {
    /// Running remainder before the final XOR.
    state: u32,
}

impl Crc32c {
    /// Starts a checksum with the required all-ones initial remainder and the
    /// finalized checksum of zero.
    pub const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    /// Appends bytes to the checksum in their supplied order.
    ///
    /// Each byte is XORed into the low end of the remainder. Eight reflected
    /// polynomial steps then consume its bits. Empty input leaves the state
    /// unchanged.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Next bytes in the sequence being checksummed.
    pub fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.state ^= u32::from(byte);

            for _ in 0..8 {
                let low_bit = self.state & 1;
                self.state >>= 1;

                if low_bit != 0 {
                    self.state ^= POLYNOMIAL;
                }
            }
        }
    }

    /// Returns the checksum of all bytes supplied so far.
    ///
    /// Applies the final XOR without modifying the running state. Repeated
    /// calls return the same value until another update, and callers may
    /// continue appending bytes after inspecting an intermediate checksum.
    ///
    /// # Returns
    ///
    /// Returns the finalized CRC32C value as a u32.
    pub const fn finalize(&self) -> u32 {
        self.state ^ 0xFFFF_FFFF
    }
}

/// Computes CRC32C for one complete byte slice.
///
/// Uses the same initialization, update, and finalization as [`Crc32c`].
///
/// # Arguments
///
/// * `bytes` - Complete byte sequence covered by the checksum.
///
/// # Returns
///
/// Returns the finalized checksum, or zero for empty input.
pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut checksum = Crc32c::new();
    checksum.update(bytes);
    checksum.finalize()
}
