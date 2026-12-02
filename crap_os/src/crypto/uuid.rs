//! Shared Universally Unique Identifier (UUID) support.
//!
//! UUIDs contain 16 bytes in standard hexadecimal spelling order. Disk codecs
//! must copy these bytes directly rather than reinterpret them as native
//! integers or platform GUID structures.
//!
//! Version 4 generation obtains random bytes from the kernel RNG and sets
//! the version and variant fields, leaving 122 random bits. Generation
//! requires RNG initialization on the calling CPU and allocates no memory.
//! Uniqueness is probabilistic. Identity registries must still reject
//! collisions and reserved identities; a UUID does not authenticate its owner.

#![allow(dead_code)]

use core::fmt;

/// A 128-bit identifier stored in canonical byte order.
///
/// Ordering compares canonical bytes lexicographically, providing a stable
/// ordering for principal IDs. Byte construction preserves every bit and
/// accepts UUIDs of any version, including the all-zero value.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Uuid {
    /// Bytes in hexadecimal spelling order, with no GUID field swapping.
    bytes: [u8; 16],
}

impl Uuid {
    /// Generates a random version 4 UUID using the current CPU's RNG.
    ///
    /// The version occupies the high nibble of byte 6. The standard variant
    /// occupies the high two bits of byte 8. All other bits retain their
    /// randomly generated values.
    ///
    /// # Returns
    ///
    /// Returns a UUID with version 4 and variant bits `10`.
    ///
    /// # Panics
    ///
    /// Panics if the RNG has not been initialized on the calling CPU.
    pub fn new_v4() -> Self {
        let mut bytes = [0u8; 16];
        super::rng::get_random_bytes(&mut bytes);
        bytes[6] = (bytes[6] & 0x0F) | 0x40;
        bytes[8] = (bytes[8] & 0x3F) | 0x80;

        Self { bytes }
    }

    /// Constructs an identifier without changing or validating its bytes.
    ///
    /// This permits fixed identities and persisted identifiers to round-trip
    /// without assigning a new version or variant.
    ///
    /// # Arguments
    ///
    /// * `bytes` - All 16 bytes in standard hexadecimal spelling order.
    ///
    /// # Returns
    ///
    /// Returns an identifier containing exactly the supplied bytes.
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self { bytes }
    }

    /// Borrows the canonical bytes for serialization or comparison.
    ///
    /// # Returns
    ///
    /// Returns the stored bytes without conversion or allocation.
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.bytes
    }

    /// Extracts the canonical bytes by value.
    ///
    /// # Returns
    ///
    /// Returns all 16 stored bytes without conversion.
    pub const fn into_bytes(self) -> [u8; 16] {
        self.bytes
    }
}

impl fmt::Display for Uuid {
    /// Writes the lowercase hexadecimal UUID with standard hyphen placement.
    ///
    /// Formatting visits bytes in storage order and inserts separators after
    /// bytes 3, 5, 7, and 9. It requires no intermediate string allocation.
    ///
    /// # Arguments
    ///
    /// * `formatter` - Destination supplied by the formatting machinery.
    ///
    /// # Returns
    ///
    /// Returns success after writing all 36 characters, or the destination's
    /// formatting error.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, byte) in self.bytes.iter().enumerate() {
            if matches!(index, 4 | 6 | 8 | 10) {
                formatter.write_str("-")?;
            }
            write!(formatter, "{:02x}", byte)?;
        }

        Ok(())
    }
}
