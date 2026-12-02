//! Bootstrap page parsing, validation, and serialization.
//!
//! Bootstrap A occupies cluster 16, immediately after the reserved 64 KB boot
//! area. Bootstrap B occupies the volume's final cluster. Both contain the
//! same logical bytes and identify the catalog and journal copies directly.
//! All addresses are volume-relative cluster numbers.
//!
//! Each page contains a 128-byte header followed by reserved zero bytes.
//! CRC32C covers all 4096 bytes with the checksum field at 112..116 treated
//! as zero. Integer fields use little-endian encoding; UUID bytes retain
//! canonical order. Serialization does not generate identities or generations.
//!
//! Parsing validates record contents and anchor geometry without performing
//! device I/O. Selecting replicas, recovering journals, and deciding whether
//! a validation failure requires halting belong to the mount/recovery layer.

#![allow(dead_code)]

use crate::crypto::Uuid;
use crate::crypto::checksum::Crc32c;
use super::codec::*;

/// Size of a bootstrap page and a volume cluster, in bytes.
pub(super) const PAGE_SIZE: usize = 4096;

/// Reserved boot-area length, in clusters; bootstrap A follows this area.
pub(super) const BOOTSTRAP_A_CLUSTER: u64 = 16;

/// Initial supported CrapFS disk-format version.
const FORMAT_VERSION: u16 = 1;

/// Header length, including its reserved trailing bytes.
const HEADER_SIZE: u16 = 128;

/// Signature identifying the CrapFS bootstrap format.
const SIGNATURE: [u8; 8] = *b"CRAPFS\0\0";

/// Byte offset of the four-byte, little-endian checksum field.
const CHECKSUM_OFFSET: usize = 112;

/// Errors encountered while writing or validating bootstrap pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootstrapError {
    /// Input or output is not exactly one bootstrap page.
    InvalidPageSize,

    /// Signature does not identify a CrapFS bootstrap.
    InvalidSignature,

    /// The record names a format version this implementation cannot read.
    UnsupportedVersion(u16),

    /// Header length does not match this format version.
    InvalidHeaderSize,

    /// The record requests unsupported feature flags.
    UnsupportedFlags(u32),

    /// Cluster or metadata-page size differs from the supported 4096 bytes.
    UnsupportedGeometry,

    /// Stored checksum differs from the checksum calculated over the page.
    ChecksumMismatch,

    /// At least one reserved byte is nonzero.
    NonzeroReservedBytes,

    /// Volume length is unaligned or cannot contain distinct bootstrap pages.
    InvalidVolumeLength,

    /// Recorded volume length differs from the opened volume's length.
    VolumeLengthMismatch,

    /// Journal capacity cannot contain its restart pages and any ring page.
    InvalidJournalCapacity,

    /// A referenced region overflows or extends beyond the volume.
    InvalidRegion {
        /// First volume-relative cluster in the rejected region.
        start: u64,
        /// Number of clusters in the rejected region.
        count: u64,
    },

    /// Two regions overlap, including reserved boot and bootstrap storage.
    OverlappingRegions,

    /// A field access failed; fixed page layouts should always fit.
    FieldAccess(CodecError),
}

impl From<CodecError> for BootstrapError {
    /// Preserves a checked field-access failure in bootstrap diagnostics.
    ///
    /// # Arguments
    ///
    /// * `error` - Error returned by a byte codec.
    ///
    /// # Returns
    ///
    /// Returns the corresponding bootstrap field-access error.
    fn from(error: CodecError) -> Self {
        Self::FieldAccess(error)
    }
}

/// Bootstrap contents independent of Rust memory layout.
///
/// Fixed signature, version, flags, header size, and page sizes are written
/// by the serializer rather than supplied by callers. Generation comparison
/// and exhaustion are handled by the code publishing/selecting copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bootstrap {
    /// Persistent volume identity, stored in canonical UUID byte order.
    pub volume_uuid: Uuid,

    /// Arrangement generation used to select bootstrap copies.
    pub generation: u64,

    /// Entire formatted volume length in bytes.
    pub volume_size_bytes: u64,

    /// Physical cluster containing master catalog copy A.
    pub catalog_a: u64,

    /// Physical cluster containing master catalog copy B.
    pub catalog_b: u64,

    /// Persistent identity shared by the journal copies.
    pub journal_uuid: Uuid,

    /// First physical cluster of journal copy A.
    pub journal_a: u64,

    /// First physical cluster of journal copy B.
    pub journal_b: u64,

    /// Pages per journal copy, including its two restart pages.
    pub journal_page_count: u64,
}

impl Bootstrap {
    /// Serializes a validated bootstrap into a complete zero-padded page.
    ///
    /// Page size and anchor geometry are checked before modifying the output.
    /// The caller supplies existing identities and the intended generation.
    /// This method fills a memory buffer; it does not perform device I/O.
    ///
    /// # Arguments
    ///
    /// * `page` - Destination containing exactly 4096 bytes.
    ///
    /// # Returns
    ///
    /// Returns success after serializing and checksumming the page, or a
    /// validation error. Size and geometry errors leave the output unchanged.
    pub fn write_to(&self, page: &mut [u8]) -> Result<(), BootstrapError> {
        let page: &mut [u8; PAGE_SIZE] = page
            .try_into()
            .map_err(|_| BootstrapError::InvalidPageSize)?;
        self.validate_geometry(self.volume_size_bytes)?;

        page.fill(0);
        write_bytes(page, 0, &SIGNATURE)?;
        write_u16(page, 8, FORMAT_VERSION)?;
        write_u16(page, 10, HEADER_SIZE)?;
        write_bytes(page, 16, self.volume_uuid.as_bytes())?;
        write_u64(page, 32, self.generation)?;
        write_u64(page, 40, self.volume_size_bytes)?;
        write_u32(page, 48, PAGE_SIZE as u32)?;
        write_u32(page, 52, PAGE_SIZE as u32)?;
        write_u64(page, 56, self.catalog_a)?;
        write_u64(page, 64, self.catalog_b)?;
        write_bytes(page, 72, self.journal_uuid.as_bytes())?;
        write_u64(page, 88, self.journal_a)?;
        write_u64(page, 96, self.journal_b)?;
        write_u64(page, 104, self.journal_page_count)?;

        let checksum = page_checksum(page);
        write_u32(page, CHECKSUM_OFFSET, checksum)?;
        Ok(())
    }

    /// Parses and validates a bootstrap without following its references.
    ///
    /// Unsupported versions remain distinct from corrupt records. Reserved
    /// bytes and anchor geometry are checked even when the checksum is valid.
    /// This layer assumes the storage adapter exposes 4096-byte clusters;
    /// that adapter must validate device block geometry before reading pages.
    ///
    /// # Arguments
    ///
    /// * `page`                     - Complete serialized bootstrap page.
    /// * `opened_volume_size_bytes` - Actual length of the opened volume, in
    ///   bytes.
    ///
    /// # Returns
    ///
    /// Returns validated bootstrap contents, or the specific validation error.
    pub fn parse(
        page: &[u8],
        opened_volume_size_bytes: u64,
    ) -> Result<Self, BootstrapError> {
        let page: &[u8; PAGE_SIZE] = page
            .try_into()
            .map_err(|_| BootstrapError::InvalidPageSize)?;

        if read_bytes::<8>(page, 0)? != SIGNATURE {
            return Err(BootstrapError::InvalidSignature);
        }

        let version = read_u16(page, 8)?;
        if version != FORMAT_VERSION {
            return Err(BootstrapError::UnsupportedVersion(version));
        }

        if read_u16(page, 10)? != HEADER_SIZE {
            return Err(BootstrapError::InvalidHeaderSize);
        }

        let flags = read_u32(page, 12)?;
        if flags != 0 {
            return Err(BootstrapError::UnsupportedFlags(flags));
        }

        if read_u32(page, CHECKSUM_OFFSET)? != page_checksum(page) {
            return Err(BootstrapError::ChecksumMismatch);
        }

        if page[116..].iter().any(|&byte| byte != 0) {
            return Err(BootstrapError::NonzeroReservedBytes);
        }

        if read_u32(page, 48)? != PAGE_SIZE as u32
            || read_u32(page, 52)? != PAGE_SIZE as u32
        {
            return Err(BootstrapError::UnsupportedGeometry);
        }

        let bootstrap = Self {
            volume_uuid: Uuid::from_bytes(read_bytes::<16>(page, 16)?),
            generation: read_u64(page, 32)?,
            volume_size_bytes: read_u64(page, 40)?,
            catalog_a: read_u64(page, 56)?,
            catalog_b: read_u64(page, 64)?,
            journal_uuid: Uuid::from_bytes(read_bytes::<16>(page, 72)?),
            journal_a: read_u64(page, 88)?,
            journal_b: read_u64(page, 96)?,
            journal_page_count: read_u64(page, 104)?,
        };
        bootstrap.validate_geometry(opened_volume_size_bytes)?;

        Ok(bootstrap)
    }

    /// Checks volume length and disjoint physical bootstrap anchor regions.
    ///
    /// Region arithmetic is validated before overlap comparisons. The check
    /// covers only bootstrap-discoverable storage, not metadata later reached
    /// through the catalog. It does not establish a formatter minimum size or
    /// prove that the journal can accommodate a particular transaction.
    ///
    /// # Arguments
    ///
    /// * `opened_volume_size_bytes` - Actual volume length to compare with the
    ///   record.
    ///
    /// # Returns
    ///
    /// Returns success for bounded, disjoint regions, or a geometry error.
    fn validate_geometry(
        &self,
        opened_volume_size_bytes: u64,
    ) -> Result<(), BootstrapError> {
        let clusters = self.volume_size_bytes / PAGE_SIZE as u64;
        if self.volume_size_bytes % PAGE_SIZE as u64 != 0
            || clusters <= BOOTSTRAP_A_CLUSTER + 1
        {
            return Err(BootstrapError::InvalidVolumeLength);
        }

        if self.volume_size_bytes != opened_volume_size_bytes {
            return Err(BootstrapError::VolumeLengthMismatch);
        }

        if self.journal_page_count <= 2 {
            return Err(BootstrapError::InvalidJournalCapacity);
        }

        // Each tuple is (first cluster, cluster count). The first three
        // regions reserve the boot area and the two bootstrap pages.
        let regions = [
            (0, BOOTSTRAP_A_CLUSTER),
            (BOOTSTRAP_A_CLUSTER, 1),
            (clusters - 1, 1),
            (self.catalog_a, 1),
            (self.catalog_b, 1),
            (self.journal_a, self.journal_page_count),
            (self.journal_b, self.journal_page_count),
        ];

        for &(start, count) in &regions {
            match start.checked_add(count) {
                Some(end) if end <= clusters => {}
                _ => return Err(BootstrapError::InvalidRegion { start, count })
            }
        }

        for index in 0..regions.len() {
            let (start, count) = regions[index];
            for &(other_start, other_count) in &regions[..index] {
                if start < other_start + other_count
                    && other_start < start + count
                {
                    return Err(BootstrapError::OverlappingRegions);
                }
            }
        }

        Ok(())
    }
}

/// Calculates the page checksum while treating its stored CRC field as zero.
/// Streaming avoids changing or copying the caller's page.
///
/// # Arguments
///
/// * `page` - Complete bootstrap page, including its stored checksum.
///
/// # Returns
///
/// Returns CRC32C over the page with bytes 112..116 replaced by zeroes.
fn page_checksum(page: &[u8; PAGE_SIZE]) -> u32 {
    let mut checksum = Crc32c::new();
    checksum.update(&page[..CHECKSUM_OFFSET]);
    checksum.update(&[0; 4]);
    checksum.update(&page[CHECKSUM_OFFSET + 4..]);
    checksum.finalize()
}
