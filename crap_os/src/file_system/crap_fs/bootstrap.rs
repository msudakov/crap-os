//! Bootstrap page parsing, validation, serialization, and selection.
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
//! device I/O. Selection independently parses both available pages and uses
//! the higher valid generation. Equal-generation pages must agree. One usable
//! page permits selection when its peer is unreadable or invalid.
//!
//! Selection performs no device I/O, repair, generation advancement, or journal
//! recovery. Selecting an arrangement does not validate its pointed-to data.
//! Neither usable page, or equal-generation disagreement, produces a diagnostic
//! for the mount layer's fatal-error handling.

#![allow(dead_code)]

use crate::crypto::Uuid;
use crate::crypto::checksum::Crc32c;
use crate::file_system::virtual_fs::driver::BlockDevice;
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
    pub(super) fn validate_geometry(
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

/// Reason reading a usable bootstrap from one fixed location failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootstrapReadError {
    /// The caller could not read the page from its fixed device location.
    Unreadable,

    /// The page failed parsing or validation.
    Invalid(BootstrapError),
}

/// Fixed device location from which bootstrap contents were selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootstrapLocation {
    /// Bootstrap at cluster 16, following the reserved boot area.
    A,

    /// Bootstrap in the volume's final cluster.
    B,
}

/// Condition of the bootstrap at the location opposite the selected source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootstrapPeerStatus {
    /// Both pages are valid and contain identical bootstrap contents.
    Matching,

    /// The other page is valid but describes an older arrangement.
    ///
    /// This can indicate an interrupted bootstrap update. Synchronizing it
    /// must respect recovery and special-maintenance ordering.
    OlderGeneration {
        /// Generation recorded by the other page.
        generation: u64,
    },

    /// The other page could not supply usable bootstrap contents.
    ///
    /// The reason distinguishes an unsuccessful read from invalid contents.
    Unusable(BootstrapReadError),
}

/// Authoritative bootstrap contents and the health of their redundancy.
///
/// Successful selection does not imply that both fixed copies are healthy.
/// Mount code must retain this information for diagnostics and repair work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BootstrapSelection {
    /// Contents selected for journal discovery and subsequent mounting.
    pub bootstrap: Bootstrap,

    /// Fixed location containing the selected contents.
    pub source: BootstrapLocation,

    /// Condition of the page at the other fixed location.
    pub peer_status: BootstrapPeerStatus,
}

impl BootstrapSelection {
    /// Reports whether the other bootstrap requires repair or synchronization.
    ///
    /// This signals pending work without performing or authorizing writes.
    /// Recovery and maintenance checks must precede repair. The mounted volume
    /// should retain the condition until repair is flushed and verified;
    /// unsuccessful repair must not clear it.
    ///
    /// # Returns
    ///
    /// Returns false when both pages are valid and identical, true if repair
    /// is required.
    pub fn needs_repair(&self) -> bool {
        !matches!(self.peer_status, BootstrapPeerStatus::Matching)
    }
}

/// Errors encountered while selecting the authoritative bootstrap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootstrapSelectionError {
    /// Neither fixed copy supplied usable bootstrap contents.
    NoUsableCopy {
        /// Reason bootstrap A could not be used.
        copy_a: BootstrapReadError,
        /// Reason bootstrap B could not be used.
        copy_b: BootstrapReadError,
    },

    /// Valid copies disagree despite declaring the same generation.
    ConflictingCopies {
        /// Generation claimed by both conflicting copies.
        generation: u64,
    },
}

/// Errors encountered while discovering bootstrap contents on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootstrapDiscoveryError {
    /// The device does not expose the supported 4096-byte logical blocks.
    UnsupportedBlockSize {
        /// Logical block size reported by the device, in bytes.
        block_size_bytes: u32,
    },

    /// Capacity cannot contain distinct bootstrap locations or overflows bytes.
    InvalidBlockCount {
        /// Logical block count reported by the device.
        block_count: u64,
    },

    /// Available pages could not supply an authoritative bootstrap.
    Selection(BootstrapSelectionError),
}

/// Reads both fixed bootstrap locations and selects authoritative contents.
///
/// The device represents the opened volume, with block zero at its beginning.
/// This initial storage path requires 4096-byte logical blocks. It validates
/// capacity before I/O, then attempts both reads even when the first fails.
/// Failed-read buffers are never parsed because their contents are undefined.
///
/// The operation allocates no heap storage and uses two page-sized buffers.
/// It performs no writes, flushes, repairs, or journal recovery. The caller
/// must retain the returned redundancy status for diagnostics and repair work.
///
/// # Arguments
///
/// * `device` - Volume device with stable geometry for this operation.
///
/// # Returns
///
/// Returns selected contents and redundancy status, or a geometry/selection
/// error. Selection errors preserve per-location failures when neither is
/// usable.
pub(super) fn read_bootstrap(
    device: &dyn BlockDevice,
) -> Result<BootstrapSelection, BootstrapDiscoveryError> {
    let block_size_bytes = device.block_size();
    if block_size_bytes != PAGE_SIZE as u32 {
        return Err(BootstrapDiscoveryError::UnsupportedBlockSize {
            block_size_bytes,
        });
    }

    let block_count = device.block_count();
    if block_count <= BOOTSTRAP_A_CLUSTER + 1 {
        return Err(BootstrapDiscoveryError::InvalidBlockCount { block_count });
    }
    let volume_size_bytes = block_count
        .checked_mul(PAGE_SIZE as u64)
        .ok_or(BootstrapDiscoveryError::InvalidBlockCount { block_count })?;

    let mut page_a = [0u8; PAGE_SIZE];
    let mut page_b = [0u8; PAGE_SIZE];
    let copy_a = if device.read_block(BOOTSTRAP_A_CLUSTER, &mut page_a).is_ok()
    {
        Some(&page_a[..])
    } else {
        None
    };
    let copy_b = if device.read_block(block_count - 1, &mut page_b).is_ok() {
        Some(&page_b[..])
    } else {
        None
    };

    select_bootstrap(copy_a, copy_b, volume_size_bytes)
        .map_err(BootstrapDiscoveryError::Selection)
}

/// Selects bootstrap contents from independently validated fixed-copy pages.
///
/// Generation comparison is ordinary unsigned comparison, with no wraparound
/// interpretation. Equal-generation equality compares every parsed field;
/// parsing already requires fixed fields and reserved bytes to be canonical.
/// When only one copy is usable, its generation needs no comparison.
///
/// # Arguments
///
/// * `copy_a` - Page read from bootstrap A, or `None` if its read failed.
/// * `copy_b` - Page read from bootstrap B, or `None` if its read failed.
/// * `opened_volume_size_bytes` - Actual size of the opened volume, in bytes.
///
/// # Returns
///
/// Returns authoritative contents, their source, and the other page's status.
/// Identical copies select A deterministically. If neither copy is usable, the
/// error retains both rejection reasons. Equal-generation disagreement returns
/// a conflict error instead of selecting an arbitrary copy.
pub(super) fn select_bootstrap(
    copy_a: Option<&[u8]>,
    copy_b: Option<&[u8]>,
    opened_volume_size_bytes: u64,
) -> Result<BootstrapSelection, BootstrapSelectionError> {
    let copy_a = parse_bootstrap_page(copy_a, opened_volume_size_bytes);
    let copy_b = parse_bootstrap_page(copy_b, opened_volume_size_bytes);

    match (copy_a, copy_b) {
        (Ok(a), Ok(b)) => {
            if a.generation > b.generation {
                Ok(BootstrapSelection {
                    bootstrap: a,
                    source: BootstrapLocation::A,
                    peer_status: BootstrapPeerStatus::OlderGeneration {
                        generation: b.generation,
                    },
                })
            }
            else if b.generation > a.generation {
                Ok(BootstrapSelection {
                    bootstrap: b,
                    source: BootstrapLocation::B,
                    peer_status: BootstrapPeerStatus::OlderGeneration {
                        generation: a.generation,
                    },
                })
            }
            else if a == b {
                Ok(BootstrapSelection {
                    bootstrap: a,
                    source: BootstrapLocation::A,
                    peer_status: BootstrapPeerStatus::Matching,
                })
            }
            else {
                Err(BootstrapSelectionError::ConflictingCopies {
                    generation: a.generation,
                })
            }
        }

        (Ok(bootstrap), Err(error)) => Ok(BootstrapSelection {
            bootstrap,
            source: BootstrapLocation::A,
            peer_status: BootstrapPeerStatus::Unusable(error),
        }),

        (Err(error), Ok(bootstrap)) => Ok(BootstrapSelection {
            bootstrap,
            source: BootstrapLocation::B,
            peer_status: BootstrapPeerStatus::Unusable(error),
        }),

        (Err(copy_a), Err(copy_b)) => {
            Err(BootstrapSelectionError::NoUsableCopy { copy_a, copy_b })
        }
    }
}

/// Parses an available bootstrap page or records that its device read failed.
///
/// # Arguments
///
/// * `page`                     - Available page bytes, or `None` for an
///   unreadable page.
/// * `opened_volume_size_bytes` - Actual volume size used for validation.
///
/// # Returns
///
/// Returns validated contents, or an unreadable/invalid-page diagnostic.
fn parse_bootstrap_page(
    page: Option<&[u8]>,
    opened_volume_size_bytes: u64,
) -> Result<Bootstrap, BootstrapReadError> {
    let page = page.ok_or(BootstrapReadError::Unreadable)?;
    Bootstrap::parse(page, opened_volume_size_bytes)
        .map_err(BootstrapReadError::Invalid)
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
