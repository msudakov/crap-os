//! CrapFS journal records and transaction planning.
//!
//! A transaction package contains manifest pages, raw before-image pages,
//! PREPARED, and COMMIT, in that order. Packages occupy contiguous ring pages.
//! A package that cannot fit in the remaining tail needs a durable WRAP record
//! before writing the package at ring position zero.
//!
//! Every package page consumes one sequence number, including raw images.
//! WRAP consumes one additional sequence; skipped tail pages consume none.
//! Transaction identity is the first package page's sequence number.
//!
//! Planning performs checked arithmetic without changing storage or counters.
//! Total ring capacity does not imply that its contents are safely reusable.
//! The journal engine must establish reusable space and durably reserve the
//! sequence range before writing a plan. Returned plans are internal values,
//! whose fields callers must treat as read-only.

use crate::crypto::Uuid;
use crate::crypto::checksum::Crc32c;
use crate::file_system::virtual_fs::driver::BlockDevice;
use super::bootstrap::{Bootstrap, BootstrapError};
use super::codec::*;

/// Size of each journal page, in bytes.
pub(super) const JOURNAL_PAGE_SIZE: usize = 4096;

/// Signature shared by journal record headers.
const JOURNAL_SIGNATURE: [u8; 8] = *b"CRAPJRNL";

/// Initial journal record format version.
const JOURNAL_VERSION: u16 = 1;

/// Fixed prefix separating saved-image checksums from record-page checksums.
const IMAGE_CHECKSUM_PREFIX: [u8; 8] = *b"CRAPUNDO";

/// Record type identifying a restart page.
const RESTART_TYPE: u16 = 1;

/// Record type identifying an explicit transition to ring position zero.
const WRAP_TYPE: u16 = 2;

/// Record type identifying durable undo preparation.
const PREPARED_TYPE: u16 = 3;

/// Record type identifying committed metadata changes.
const COMMIT_TYPE: u16 = 4;

/// Byte offset of the checksum in the common transaction-control header.
const CONTROL_CHECKSUM_OFFSET: usize = 56;

/// Journal-relative page at which the ring begins, after restart A and B.
const RING_START_PAGE: u64 = 2;

/// Byte offset of the restart page's four-byte CRC32C field.
const RESTART_CHECKSUM_OFFSET: usize = 80;

/// Errors encountered while parsing or serializing journal restart pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalRestartError {
    /// Input or output does not contain exactly one journal page.
    InvalidPageSize,

    /// Signature does not identify a journal record.
    InvalidSignature,

    /// Record version is unsupported.
    UnsupportedVersion(u16),

    /// Record type does not identify a restart page.
    UnexpectedRecordType(u16),

    /// Record contains unsupported flags.
    UnsupportedFlags(u32),

    /// Calculated and stored page checksums differ.
    ChecksumMismatch,

    /// At least one reserved byte is nonzero.
    NonzeroReservedBytes,

    /// Record belongs to a different journal than the caller expects.
    WrongJournal,

    /// Ring geometry disagrees with its allocation or recovery position.
    InvalidGeometry,

    /// Sequence values are zero or the recovery sequence exceeds the bound.
    InvalidSequenceBounds,

    /// A checked field access failed within the fixed page layout.
    FieldAccess(CodecError),
}

impl From<CodecError> for JournalRestartError {
    /// Preserves a checked field-access error in restart diagnostics.
    ///
    /// # Arguments
    ///
    /// * `error` - Error returned by a byte codec.
    ///
    /// # Returns
    ///
    /// Returns the corresponding restart field-access error.
    fn from(error: CodecError) -> Self {
        Self::FieldAccess(error)
    }
}

/// Recovery checkpoint and sequence reservation recorded by a restart page.
///
/// Restart A and B, in both physical journal replicas, serialize identical
/// contents. There is no copy-specific field. The publisher must flush A in
/// both replicas, then B in both replicas, before reusing retired ring space.
/// Serialization alone does not publish or make a checkpoint durable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JournalRestart {
    /// Journal identity in canonical UUID byte order.
    pub journal_uuid: Uuid,

    /// Checkpoint generation used when selecting restart pages.
    pub generation: u64,

    /// Ring capacity excluding the two restart pages.
    pub ring_page_count: u64,

    /// Ring-relative page at which recovery begins.
    pub recovery_start_ring_page: u64,

    /// Nonzero sequence expected at the recovery-start position.
    pub expected_sequence: u64,

    /// Exclusive upper bound of the persisted sequence reservation.
    pub reserved_sequence_upper_bound: u64,
}

impl JournalRestart {
    /// Serializes a validated restart record into a zero-padded memory page.
    ///
    /// Size, geometry, and sequence bounds are validated before modifying the
    /// output. Generation and sequence values are supplied unchanged.
    ///
    /// # Arguments
    ///
    /// * `page`               - Destination containing exactly 4096 bytes.
    /// * `journal_page_count` - Allocated pages per replica, including
    ///   restarts.
    ///
    /// # Returns
    ///
    /// Returns success after serialization and checksumming, or a validation
    /// error. Size and semantic validation errors leave the output unchanged.
    pub fn write_to(
        &self,
        page: &mut [u8],
        journal_page_count: u64,
    ) -> Result<(), JournalRestartError> {
        let page: &mut [u8; JOURNAL_PAGE_SIZE] = page
            .try_into()
            .map_err(|_| JournalRestartError::InvalidPageSize)?;
        self.validate(journal_page_count)?;

        page.fill(0);
        write_bytes(page, 0, &JOURNAL_SIGNATURE)?;
        write_u16(page, 8, JOURNAL_VERSION)?;
        write_u16(page, 10, RESTART_TYPE)?;
        write_bytes(page, 16, self.journal_uuid.as_bytes())?;
        write_u64(page, 32, self.generation)?;
        write_u64(page, 40, RING_START_PAGE)?;
        write_u64(page, 48, self.ring_page_count)?;
        write_u64(page, 56, self.recovery_start_ring_page)?;
        write_u64(page, 64, self.expected_sequence)?;
        write_u64(page, 72, self.reserved_sequence_upper_bound)?;

        let checksum = restart_checksum(page);
        write_u32(page, RESTART_CHECKSUM_OFFSET, checksum)?;

        Ok(())
    }

    /// Parses a restart page against the expected journal and allocation.
    ///
    /// The caller supplies identity and capacity from validated bootstrap
    /// contents. A valid checksum alone does not establish record membership.
    ///
    /// # Arguments
    ///
    /// * `page`                  - Complete serialized restart page.
    /// * `expected_journal_uuid` - Journal identity expected by the caller.
    /// * `journal_page_count`    - Allocated pages per replica, including
    ///   restarts.
    ///
    /// # Returns
    ///
    /// Returns validated restart contents, or a specific validation error.
    pub fn parse(
        page: &[u8],
        expected_journal_uuid: Uuid,
        journal_page_count: u64,
    ) -> Result<Self, JournalRestartError> {
        let page: &[u8; JOURNAL_PAGE_SIZE] = page
            .try_into()
            .map_err(|_| JournalRestartError::InvalidPageSize)?;

        if read_bytes::<8>(page, 0)? != JOURNAL_SIGNATURE {
            return Err(JournalRestartError::InvalidSignature);
        }

        let version = read_u16(page, 8)?;
        if version != JOURNAL_VERSION {
            return Err(JournalRestartError::UnsupportedVersion(version));
        }

        let record_type = read_u16(page, 10)?;
        if record_type != RESTART_TYPE {
            return Err(JournalRestartError::UnexpectedRecordType(record_type));
        }

        let flags = read_u32(page, 12)?;
        if flags != 0 {
            return Err(JournalRestartError::UnsupportedFlags(flags));
        }

        if read_u32(page, RESTART_CHECKSUM_OFFSET)? != restart_checksum(page) {
            return Err(JournalRestartError::ChecksumMismatch);
        }

        if page[84..].iter().any(|&byte| byte != 0) {
            return Err(JournalRestartError::NonzeroReservedBytes);
        }

        if read_u64(page, 40)? != RING_START_PAGE {
            return Err(JournalRestartError::InvalidGeometry);
        }

        let restart = Self {
            journal_uuid: Uuid::from_bytes(read_bytes::<16>(page, 16)?),
            generation: read_u64(page, 32)?,
            ring_page_count: read_u64(page, 48)?,
            recovery_start_ring_page: read_u64(page, 56)?,
            expected_sequence: read_u64(page, 64)?,
            reserved_sequence_upper_bound: read_u64(page, 72)?,
        };

        if restart.journal_uuid != expected_journal_uuid {
            return Err(JournalRestartError::WrongJournal);
        }

        restart.validate(journal_page_count)?;
        Ok(restart)
    }

    /// Checks ring geometry and the checkpoint's sequence reservation bounds.
    ///
    /// Equality between expected sequence and the exclusive upper bound is
    /// valid: no sequence remains in that reservation at the recovery boundary.
    /// This also permits retaining an exhausted checkpoint without wrapping.
    ///
    /// # Arguments
    ///
    /// * `journal_page_count` - Actual allocated pages in one journal replica.
    ///
    /// # Returns
    ///
    /// Returns success, or an invalid-geometry/sequence-bounds error.
    fn validate(
        &self,
        journal_page_count: u64,
    ) -> Result<(), JournalRestartError> {
        if journal_page_count <= RING_START_PAGE
            || journal_page_count.checked_mul(JOURNAL_PAGE_SIZE as u64)
                .is_none()
            || self.ring_page_count != journal_page_count - RING_START_PAGE
            || self.recovery_start_ring_page >= self.ring_page_count
        {
            return Err(JournalRestartError::InvalidGeometry);
        }

        if self.expected_sequence == 0
            || self.reserved_sequence_upper_bound == 0
            || self.expected_sequence > self.reserved_sequence_upper_bound
        {
            return Err(JournalRestartError::InvalidSequenceBounds);
        }

        Ok(())
    }
}

/// Physical restart-page location within the replicated journal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalRestartLocation {
    /// Restart A at page zero of journal replica A.
    ReplicaARestartA,

    /// Restart B at page one of journal replica A.
    ReplicaARestartB,

    /// Restart A at page zero of journal replica B.
    ReplicaBRestartA,

    /// Restart B at page one of journal replica B.
    ReplicaBRestartB,
}

/// Fixed ordering used by restart selection inputs and per-page diagnostics.
const RESTART_LOCATIONS: [JournalRestartLocation; 4] = [
    JournalRestartLocation::ReplicaARestartA,
    JournalRestartLocation::ReplicaARestartB,
    JournalRestartLocation::ReplicaBRestartA,
    JournalRestartLocation::ReplicaBRestartB,
];

/// Reason a physical restart page could not supply usable contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalRestartReadError {
    /// The caller could not read the page from its device location.
    Unreadable,

    /// The page failed parsing or validation against the expected journal.
    Invalid(JournalRestartError),
}

/// Condition of a physical page relative to the selected checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalRestartPageStatus {
    /// Page contains exactly the selected checkpoint.
    Matching,

    /// Page is valid but contains an older checkpoint.
    OlderGeneration {
        /// Checkpoint generation found on this page.
        generation: u64,
    },

    /// Page could not supply a valid checkpoint.
    Unusable(JournalRestartReadError),
}

/// Selected recovery checkpoint and the condition of all four physical pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JournalRestartSelection {
    /// Highest-generation validated checkpoint.
    pub restart: JournalRestart,

    /// Physical page supplying the selected contents.
    pub source: JournalRestartLocation,

    /// Statuses in replica-A restart-A/B, then replica-B restart-A/B order.
    pub page_status: [JournalRestartPageStatus; 4],
}

impl JournalRestartSelection {
    /// Reports whether any physical restart page needs repair or
    /// synchronization.
    ///
    /// A usable checkpoint permits recovery, but does not authorize ordinary
    /// mutations through degraded journal storage. Recovery and controlled
    /// repair must establish the required redundancy before normal writes.
    /// Failed repair must remain visible to the caller.
    ///
    /// # Returns
    ///
    /// Returns false only when all four pages contain the selected checkpoint.
    pub fn needs_repair(&self) -> bool {
        self.page_status.iter().any(|status| {
            !matches!(status, JournalRestartPageStatus::Matching)
        })
    }
}

/// Errors encountered while selecting a recovery checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalRestartSelectionError {
    /// No physical restart page supplied a usable checkpoint.
    NoUsablePage {
        /// Failures in the same fixed order as the selection inputs.
        failures: [JournalRestartReadError; 4],
    },

    /// Two valid pages disagree despite declaring the same generation.
    ConflictingPages {
        /// Generation claimed by both conflicting pages.
        generation: u64,

        /// First conflicting physical location.
        first: JournalRestartLocation,

        /// Second conflicting physical location.
        second: JournalRestartLocation,
    },
}

/// Errors encountered while discovering restart pages through a block device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalRestartDiscoveryError {
    /// Device logical blocks do not match the supported journal page size.
    UnsupportedBlockSize {
        /// Logical block size reported by the device, in bytes.
        block_size_bytes: u32,
    },

    /// Device capacity cannot be represented as a byte length.
    InvalidDeviceSize {
        /// Logical block count reported by the device.
        block_count: u64,
    },

    /// Bootstrap geometry does not safely describe this device.
    InvalidBootstrap(BootstrapError),

    /// Available restart pages could not supply an authoritative checkpoint.
    Selection(JournalRestartSelectionError),
}

/// Reads and selects restart pages from both journal replicas.
///
/// Bootstrap geometry is rechecked against the opened device before following
/// its journal references. Each replica starts with restart A at page zero and
/// restart B at page one. All four reads are attempted independently.
///
/// One page-sized buffer is reused after each successful read is parsed into
/// owned fields. Failed-read buffers are ignored. The operation allocates no
/// heap storage and performs no writes, flushes, repairs, or recovery replay.
///
/// # Arguments
///
/// * `device`    - Volume device with stable geometry during this operation.
/// * `bootstrap` - Validated bootstrap identifying the selected journal
///   arrangement. Its arrangement must remain stable while these pages are
///   read.
///
/// # Returns
///
/// Returns the selected checkpoint and all four page statuses, or a device,
/// bootstrap-geometry, or selection error. Callers must retain repair status.
pub(super) fn read_restart(
    device: &dyn BlockDevice,
    bootstrap: &Bootstrap,
) -> Result<JournalRestartSelection, JournalRestartDiscoveryError> {
    let block_size_bytes = device.block_size();
    if block_size_bytes != JOURNAL_PAGE_SIZE as u32 {
        return Err(JournalRestartDiscoveryError::UnsupportedBlockSize {
            block_size_bytes,
        });
    }

    let block_count = device.block_count();
    let volume_size_bytes = block_count
        .checked_mul(JOURNAL_PAGE_SIZE as u64)
        .ok_or(JournalRestartDiscoveryError::InvalidDeviceSize {block_count})?;
    bootstrap.validate_geometry(volume_size_bytes)
        .map_err(JournalRestartDiscoveryError::InvalidBootstrap)?;

    // Validated regions contain at least three pages and lie within the volume,
    // so adding one to either starting cluster cannot overflow or escape it.
    let blocks = [
        bootstrap.journal_a,
        bootstrap.journal_a + 1,
        bootstrap.journal_b,
        bootstrap.journal_b + 1,
    ];
    let mut parsed = [Err(JournalRestartReadError::Unreadable); 4];
    let mut page = [0u8; JOURNAL_PAGE_SIZE];
    for (index, &block_number) in blocks.iter().enumerate() {
        parsed[index] = match device.read_block(block_number, &mut page) {
            Ok(()) => JournalRestart::parse(
                &page,
                bootstrap.journal_uuid,
                bootstrap.journal_page_count,
            ).map_err(JournalRestartReadError::Invalid),
            Err(_) => Err(JournalRestartReadError::Unreadable),
        };
    }

    select_parsed_restart(parsed).map_err(
        JournalRestartDiscoveryError::Selection)
}

/// Selects the authoritative checkpoint across all physical restart pages.
///
/// Every available page is validated against the same journal identity and
/// allocation. Any same-generation disagreement is rejected, including among
/// older pages when a newer valid checkpoint exists. Otherwise, the highest
/// generation wins. Matching candidates use the first location in input order.
///
/// Selection performs no I/O, checkpoint publication, counter advancement, or
/// repair. It does not choose a whole journal replica for later recovery reads.
///
/// # Arguments
///
/// * `pages`                 - Replica-A restart-A/B, then replica-B
///   restart-A/B page buffers. `None` indicates a failed read of that location.
/// * `expected_journal_uuid` - Identity from validated bootstrap contents.
/// * `journal_page_count`    - Allocated pages per replica, including restarts.
///
/// # Returns
///
/// Returns selected contents, their source, and all page statuses. Returns
/// individual failures if no page is usable, or locations of conflicting pages.
pub(super) fn select_restart(
    pages: [Option<&[u8]>; 4],
    expected_journal_uuid: Uuid,
    journal_page_count: u64,
) -> Result<JournalRestartSelection, JournalRestartSelectionError> {
    let parsed = pages.map(|page| {
        page.ok_or(JournalRestartReadError::Unreadable).and_then(|page| {
            JournalRestart::parse(page, expected_journal_uuid, journal_page_count)
                .map_err(JournalRestartReadError::Invalid)
        })
    });
    select_parsed_restart(parsed)
}

/// Applies generation and conflict rules to independently parsed restart pages.
///
/// Both buffer-based selection and device discovery use this decision path.
/// Successful inputs must have been validated against the same journal identity
/// and allocation before calling this helper.
///
/// # Arguments
///
/// * `parsed` - Results in replica-A restart-A/B, then replica-B restart-A/B
///   order.
///
/// # Returns
///
/// Returns the authoritative checkpoint and page statuses, or a selection
/// error.
fn select_parsed_restart(
    parsed: [Result<JournalRestart, JournalRestartReadError>; 4],
) -> Result<JournalRestartSelection, JournalRestartSelectionError> {

    let mut failures = [JournalRestartReadError::Unreadable; 4];
    let mut selected: Option<(usize, JournalRestart)> = None;

    for (index, result) in parsed.iter().enumerate() {
        match *result {
            Ok(candidate) => {
                match selected {
                    None => selected = Some((index, candidate)),
                    Some((_, current))
                        if candidate.generation > current.generation => {
                            selected = Some((index, candidate));
                    }
                    _ => {}
                }
            }
            Err(error) => failures[index] = error,
        }
    }

    let Some((source_index, restart)) = selected else {
        return Err(JournalRestartSelectionError::NoUsablePage { failures });
    };

    // Check every valid pair, not only pages matching the winning generation.
    for first in 0..parsed.len() {
        if let Ok(a) = parsed[first] {
            for second in first + 1..parsed.len() {
                if let Ok(b) = parsed[second] {
                    if a.generation == b.generation && a != b {
                        return Err(
                            JournalRestartSelectionError::ConflictingPages {
                                generation: a.generation,
                                first: RESTART_LOCATIONS[first],
                                second: RESTART_LOCATIONS[second],
                            }
                        );
                    }
                }
            }
        }
    }

    let page_status = parsed.map(|result| {
        match result {
            Ok(candidate) if candidate.generation == restart.generation => {
                JournalRestartPageStatus::Matching
            }
            Ok(candidate) => JournalRestartPageStatus::OlderGeneration {
                generation: candidate.generation,
            },
            Err(error) => JournalRestartPageStatus::Unusable(error),
        }
    });

    Ok(JournalRestartSelection {
        restart,
        source: RESTART_LOCATIONS[source_index],
        page_status,
    })
}

/// Calculates restart CRC32C with its stored checksum field treated as zero.
///
/// # Arguments
///
/// * `page` - Complete restart page.
///
/// # Returns
///
/// Returns the checksum without copying or modifying the page.
fn restart_checksum(page: &[u8; JOURNAL_PAGE_SIZE]) -> u32 {
    let mut checksum = Crc32c::new();
    checksum.update(&page[..RESTART_CHECKSUM_OFFSET]);
    checksum.update(&[0; 4]);
    checksum.update(&page[RESTART_CHECKSUM_OFFSET + 4..]);
    checksum.finalize()
}

/// Errors encountered while parsing or serializing WRAP records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalWrapError {
    /// Input or output does not contain exactly one journal page.
    InvalidPageSize,

    /// Signature does not identify a journal record.
    InvalidSignature,

    /// Record version is unsupported.
    UnsupportedVersion(u16),

    /// Record type does not identify WRAP.
    UnexpectedRecordType(u16),

    /// Record contains unsupported flags.
    UnsupportedFlags(u32),

    /// Calculated and stored page checksums differ.
    ChecksumMismatch,

    /// At least one reserved byte is nonzero.
    NonzeroReservedBytes,

    /// Record belongs to another journal.
    WrongJournal,

    /// Record sequence differs from the scanner's expected sequence.
    WrongSequence,

    /// WRAP transaction ID/index/count are not zero/zero/one.
    InvalidControlFields,

    /// Ring position or skipped-page count does not describe the exact tail.
    InvalidGeometry,

    /// Next ring position is not zero.
    InvalidNextPosition,

    /// Stored next sequence does not immediately follow this record's sequence.
    InvalidNextSequence,

    /// Sequence zero is reserved.
    InvalidSequence,

    /// Advancing this record's sequence would overflow.
    SequenceExhausted,

    /// A checked field access failed within the fixed page layout.
    FieldAccess(CodecError),
}

impl From<CodecError> for JournalWrapError {
    /// Preserves a field-access failure in WRAP diagnostics.
    ///
    /// # Arguments
    ///
    /// * `error` - Error returned by a byte codec.
    ///
    /// # Returns
    ///
    /// Returns the corresponding WRAP field-access error.
    fn from(error: CodecError) -> Self {
        Self::FieldAccess(error)
    }
}

/// Explicit transition from a ring-tail position to ring page zero.
///
/// Skipped pages include the WRAP page itself and consume no additional
/// sequences. The publisher must make WRAP durable before writing the following
/// package at zero. This record does not authorize reuse of retained records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JournalWrap {
    /// Journal identity in canonical UUID byte order.
    pub journal_uuid: Uuid,

    /// Nonzero sequence assigned to this WRAP record.
    pub sequence: u64,

    /// Number of ring-tail pages skipped, including this record's page.
    pub skipped_page_count: u64,
}

impl JournalWrap {
    /// Serializes WRAP into a zero-padded memory page.
    ///
    /// The next position is fixed at zero and the next sequence is derived.
    /// All semantic checks precede modification of the output.
    ///
    /// # Arguments
    ///
    /// * `page`            - Destination containing exactly 4096 bytes.
    /// * `ring_page_count` - Ring capacity excluding restart pages.
    /// * `ring_position`   - Ring-relative page where this record will be
    ///   stored.
    ///
    /// # Returns
    ///
    /// Returns success, or a validation error. Size and semantic errors leave
    /// the output unchanged. No device I/O or durable publication is performed.
    pub fn write_to(
        &self,
        page: &mut [u8],
        ring_page_count: u64,
        ring_position: u64,
    ) -> Result<(), JournalWrapError> {
        let page: &mut [u8; JOURNAL_PAGE_SIZE] = page
            .try_into()
            .map_err(|_| JournalWrapError::InvalidPageSize)?;
        let next_sequence = self.validate(ring_page_count, ring_position)?;

        page.fill(0);
        write_bytes(page, 0, &JOURNAL_SIGNATURE)?;
        write_u16(page, 8, JOURNAL_VERSION)?;
        write_u16(page, 10, WRAP_TYPE)?;
        write_bytes(page, 16, self.journal_uuid.as_bytes())?;
        write_u64(page, 32, self.sequence)?;
        write_u32(page, 52, 1)?;
        write_u64(page, 64, self.skipped_page_count)?;
        write_u64(page, 80, next_sequence)?;

        let checksum = control_page_checksum(page);
        write_u32(page, CONTROL_CHECKSUM_OFFSET, checksum)?;

        Ok(())
    }

    /// Parses WRAP against its expected identity, sequence, and ring location.
    ///
    /// A checksum-valid page cannot redirect recovery unless its sequence
    /// matches the scanner and its skip reaches exactly the observed ring end.
    ///
    /// # Arguments
    ///
    /// * `page`                  - Complete serialized WRAP page.
    /// * `expected_journal_uuid` - Journal identity expected by the scanner.
    /// * `expected_sequence`     - Sequence expected at the observed location.
    /// * `ring_page_count`       - Ring capacity excluding restart pages.
    /// * `ring_position`         - Actual ring-relative location from which
    ///   the page came.
    ///
    /// # Returns
    ///
    /// Returns validated WRAP contents, or a specific validation error.
    pub fn parse(
        page: &[u8],
        expected_journal_uuid: Uuid,
        expected_sequence: u64,
        ring_page_count: u64,
        ring_position: u64,
    ) -> Result<Self, JournalWrapError> {
        let page: &[u8; JOURNAL_PAGE_SIZE] = page
            .try_into()
            .map_err(|_| JournalWrapError::InvalidPageSize)?;

        if read_bytes::<8>(page, 0)? != JOURNAL_SIGNATURE {
            return Err(JournalWrapError::InvalidSignature);
        }

        let version = read_u16(page, 8)?;
        if version != JOURNAL_VERSION {
            return Err(JournalWrapError::UnsupportedVersion(version));
        }

        let record_type = read_u16(page, 10)?;
        if record_type != WRAP_TYPE {
            return Err(JournalWrapError::UnexpectedRecordType(record_type));
        }

        let flags = read_u32(page, 12)?;
        if flags != 0 {
            return Err(JournalWrapError::UnsupportedFlags(flags));
        }

        if read_u32(page, CONTROL_CHECKSUM_OFFSET)? != control_page_checksum(
            page)
        {
            return Err(JournalWrapError::ChecksumMismatch);
        }

        if page[60..64].iter().chain(page[88..].iter()).any(|&byte| byte != 0) {
            return Err(JournalWrapError::NonzeroReservedBytes);
        }

        if read_u64(page, 40)? != 0
            || read_u32(page, 48)? != 0
            || read_u32(page, 52)? != 1
        {
            return Err(JournalWrapError::InvalidControlFields);
        }

        if read_u64(page, 72)? != 0 {
            return Err(JournalWrapError::InvalidNextPosition);
        }

        let record = Self {
            journal_uuid: Uuid::from_bytes(read_bytes::<16>(page, 16)?),
            sequence: read_u64(page, 32)?,
            skipped_page_count: read_u64(page, 64)?,
        };
        if record.journal_uuid != expected_journal_uuid {
            return Err(JournalWrapError::WrongJournal);
        }

        let next_sequence = record.validate(ring_page_count, ring_position)?;
        if record.sequence != expected_sequence {
            return Err(JournalWrapError::WrongSequence);
        }

        if read_u64(page, 80)? != next_sequence {
            return Err(JournalWrapError::InvalidNextSequence);
        }

        Ok(record)
    }

    /// Checks sequence advancement and the exact number of remaining ring
    /// pages.
    ///
    /// # Arguments
    ///
    /// * `ring_page_count` - Ring capacity excluding restart pages.
    /// * `ring_position`   - Ring-relative location of the WRAP record.
    ///
    /// # Returns
    ///
    /// Returns the next sequence, or a sequence/geometry validation error.
    fn validate(
        &self,
        ring_page_count: u64,
        ring_position: u64,
    ) -> Result<u64, JournalWrapError> {
        if self.sequence == 0 {
            return Err(JournalWrapError::InvalidSequence);
        }

        let next_sequence = self.sequence.checked_add(1)
            .ok_or(JournalWrapError::SequenceExhausted)?;

        if ring_page_count == 0
            || ring_position >= ring_page_count
            || self.skipped_page_count != ring_page_count - ring_position
        {
            return Err(JournalWrapError::InvalidGeometry);
        }

        Ok(next_sequence)
    }
}

/// Durability promise represented by a transaction marker.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalMarkerType {
    /// Undo information must be durable before normal metadata writes begin.
    Prepared = PREPARED_TYPE,

    /// Changed normal metadata must be durable before this marker is published.
    Commit = COMMIT_TYPE,
}

impl JournalMarkerType {
    /// Gets this marker's package-relative page index.
    ///
    /// # Arguments
    ///
    /// * `plan` - Validated transaction package layout.
    ///
    /// # Returns
    ///
    /// Returns the PREPARED or COMMIT index from the plan.
    fn page_index(self, plan: &JournalPackagePlan) -> u32 {
        match self {
            Self::Prepared => plan.prepared_page_index,
            Self::Commit => plan.commit_page_index,
        }
    }
}

/// Errors encountered while parsing or serializing transaction markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalMarkerError {
    /// Input or output does not contain exactly one journal page.
    InvalidPageSize,

    /// Signature does not identify a journal record.
    InvalidSignature,

    /// Record version is unsupported.
    UnsupportedVersion(u16),

    /// Record type identifies neither PREPARED nor COMMIT.
    UnexpectedRecordType(u16),

    /// Record contains unsupported flags.
    UnsupportedFlags(u32),

    /// Calculated and stored page checksums differ.
    ChecksumMismatch,

    /// At least one reserved byte is nonzero.
    NonzeroReservedBytes,

    /// Record belongs to another journal.
    WrongJournal,

    /// Transaction identity differs from the scanner's expected transaction.
    WrongTransaction,

    /// Package would require WRAP instead of fitting at its declared start.
    InvalidPackagePlacement,

    /// Manifest or total-package count disagrees with the image count.
    InvalidPackageCounts,

    /// Package-relative marker index disagrees with its marker type.
    WrongPageIndex,

    /// Stored sequence does not equal transaction ID plus marker index.
    WrongSequence,

    /// Observed ring position does not match the package's marker position.
    WrongPosition,

    /// Package geometry or sequence range could not be planned.
    Plan(JournalPlanError),

    /// A checked field access failed within the fixed page layout.
    FieldAccess(CodecError),
}

impl From<CodecError> for JournalMarkerError {
    /// Preserves a field-access failure in marker diagnostics.
    ///
    /// # Arguments
    ///
    /// * `error` - Error returned by a byte codec.
    ///
    /// # Returns
    ///
    /// Returns the corresponding marker field-access error.
    fn from(error: CodecError) -> Self {
        Self::FieldAccess(error)
    }
}

/// PREPARED or COMMIT contents independent of their serialized representation.
///
/// Counts, indexes, and this page's sequence are derived from package geometry.
/// PREPARED and COMMIT occupy separate pages; COMMIT does not overwrite
/// PREPARED. The manifest checksum is carried here, not independently verified
/// by parsing. Recovery must validate the ordered manifests and compare their
/// complete CRC before accepting either marker as evidence for a transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JournalMarker {
    /// Durability promise and corresponding record type.
    pub marker_type: JournalMarkerType,

    /// Journal identity in canonical UUID byte order.
    pub journal_uuid: Uuid,

    /// First package sequence, also used as its transaction identity.
    pub transaction_id: u64,

    /// Number of physical before-image pages in the package.
    pub before_image_count: u32,

    /// Streaming CRC32C over all manifest pages with their CRC fields zeroed.
    pub manifest_checksum: u32,
}

impl JournalMarker {
    /// Serializes a marker after validating the complete package layout.
    ///
    /// Counts, index, and sequence are derived rather than supplied separately.
    /// All semantic checks precede modification of the output.
    ///
    /// # Arguments
    ///
    /// * `page`                    - Destination containing exactly 4096 bytes.
    /// * `ring_page_count`         - Ring capacity excluding restart pages.
    /// * `package_start_ring_page` - Ring position of the first manifest.
    ///
    /// # Returns
    ///
    /// Returns success, or a validation error. Size and semantic errors leave
    /// output unchanged. This writes memory only and makes no durability
    /// promise.
    pub fn write_to(
        &self,
        page: &mut [u8],
        ring_page_count: u64,
        package_start_ring_page: u64,
    ) -> Result<(), JournalMarkerError> {
        let page: &mut [u8; JOURNAL_PAGE_SIZE] = page
            .try_into()
            .map_err(|_| JournalMarkerError::InvalidPageSize)?;
        let plan = self.validate_layout(
            ring_page_count, package_start_ring_page)?;
        let page_index = self.marker_type.page_index(&plan);
        // The checked package sequence range includes both marker indexes.
        let sequence = self.transaction_id + u64::from(page_index);

        page.fill(0);
        write_bytes(page, 0, &JOURNAL_SIGNATURE)?;
        write_u16(page, 8, JOURNAL_VERSION)?;
        write_u16(page, 10, self.marker_type as u16)?;
        write_bytes(page, 16, self.journal_uuid.as_bytes())?;
        write_u64(page, 32, sequence)?;
        write_u64(page, 40, self.transaction_id)?;
        write_u32(page, 48, page_index)?;
        write_u32(page, 52, plan.package_page_count)?;
        write_u32(page, 64, plan.manifest_page_count)?;
        write_u32(page, 68, self.before_image_count)?;
        write_u32(page, 72, self.manifest_checksum)?;

        let checksum = control_page_checksum(page);
        write_u32(page, CONTROL_CHECKSUM_OFFSET, checksum)?;

        Ok(())
    }

    /// Parses a marker against its expected transaction and observed location.
    ///
    /// Package counts establish the required marker index and sequence. The
    /// complete package must fit contiguously at its supplied start position.
    /// Manifest contents and the marker's durability promise require subsequent
    /// recovery validation.
    ///
    /// # Arguments
    ///
    /// * `page`                    - Complete serialized marker page.
    /// * `expected_journal_uuid`   - Journal identity expected by the scanner.
    /// * `expected_transaction_id` - Transaction currently being examined.
    /// * `ring_page_count`         - Ring capacity excluding restart pages.
    /// * `package_start_ring_page` - Ring position of the first manifest.
    /// * `marker_ring_page`        - Actual ring position from which this
    ///   marker was read.
    ///
    /// # Returns
    ///
    /// Returns validated marker fields, including the stored manifest checksum,
    /// or a specific validation error.
    pub fn parse(
        page: &[u8],
        expected_journal_uuid: Uuid,
        expected_transaction_id: u64,
        ring_page_count: u64,
        package_start_ring_page: u64,
        marker_ring_page: u64,
    ) -> Result<Self, JournalMarkerError> {
        let page: &[u8; JOURNAL_PAGE_SIZE] = page
            .try_into()
            .map_err(|_| JournalMarkerError::InvalidPageSize)?;

        if read_bytes::<8>(page, 0)? != JOURNAL_SIGNATURE {
            return Err(JournalMarkerError::InvalidSignature);
        }

        let version = read_u16(page, 8)?;
        if version != JOURNAL_VERSION {
            return Err(JournalMarkerError::UnsupportedVersion(version));
        }

        let marker_type = match read_u16(page, 10)? {
            PREPARED_TYPE => JournalMarkerType::Prepared,
            COMMIT_TYPE => JournalMarkerType::Commit,
            other => return Err(
                JournalMarkerError::UnexpectedRecordType(other)),
        };

        let flags = read_u32(page, 12)?;
        if flags != 0 {
            return Err(JournalMarkerError::UnsupportedFlags(flags));
        }

        if read_u32(page, CONTROL_CHECKSUM_OFFSET)? != control_page_checksum(
            page)
        {
            return Err(JournalMarkerError::ChecksumMismatch);
        }

        if page[60..64].iter().chain(page[76..].iter()).any(|&byte| byte != 0) {
            return Err(JournalMarkerError::NonzeroReservedBytes);
        }

        let marker = Self {
            marker_type,
            journal_uuid: Uuid::from_bytes(read_bytes::<16>(page, 16)?),
            transaction_id: read_u64(page, 40)?,
            before_image_count: read_u32(page, 68)?,
            manifest_checksum: read_u32(page, 72)?,
        };
        if marker.journal_uuid != expected_journal_uuid {
            return Err(JournalMarkerError::WrongJournal);
        }
        if marker.transaction_id != expected_transaction_id {
            return Err(JournalMarkerError::WrongTransaction);
        }

        let plan = marker.validate_layout(
            ring_page_count, package_start_ring_page)?;
        if read_u32(page, 52)? != plan.package_page_count
            || read_u32(page, 64)? != plan.manifest_page_count
        {
            return Err(JournalMarkerError::InvalidPackageCounts);
        }

        let page_index = marker_type.page_index(&plan);
        if read_u32(page, 48)? != page_index {
            return Err(JournalMarkerError::WrongPageIndex);
        }

        // The checked package fits both its ring interval and sequence range.
        if read_u64(page, 32)? != marker.transaction_id + u64::from(page_index)
        {
            return Err(JournalMarkerError::WrongSequence);
        }
        if marker_ring_page != package_start_ring_page + u64::from(page_index) {
            return Err(JournalMarkerError::WrongPosition);
        }

        Ok(marker)
    }

    /// Plans the marker's package without allowing an implicit move to ring
    /// zero.
    ///
    /// # Arguments
    ///
    /// * `ring_page_count`         - Ring capacity excluding restart pages.
    /// * `package_start_ring_page` - Required position of the first manifest.
    ///
    /// # Returns
    ///
    /// Returns the checked contiguous layout, or a planning/placement error.
    fn validate_layout(
        &self,
        ring_page_count: u64,
        package_start_ring_page: u64,
    ) -> Result<JournalPackagePlan, JournalMarkerError> {
        let plan = plan_package(
            self.before_image_count,
            ring_page_count,
            package_start_ring_page,
            self.transaction_id,
        ).map_err(JournalMarkerError::Plan)?;

        if plan.wrap.is_some() {
            return Err(JournalMarkerError::InvalidPackagePlacement);
        }

        Ok(plan)
    }
}

/// Errors encountered while checksumming or verifying saved before-images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalImageError {
    /// A before-image must contain exactly one 4096-byte page.
    InvalidPageSize,

    /// Transaction identity zero is reserved.
    InvalidTransaction,

    /// Image bytes or their supplied identity differ from the recorded
    /// checksum.
    ChecksumMismatch {
        /// Checksum stored in the validated manifest descriptor.
        expected: u32,
        /// Checksum calculated from the supplied identity and image bytes.
        actual: u32,
    },
}

/// Identity bound into the checksum of one raw before-image page.
///
/// The checksum input is the eight bytes CRAPUNDO, journal version u16,
/// canonical journal UUID bytes, transaction ID u64, image index u32, target
/// page number u64, and all 4096 image bytes, in that order. Numeric fields
/// use little-endian encoding without padding.
///
/// This prefix is not stored in the raw image page. Manifest descriptors carry
/// the resulting checksum. Callers must separately validate descriptor
/// membership and target bounds/exclusions before restoring any data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JournalImageIdentity {
    /// Journal identity expected by the transaction.
    pub journal_uuid: Uuid,

    /// Nonzero transaction identity, equal to its first package sequence.
    pub transaction_id: u64,

    /// Zero-based index among the transaction's saved before-images.
    pub image_index: u32,

    /// Volume-relative physical metadata-page number, in 4096-byte pages.
    pub target_page_number: u64,
}

impl JournalImageIdentity {
    /// Calculates CRC32C over this identity and one complete before-image.
    ///
    /// The identity prefix and image are streamed without allocating or
    /// assembling a combined buffer. This checks byte length and the reserved
    /// transaction identity; it does not validate package or target geometry.
    ///
    /// # Arguments
    ///
    /// * `image` - Raw contents of the physical page before modification.
    ///
    /// # Returns
    ///
    /// Returns the identity-bound checksum, `InvalidPageSize` for an incorrect
    /// image length, or `InvalidTransaction` for transaction identity zero.
    pub fn checksum(&self, image: &[u8]) -> Result<u32, JournalImageError> {
        if image.len() != JOURNAL_PAGE_SIZE {
            return Err(JournalImageError::InvalidPageSize);
        }

        if self.transaction_id == 0 {
            return Err(JournalImageError::InvalidTransaction);
        }

        let mut checksum = Crc32c::new();
        checksum.update(&IMAGE_CHECKSUM_PREFIX);
        checksum.update(&JOURNAL_VERSION.to_le_bytes());
        checksum.update(self.journal_uuid.as_bytes());
        checksum.update(&self.transaction_id.to_le_bytes());
        checksum.update(&self.image_index.to_le_bytes());
        checksum.update(&self.target_page_number.to_le_bytes());
        checksum.update(image);

        Ok(checksum.finalize())
    }

    /// Verifies before-image bytes against their manifest descriptor's
    /// checksum.
    ///
    /// The caller supplies identity fields from the expected transaction and
    /// validated descriptor. Successful verification does not authorize a
    /// write to the target page or establish that rollback is required.
    ///
    /// # Arguments
    ///
    /// * `image`             - Raw before-image bytes to verify.
    /// * `expected_checksum` - Checksum from the validated manifest descriptor.
    ///
    /// # Returns
    ///
    /// Returns success for matching contents and identity, a size/transaction
    /// error, or `ChecksumMismatch` retaining expected and calculated values.
    pub fn verify(
        &self,
        image: &[u8],
        expected_checksum: u32,
    ) -> Result<(), JournalImageError> {
        let actual = self.checksum(image)?;

        if actual != expected_checksum {
            return Err(JournalImageError::ChecksumMismatch {
                expected: expected_checksum,
                actual,
            });
        }

        Ok(())
    }
}

/// Calculates a control-page CRC with its checksum field treated as zero.
///
/// # Arguments
///
/// * `page` - Complete transaction-control page.
///
/// # Returns
///
/// Returns CRC32C without copying or modifying the page.
fn control_page_checksum(page: &[u8; JOURNAL_PAGE_SIZE]) -> u32 {
    let mut checksum = Crc32c::new();
    checksum.update(&page[..CONTROL_CHECKSUM_OFFSET]);
    checksum.update(&[0; 4]);
    checksum.update(&page[CONTROL_CHECKSUM_OFFSET + 4..]);
    checksum.finalize()
}

/// Before-image descriptors per 4096-byte manifest page.
///
/// A manifest has a 96-byte header and 16-byte descriptors:
/// `(4096 - 96) / 16 = 250`.
const DESCRIPTORS_PER_MANIFEST: u32 = 250;

/// Reasons a journal package cannot be planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JournalPlanError {
    /// Ring is empty or the append position lies outside it.
    InvalidRingGeometry,

    /// Sequence zero is reserved and cannot identify a record.
    InvalidSequence,

    /// Package page count cannot be represented by its on-disk u32 field.
    PackagePageCountOverflow,

    /// The complete package exceeds the ring's total page count.
    PackageExceedsRing,

    /// The required sequence range would overflow its exclusive upper bound.
    SequenceExhausted,
}

/// WRAP record required before the planned transaction package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JournalWrapPlan {
    /// Ring-relative page at which to write the WRAP record.
    pub ring_position: u64,

    /// Tail pages skipped through ring end, including the WRAP page itself.
    pub skipped_page_count: u64,

    /// Sequence assigned to WRAP; the transaction begins at the next sequence.
    pub sequence: u64,
}

/// Checked layout of one transaction package and any preceding WRAP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JournalPackagePlan {
    /// Number of manifest pages, including one for a zero-image package.
    pub manifest_page_count: u32,

    /// Number of raw before-image pages.
    pub before_image_count: u32,

    /// Manifest, image, and marker pages, excluding WRAP and skipped tail.
    pub package_page_count: u32,

    /// Package-relative index of the PREPARED marker.
    pub prepared_page_index: u32,

    /// Package-relative index of the COMMIT marker.
    pub commit_page_index: u32,

    /// Ring-relative position of the package's first manifest.
    pub package_start_ring_page: u64,

    /// Ring-relative append position after the complete package.
    pub next_append_ring_page: u64,

    /// First package sequence, also used as its transaction identity.
    pub transaction_id: u64,

    /// Exclusive sequence upper bound after WRAP and all package pages.
    pub next_sequence: u64,

    /// Required WRAP record, absent when the package fits the remaining tail.
    pub wrap: Option<JournalWrapPlan>,
}

/// Plans a contiguous transaction package using the proposed append state.
///
/// Manifest count is `max(1, ceil(before_image_count / 250))`. PREPARED and
/// COMMIT follow the images. Exact-end placement advances directly to ring
/// position zero without WRAP. Otherwise, insufficient tail space requires
/// one WRAP sequence before the package starts at zero.
///
/// The exclusive sequence upper bound must be representable. Sequence values
/// never wrap, even when ring positions wrap.
///
/// # Arguments
///
/// * `before_image_count` - Number of physical before-image pages to save.
/// * `ring_page_count`    - Ring capacity excluding the two restart pages.
/// * `append_ring_page`   - Proposed append position inside the ring.
/// * `next_sequence`      - Proposed next unassigned, nonzero sequence.
///
/// # Returns
///
/// Returns a complete placement and sequence plan, or an error for invalid
/// geometry, capacity, or exhausted arithmetic. No persistent state changes.
pub(super) fn plan_package(
    before_image_count: u32,
    ring_page_count: u64,
    append_ring_page: u64,
    next_sequence: u64,
) -> Result<JournalPackagePlan, JournalPlanError> {
    if ring_page_count == 0 || append_ring_page >= ring_page_count {
        return Err(JournalPlanError::InvalidRingGeometry);
    }

    if next_sequence == 0 {
        return Err(JournalPlanError::InvalidSequence);
    }

    // Quotient plus remainder avoids overflowing an intermediate N + 249.
    let manifest_page_count = (
        before_image_count / DESCRIPTORS_PER_MANIFEST
        + u32::from(before_image_count % DESCRIPTORS_PER_MANIFEST != 0)
    ).max(1);
    let package_page_count = manifest_page_count
        .checked_add(before_image_count)
        .and_then(|count| count.checked_add(2))
        .ok_or(JournalPlanError::PackagePageCountOverflow)?;
    if u64::from(package_page_count) > ring_page_count {
        return Err(JournalPlanError::PackageExceedsRing);
    }

    let tail_page_count = ring_page_count - append_ring_page;
    let needs_wrap = u64::from(package_page_count) > tail_page_count;
    let transaction_id = next_sequence
        .checked_add(u64::from(needs_wrap))
        .ok_or(JournalPlanError::SequenceExhausted)?;
    let sequence_end = transaction_id
        .checked_add(u64::from(package_page_count))
        .ok_or(JournalPlanError::SequenceExhausted)?;

    let package_start_ring_page = if needs_wrap {
        0
    } else {
        append_ring_page
    };

    // Capacity and tail checks prove this sum cannot exceed ring_page_count.
    let package_end = package_start_ring_page + u64::from(package_page_count);
    let next_append_ring_page = if package_end == ring_page_count {
        0
    } else {
        package_end
    };
    let wrap = if needs_wrap {
        Some(JournalWrapPlan {
            ring_position: append_ring_page,
            skipped_page_count: tail_page_count,
            sequence: next_sequence,
        })
    } else {
        None
    };

    Ok(JournalPackagePlan {
        manifest_page_count,
        before_image_count,
        package_page_count,
        prepared_page_index: package_page_count - 2,
        commit_page_index: package_page_count - 1,
        package_start_ring_page,
        next_append_ring_page,
        transaction_id,
        next_sequence: sequence_end,
        wrap,
    })
}
