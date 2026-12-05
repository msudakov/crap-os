//! Bootstrap layout, checksum, geometry, and selection regression tests.
//!
//! Literal field bytes provide an independent serialization fixture. Mutations
//! with recomputed checksums exercise validation beyond checksum comparison.

#![allow(dead_code)]

use super::super::bootstrap::{
    read_bootstrap, select_bootstrap, Bootstrap, BootstrapDiscoveryError,
    BootstrapError, BootstrapLocation,
    BootstrapPeerStatus, BootstrapReadError, BootstrapSelection,
    BootstrapSelectionError, PAGE_SIZE,
};
use crate::crypto::Uuid;
use crate::crypto::checksum::crc32c;
use super::block_device::{IoOperation, TestBlockDevice};
use crate::file_system::virtual_fs::driver::BlockDevice;
use crate::file_system::virtual_fs::types::FileSystemError;

/// Runs bootstrap serialization, malformed-record, geometry, and selection
/// checks.
///
/// # Panics
///
/// Panics if any bootstrap regression assertion fails.
pub(super) fn run() {
    crate::sprintln!("[*] CrapFS: bootstrap serialization");
    test_serialization();

    crate::sprintln!("[*] CrapFS: bootstrap validation");
    test_validation();

    crate::sprintln!("[*] CrapFS: bootstrap geometry");
    test_geometry();

    crate::sprintln!("[*] CrapFS: bootstrap copy selection");
    test_selection();

    crate::sprintln!("[*] CrapFS: bootstrap selection failures");
    test_selection_failures();

    crate::sprintln!("[*] CrapFS: bootstrap device discovery");
    test_device_discovery();

    crate::sprintln!("[*] CrapFS: bootstrap device read failures");
    test_device_read_failures();

    crate::sprintln!("[*] CrapFS: bootstrap device geometry");
    test_device_geometry();
}

/// Creates a device with both fixture bootstrap pages durably stored.
///
/// # Returns
///
/// Returns sparse storage whose bootstrap pages survive simulated crashes.
///
/// # Panics
///
/// Panics if fixture serialization or device initialization fails.
fn bootstrap_device() -> TestBlockDevice {
    let bootstrap = fixture();
    let device = TestBlockDevice::new(
        bootstrap.volume_size_bytes / PAGE_SIZE as u64,
    );
    let mut page = [0; PAGE_SIZE];
    bootstrap.write_to(&mut page).unwrap();
    device.write_block(16, &page).unwrap();
    device.write_block(device.block_count() - 1, &page).unwrap();
    device.flush().unwrap();
    device.crash();
    device
}

/// Checks discovery from durable pages and fallback after an interrupted write.
///
/// # Panics
///
/// Panics if device discovery loses selection details or performs writes/flushes.
fn test_device_discovery() {
    use BootstrapLocation::{A, B};
    use BootstrapPeerStatus::{Matching, OlderGeneration, Unusable};
    use BootstrapReadError::Invalid;

    let bootstrap = fixture();
    let device = bootstrap_device();
    let last_block = device.block_count() - 1;
    assert_eq!(
        read_bootstrap(&device),
        Ok(BootstrapSelection {
            bootstrap,
            source: A,
            peer_status: Matching,
        }),
    );
    assert_eq!(device.resident_page_count(), 2);

    let newer = Bootstrap {
        generation: bootstrap.generation + 1,
        catalog_a: 0x30,
        ..bootstrap
    };
    let mut page = [0; PAGE_SIZE];
    newer.write_to(&mut page).unwrap();
    device.write_block(last_block, &page).unwrap();

    // Persist the new generation without its new CRC, then lose pending data.
    device.persist_bytes(last_block, 32, 8).unwrap();
    device.crash();
    assert_eq!(
        read_bootstrap(&device),
        Ok(BootstrapSelection {
            bootstrap,
            source: A,
            peer_status: Unusable(Invalid(BootstrapError::ChecksumMismatch)),
        }),
    );

    device.write_block(last_block, &page).unwrap();
    device.flush().unwrap();
    device.crash();
    assert_eq!(
        read_bootstrap(&device),
        Ok(BootstrapSelection {
            bootstrap: newer,
            source: B,
            peer_status: OlderGeneration { generation: bootstrap.generation },
        }),
    );

    // Discovery reports degraded redundancy without trying to repair it.
    device.write_block(16, &[0; PAGE_SIZE]).unwrap();
    device.flush().unwrap();
    device.crash();
    device.fail_next(IoOperation::Write);
    device.fail_next(IoOperation::Flush);
    let selected = read_bootstrap(&device).unwrap();
    assert_eq!(
        selected,
        BootstrapSelection {
            bootstrap: newer,
            source: B,
            peer_status: Unusable(Invalid(BootstrapError::InvalidSignature)),
        },
    );
    assert!(selected.needs_repair());

    // Both scheduled faults remain pending because discovery performs only reads.
    assert_eq!(
        device.write_block(16, &page),
        Err(FileSystemError::DiskWriteError),
    );
    assert_eq!(device.flush(), Err(FileSystemError::DiskWriteError));
}

/// Checks independent read failures, blank storage, and conflicting device pages.
///
/// # Panics
///
/// Panics if either location is skipped or failure diagnostics are incorrect.
fn test_device_read_failures() {
    use BootstrapDiscoveryError::Selection;
    use BootstrapLocation::{A, B};
    use BootstrapPeerStatus::{Matching, Unusable};
    use BootstrapReadError::{Invalid, Unreadable};
    use BootstrapSelectionError::{ConflictingCopies, NoUsableCopy};

    let bootstrap = fixture();
    let device = bootstrap_device();
    let last_block = device.block_count() - 1;

    device.fail_next(IoOperation::Read);
    assert_eq!(
        read_bootstrap(&device),
        Ok(BootstrapSelection {
            bootstrap,
            source: B,
            peer_status: Unusable(Unreadable),
        }),
    );
    device.fail_read_at(last_block);
    assert_eq!(
        read_bootstrap(&device),
        Ok(BootstrapSelection {
            bootstrap,
            source: A,
            peer_status: Unusable(Unreadable),
        }),
    );
    device.fail_next(IoOperation::Read);
    device.fail_read_at(last_block);
    assert_eq!(
        read_bootstrap(&device),
        Err(Selection(NoUsableCopy {
            copy_a: Unreadable,
            copy_b: Unreadable,
        })),
    );
    assert_eq!(
        read_bootstrap(&device),
        Ok(BootstrapSelection {
            bootstrap,
            source: A,
            peer_status: Matching,
        }),
    );

    let blank = TestBlockDevice::new(device.block_count());
    assert_eq!(
        read_bootstrap(&blank),
        Err(Selection(NoUsableCopy {
            copy_a: Invalid(BootstrapError::InvalidSignature),
            copy_b: Invalid(BootstrapError::InvalidSignature),
        })),
    );

    let conflicting = Bootstrap { catalog_a: 0x30, ..bootstrap };
    let mut page = [0; PAGE_SIZE];
    conflicting.write_to(&mut page).unwrap();
    device.write_block(last_block, &page).unwrap();
    device.flush().unwrap();
    device.crash();
    assert_eq!(
        read_bootstrap(&device),
        Err(Selection(ConflictingCopies {
            generation: bootstrap.generation,
        })),
    );
}

/// Device exposing only geometry; any storage operation is a test failure.
struct GeometryOnlyDevice {
    /// Reported logical block size, in bytes.
    block_size_bytes: u32,
    /// Reported logical block count.
    block_count: u64,
}

impl BlockDevice for GeometryOnlyDevice {
    /// Gets the configured logical block size.
    ///
    /// # Returns
    ///
    /// Returns the fixture's block size in bytes.
    fn block_size(&self) -> u32 {
        self.block_size_bytes
    }

    /// Gets the configured capacity.
    ///
    /// # Returns
    ///
    /// Returns the fixture's logical block count.
    fn block_count(&self) -> u64 {
        self.block_count
    }

    /// Rejects unexpected reads during geometry validation.
    ///
    /// # Arguments
    ///
    /// * `_block_number` - Block whose unexpected read was attempted.
    /// * `_buffer` - Destination of the unexpected read.
    ///
    /// # Panics
    ///
    /// Always panics; invalid geometry must be rejected before storage access.
    fn read_block(
        &self,
        _block_number: u64,
        _buffer: &mut [u8],
    ) -> Result<(), FileSystemError> {
        panic!("Bootstrap discovery read a device with invalid geometry");
    }

    /// Rejects writes, which bootstrap discovery must never perform.
    ///
    /// # Arguments
    ///
    /// * `_block_number` - Block whose unexpected write was attempted.
    /// * `_buffer` - Source of the unexpected write.
    ///
    /// # Panics
    ///
    /// Always panics because discovery is read-only.
    fn write_block(
        &self,
        _block_number: u64,
        _buffer: &[u8],
    ) -> Result<(), FileSystemError> {
        panic!("Bootstrap discovery attempted a device write");
    }

    /// Rejects flushes, which bootstrap discovery must never perform.
    ///
    /// # Panics
    ///
    /// Always panics because discovery requires no flush.
    fn flush(&self) -> Result<(), FileSystemError> {
        panic!("Bootstrap discovery attempted a device flush");
    }
}

/// Checks unsupported geometry and overflowing capacities before device I/O.
///
/// # Panics
///
/// Panics if invalid geometry is accepted or any storage operation is attempted.
fn test_device_geometry() {
    for block_size_bytes in [0, 512, 8192] {
        let device = GeometryOnlyDevice {
            block_size_bytes,
            block_count: 262_144,
        };
        assert_eq!(
            read_bootstrap(&device),
            Err(BootstrapDiscoveryError::UnsupportedBlockSize {
                block_size_bytes,
            }),
        );
    }
    for block_count in [0, 16, 17, u64::MAX] {
        let device = GeometryOnlyDevice {
            block_size_bytes: 4096,
            block_count,
        };
        assert_eq!(
            read_bootstrap(&device),
            Err(BootstrapDiscoveryError::InvalidBlockCount { block_count }),
        );
    }
}

/// Checks selected contents, their source, and the other page's condition.
///
/// Maximum-generation coverage verifies that selection does not interpret
/// generation values as wrapping counters.
///
/// # Panics
///
/// Panics if selection loses contents, source, failure details, or repair
/// state.
fn test_selection() {
    use BootstrapLocation::{A, B};
    use BootstrapPeerStatus::{Matching, OlderGeneration, Unusable};
    use BootstrapReadError::{Invalid, Unreadable};

    let bootstrap = fixture();
    let size = bootstrap.volume_size_bytes;
    let mut page_a = [0; PAGE_SIZE];
    let mut page_b = [0; PAGE_SIZE];
    bootstrap.write_to(&mut page_a).unwrap();
    bootstrap.write_to(&mut page_b).unwrap();

    let matching = BootstrapSelection {
        bootstrap,
        source: A,
        peer_status: Matching,
    };
    assert_eq!(
        select_bootstrap(Some(&page_a), Some(&page_b), size),
        Ok(matching),
    );
    assert!(!matching.needs_repair());

    let unreadable_peer = BootstrapSelection {
        peer_status: Unusable(Unreadable),
        ..matching
    };
    assert_eq!(
        select_bootstrap(Some(&page_a), None, size),
        Ok(unreadable_peer),
    );
    assert_eq!(
        select_bootstrap(None, Some(&page_b), size),
        Ok(BootstrapSelection { source: B, ..unreadable_peer }),
    );
    assert!(unreadable_peer.needs_repair());

    let newer = Bootstrap {
        generation: u64::MAX,
        catalog_a: 0x30,
        ..bootstrap
    };
    newer.write_to(&mut page_b).unwrap();

    let older_peer = BootstrapSelection {
        bootstrap: newer,
        source: B,
        peer_status: OlderGeneration { generation: bootstrap.generation },
    };
    assert_eq!(
        select_bootstrap(Some(&page_a), Some(&page_b), size),
        Ok(older_peer),
    );
    assert_eq!(
        select_bootstrap(Some(&page_b), Some(&page_a), size),
        Ok(BootstrapSelection { source: A, ..older_peer }),
    );
    assert!(older_peer.needs_repair());

    // A rejected newer page must retain its exact failure in the result.
    page_b[0] = 0;
    let invalid_peer = BootstrapSelection {
        peer_status: Unusable(Invalid(BootstrapError::InvalidSignature)),
        ..matching
    };
    assert_eq!(
        select_bootstrap(Some(&page_a), Some(&page_b), size),
        Ok(invalid_peer),
    );
    assert_eq!(
        select_bootstrap(Some(&page_b), Some(&page_a), size),
        Ok(BootstrapSelection { source: B, ..invalid_peer }),
    );
    assert!(invalid_peer.needs_repair());

    // Preserve checksum failure separately from an unreadable page.
    bootstrap.write_to(&mut page_b).unwrap();
    page_b[112] ^= 1;
    let checksum_peer = BootstrapSelection {
        peer_status: Unusable(Invalid(BootstrapError::ChecksumMismatch)),
        ..matching
    };
    assert_eq!(
        select_bootstrap(Some(&page_a), Some(&page_b), size),
        Ok(checksum_peer),
    );
    assert_eq!(
        select_bootstrap(Some(&page_b), Some(&page_a), size),
        Ok(BootstrapSelection { source: B, ..checksum_peer }),
    );
    assert!(checksum_peer.needs_repair());

    // Generation zero remains an ordinary, comparable stored value.
    let oldest = Bootstrap { generation: 0, ..bootstrap };
    oldest.write_to(&mut page_a).unwrap();
    newer.write_to(&mut page_b).unwrap();
    assert_eq!(
        select_bootstrap(Some(&page_a), Some(&page_b), size),
        Ok(BootstrapSelection {
            peer_status: OlderGeneration { generation: 0 },
            ..older_peer
        }),
    );

    // Verified matching contents clear the derived repair indication.
    newer.write_to(&mut page_a).unwrap();
    let restored = select_bootstrap(
        Some(&page_a), Some(&page_b), size).unwrap();
    assert_eq!(
        restored,
        BootstrapSelection {
            bootstrap: newer,
            source: A,
            peer_status: Matching,
        },
    );
    assert!(!restored.needs_repair());
}

/// Checks conflicts and preservation of both unusable-copy diagnostics.
///
/// # Panics
///
/// Panics if conflicting copies are accepted or failure reasons are lost.
fn test_selection_failures() {
    use BootstrapReadError::{Invalid, Unreadable};
    use BootstrapSelectionError::{ConflictingCopies, NoUsableCopy};

    let bootstrap = fixture();
    let size = bootstrap.volume_size_bytes;
    let mut page_a = [0; PAGE_SIZE];
    let mut page_b = [0; PAGE_SIZE];
    bootstrap.write_to(&mut page_a).unwrap();
    let conflicting = Bootstrap { catalog_a: 0x30, ..bootstrap };
    conflicting.write_to(&mut page_b).unwrap();

    assert_eq!(
        select_bootstrap(Some(&page_a), Some(&page_b), size),
        Err(ConflictingCopies { generation: bootstrap.generation }),
    );
    assert_eq!(
        select_bootstrap(Some(&page_b), Some(&page_a), size),
        Err(ConflictingCopies { generation: bootstrap.generation }),
    );
    assert_eq!(
        select_bootstrap(None, None, size),
        Err(NoUsableCopy { copy_a: Unreadable, copy_b: Unreadable }),
    );

    page_b[0] = 0;
    let invalid_signature = Invalid(BootstrapError::InvalidSignature);
    assert_eq!(
        select_bootstrap(None, Some(&page_b), size),
        Err(NoUsableCopy { copy_a: Unreadable, copy_b: invalid_signature }),
    );
    assert_eq!(
        select_bootstrap(Some(&page_b), None, size),
        Err(NoUsableCopy { copy_a: invalid_signature, copy_b: Unreadable }),
    );

    page_a[112] ^= 1;
    assert_eq!(
        select_bootstrap(Some(&page_a), Some(&page_b), size),
        Err(NoUsableCopy {
            copy_a: Invalid(BootstrapError::ChecksumMismatch),
            copy_b: invalid_signature,
        }),
    );
}

/// Constructs a deterministic 1 GB volume fixture with separated anchors.
///
/// # Returns
///
/// Returns bootstrap contents without invoking UUID generation or device I/O.
fn fixture() -> Bootstrap {
    Bootstrap {
        volume_uuid: Uuid::from_bytes([
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
            0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
        ]),
        generation: 0x0123_4567_89AB_CDEF,
        volume_size_bytes: 0x4000_0000,
        catalog_a: 0x20,
        catalog_b: 0x3_0000,
        journal_uuid: Uuid::from_bytes([
            0xF0, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
            0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF,
        ]),
        journal_a: 0x100,
        journal_b: 0x2_0000,
        journal_page_count: 2048,
    }
}

/// Replaces a page's checksum using a zeroed field and the single-call API.
///
/// This deliberately uses a different composition from the production
/// streaming checksum helper.
///
/// # Arguments
///
/// * `page` - Complete test page to checksum in place.
fn seal(page: &mut [u8; PAGE_SIZE]) {
    page[112..116].fill(0);
    let checksum = crc32c(page);
    page[112..116].copy_from_slice(&checksum.to_le_bytes());
}

/// Checks every serialized field against literal bytes and verifies padding.
///
/// # Panics
///
/// Panics if serialization, parsing, checksum coverage, or padding is
/// incorrect.
fn test_serialization() {
    let expected_fields: [u8; 112] = [
        0x43, 0x52, 0x41, 0x50, 0x46, 0x53, 0, 0,
        1, 0, 0x80, 0, 0, 0, 0, 0,
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
        0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01,
        0, 0, 0, 0x40, 0, 0, 0, 0,
        0, 0x10, 0, 0, 0, 0x10, 0, 0,
        0x20, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 3, 0, 0, 0, 0, 0,
        0xF0, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
        0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF,
        0, 1, 0, 0, 0, 0, 0, 0,
        0, 0, 2, 0, 0, 0, 0, 0,
        0, 8, 0, 0, 0, 0, 0, 0,
    ];
    let bootstrap = fixture();
    let mut page = [0xA5; PAGE_SIZE];
    bootstrap.write_to(&mut page).unwrap();
    assert_eq!(&page[..112], &expected_fields);
    assert!(page[116..].iter().all(|&byte| byte == 0));

    let stored_crc = [page[112], page[113], page[114], page[115]];
    page[112..116].fill(0);
    assert_eq!(stored_crc, crc32c(&page).to_le_bytes());
    page[112..116].copy_from_slice(&stored_crc);
    assert_eq!(
        Bootstrap::parse(&page, bootstrap.volume_size_bytes), Ok(bootstrap)
    );

    // The same logical contents produce identical bytes for either copy.
    let mut second = [0; PAGE_SIZE];
    bootstrap.write_to(&mut second).unwrap();
    assert_eq!(page, second);
}

/// Checks malformed pages, unsupported fields, and full-page CRC coverage.
///
/// # Panics
///
/// Panics if malformed input is accepted or returns an unexpected error.
fn test_validation() {
    use BootstrapError::*;
    let bootstrap = fixture();
    let mut page = [0; PAGE_SIZE];
    bootstrap.write_to(&mut page).unwrap();

    assert_eq!(
        Bootstrap::parse(&page[..PAGE_SIZE - 1], bootstrap.volume_size_bytes),
        Err(InvalidPageSize),
    );
    assert_eq!(
        Bootstrap::parse(&page, bootstrap.volume_size_bytes + PAGE_SIZE as u64),
        Err(VolumeLengthMismatch),
    );

    for offset in [16, 32, 40, 56, 72, 88, 104, 112, 4095] {
        page[offset] ^= 1;
        assert_eq!(
            Bootstrap::parse(&page, bootstrap.volume_size_bytes),
            Err(ChecksumMismatch),
        );
        page[offset] ^= 1;
    }

    // Rechecksum each malformed record so semantic validation must reject it.
    for (offset, value, error) in [
        (0, b'X', InvalidSignature),
        (8, 2, UnsupportedVersion(2)),
        (10, 127, InvalidHeaderSize),
        (12, 1, UnsupportedFlags(1)),
        (48, 1, UnsupportedGeometry),
        (52, 1, UnsupportedGeometry),
        (116, 1, NonzeroReservedBytes),
        (127, 1, NonzeroReservedBytes),
        (4095, 1, NonzeroReservedBytes),
    ] {
        bootstrap.write_to(&mut page).unwrap();
        page[offset] = value;
        seal(&mut page);
        assert_eq!(
            Bootstrap::parse(&page, bootstrap.volume_size_bytes), Err(error)
        );
    }

    // Geometry must also be checked when parsing a checksum-valid record.
    bootstrap.write_to(&mut page).unwrap();
    page[56..64].copy_from_slice(&bootstrap.catalog_b.to_le_bytes());
    seal(&mut page);
    assert_eq!(
        Bootstrap::parse(&page, bootstrap.volume_size_bytes),
        Err(OverlappingRegions),
    );
}

/// Checks overflow, out-of-volume references, overlaps, and rejected writes.
///
/// # Panics
///
/// Panics if invalid geometry is accepted or a rejected write changes output.
fn test_geometry() {
    use BootstrapError::*;
    let bootstrap = fixture();
    let clusters = bootstrap.volume_size_bytes / PAGE_SIZE as u64;
    let mut page = [0xA5; PAGE_SIZE];
    assert_eq!(
        bootstrap.write_to(&mut page[..PAGE_SIZE - 1]),
        Err(InvalidPageSize),
    );
    assert!(page.iter().all(|&byte| byte == 0xA5));

    for (invalid, error) in [
        (Bootstrap { volume_size_bytes: 0, ..bootstrap }, InvalidVolumeLength),
        (Bootstrap { volume_size_bytes: bootstrap.volume_size_bytes - 1,
            ..bootstrap }, InvalidVolumeLength),
        (Bootstrap { volume_size_bytes: 17 * PAGE_SIZE as u64, ..bootstrap },
            InvalidVolumeLength),
        (Bootstrap { journal_page_count: 2, ..bootstrap },
            InvalidJournalCapacity),
        (Bootstrap { catalog_a: clusters, ..bootstrap },
            InvalidRegion { start: clusters, count: 1 }),
        (Bootstrap { journal_a: u64::MAX, ..bootstrap },
            InvalidRegion { start: u64::MAX, count: 2048 }),
        (Bootstrap { journal_a: clusters - 2047, ..bootstrap },
            InvalidRegion { start: clusters - 2047, count: 2048 }),
        (Bootstrap { catalog_a: 0, ..bootstrap }, OverlappingRegions),
        (Bootstrap { catalog_a: 16, ..bootstrap }, OverlappingRegions),
        (Bootstrap { catalog_a: clusters - 1, ..bootstrap },
            OverlappingRegions),
        (Bootstrap { catalog_a: bootstrap.catalog_b, ..bootstrap },
            OverlappingRegions),
        (Bootstrap { catalog_a: bootstrap.journal_a, ..bootstrap },
            OverlappingRegions),
        (Bootstrap { journal_b: bootstrap.journal_a + 1, ..bootstrap },
            OverlappingRegions),
    ] {
        assert_eq!(invalid.write_to(&mut page), Err(error));
        assert!(page.iter().all(|&byte| byte == 0xA5));
    }
}
