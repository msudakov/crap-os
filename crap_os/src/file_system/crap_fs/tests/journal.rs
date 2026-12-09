//! Regression checks for journal records and transaction planning.
//!
//! Expected counts cover descriptor-page boundaries. Small rings exercise
//! exact-end placement and WRAP without allocating journal storage.

use super::super::journal::{
    plan_package, read_restart, select_restart, JournalPackagePlan,
    JournalRestart, JournalRestartError, JournalRestartLocation,
    JournalRestartPageStatus, JournalRestartReadError, JournalPlanError,
    JournalRestartDiscoveryError, JournalRestartSelectionError, JournalWrapPlan,
    JOURNAL_PAGE_SIZE,
};
use super::super::bootstrap::{Bootstrap, BootstrapError};
use super::block_device::{IoOperation, TestBlockDevice};
use crate::file_system::virtual_fs::driver::BlockDevice;
use crate::file_system::virtual_fs::types::FileSystemError;
use crate::crypto::Uuid;
use crate::crypto::checksum::crc32c;
use super::super::journal::{
    JournalWrap, JournalWrapError, JournalMarker, JournalMarkerError,
    JournalMarkerType, JournalImageIdentity, JournalImageError
};

/// Runs journal planning and record regression checks.
///
/// # Panics
///
/// Panics if any journal regression assertion fails.
pub(super) fn run() {
    crate::sprintln!("[*] CrapFS: journal package geometry");
    test_package_geometry();

    crate::sprintln!("[*] CrapFS: journal ring placement");
    test_ring_placement();

    crate::sprintln!("[*] CrapFS: journal planning limits");
    test_limits();

    crate::sprintln!("[*] CrapFS: journal restart serialization");
    test_restart_serialization();

    crate::sprintln!("[*] CrapFS: journal restart validation");
    test_restart_validation();

    crate::sprintln!("[*] CrapFS: journal restart bounds");
    test_restart_bounds();

    crate::sprintln!("[*] CrapFS: journal restart selection");
    test_restart_selection();

    crate::sprintln!("[*] CrapFS: journal restart selection failures");
    test_restart_selection_failures();

    crate::sprintln!("[*] CrapFS: journal restart device discovery");
    test_restart_device_discovery();

    crate::sprintln!("[*] CrapFS: journal restart device failures");
    test_restart_device_failures();

    crate::sprintln!("[*] CrapFS: journal restart device context");
    test_restart_device_context();

    crate::sprintln!("[*] CrapFS: journal WRAP serialization");
    test_wrap_serialization();

    crate::sprintln!("[*] CrapFS: journal WRAP validation");
    test_wrap_validation();

    crate::sprintln!("[*] CrapFS: journal WRAP bounds");
    test_wrap_bounds();

    crate::sprintln!("[*] CrapFS: journal marker serialization");
    test_marker_serialization();

    crate::sprintln!("[*] CrapFS: journal marker validation");
    test_marker_validation();

    crate::sprintln!("[*] CrapFS: journal marker bounds");
    test_marker_bounds();

    crate::sprintln!("[*] CrapFS: journal image checksum encoding");
    test_image_checksum_encoding();

    crate::sprintln!("[*] CrapFS: journal image checksum binding");
    test_image_checksum_binding();

    crate::sprintln!("[*] CrapFS: journal image checksum bounds");
    test_image_checksum_bounds();
}

/// Constructs an identity with distinct byte patterns for encoding tests.
///
/// The target value exercises byte order, not a particular volume's geometry.
///
/// # Returns
///
/// Returns a deterministic identity without allocating or generating UUIDs.
fn image_identity_fixture() -> JournalImageIdentity {
    JournalImageIdentity {
        journal_uuid: restart_fixture().journal_uuid,
        transaction_id: 0x0102030405060708,
        image_index: 0x11223344,
        target_page_number: 0x1020304050607080,
    }
}

/// Checks streaming composition against independently assembled literal bytes.
///
/// # Panics
///
/// Panics if prefix fields, byte order, image coverage, or verification is
/// wrong.
fn test_image_checksum_encoding() {
    let expected_prefix: [u8; 46] = [
        0x43, 0x52, 0x41, 0x50, 0x55, 0x4E, 0x44, 0x4F,
        1, 0,
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
        8, 7, 6, 5, 4, 3, 2, 1,
        0x44, 0x33, 0x22, 0x11,
        0x80, 0x70, 0x60, 0x50, 0x40, 0x30, 0x20, 0x10,
    ];

    let identity = image_identity_fixture();
    let mut image = [0; JOURNAL_PAGE_SIZE];
    for (index, byte) in image.iter_mut().enumerate() {
        *byte = (index & 0xFF) as u8;
    }

    let mut expected_input = [0; 46 + JOURNAL_PAGE_SIZE];
    expected_input[..46].copy_from_slice(&expected_prefix);
    expected_input[46..].copy_from_slice(&image);
    let expected_checksum = crc32c(&expected_input);

    assert_eq!(identity.checksum(&image), Ok(expected_checksum));
    assert_eq!(identity.verify(&image, expected_checksum), Ok(()));
}

/// Checks that every identity field and separated image regions affect the CRC.
///
/// # Panics
///
/// Panics if changed bytes or identity are accepted under the original
/// checksum.
fn test_image_checksum_binding() {
    let identity = image_identity_fixture();
    let mut image = [0xA5; JOURNAL_PAGE_SIZE];
    let expected = identity.checksum(&image).unwrap();
    let mut changed_uuid = identity.journal_uuid.into_bytes();
    changed_uuid[0] ^= 1;

    for changed in [
        JournalImageIdentity {
            journal_uuid: Uuid::from_bytes(changed_uuid), ..identity
        },
        JournalImageIdentity {
            transaction_id: identity.transaction_id ^ 1, ..identity
        },
        JournalImageIdentity {
            image_index: identity.image_index ^ 1, ..identity
        },
        JournalImageIdentity {
            target_page_number: identity.target_page_number ^ 1, ..identity
        },
    ] {
        let actual = changed.checksum(&image).unwrap();
        assert_ne!(actual, expected);
        assert_eq!(
            changed.verify(&image, expected),
            Err(JournalImageError::ChecksumMismatch { expected, actual }),
        );
    }

    for offset in [0, JOURNAL_PAGE_SIZE / 2, JOURNAL_PAGE_SIZE - 1] {
        image[offset] ^= 1;
        let actual = identity.checksum(&image).unwrap();
        assert_ne!(actual, expected);
        assert_eq!(
            identity.verify(&image, expected),
            Err(JournalImageError::ChecksumMismatch { expected, actual }),
        );
        image[offset] ^= 1;
    }

    assert_eq!(identity.verify(&image, expected), Ok(()));
}

/// Checks image length, reserved transaction identity, and checksum mismatch
/// errors.
///
/// # Panics
///
/// Panics if invalid inputs are accepted or verification loses error details.
fn test_image_checksum_bounds() {
    use JournalImageError::*;
    let identity = image_identity_fixture();
    let image = [0; JOURNAL_PAGE_SIZE];

    assert_eq!(identity.checksum(&[]), Err(InvalidPageSize));
    assert_eq!(
        identity.checksum(&image[..JOURNAL_PAGE_SIZE - 1]),
        Err(InvalidPageSize),
    );
    assert_eq!(
        identity.checksum(&[0; JOURNAL_PAGE_SIZE + 1]),
        Err(InvalidPageSize),
    );
    assert_eq!(
        identity.verify(&image[..JOURNAL_PAGE_SIZE - 1], 0),
        Err(InvalidPageSize),
    );

    let invalid = JournalImageIdentity { transaction_id: 0, ..identity };
    assert_eq!(invalid.checksum(&image), Err(InvalidTransaction));
    assert_eq!(invalid.verify(&image, 0), Err(InvalidTransaction));

    let actual = identity.checksum(&image).unwrap();
    let expected = actual ^ 1;
    assert_eq!(
        identity.verify(&image, expected),
        Err(ChecksumMismatch { expected, actual }),
    );
}

/// Constructs PREPARED contents for a four-image transaction.
///
/// # Returns
///
/// Returns a marker carrying a fixed manifest checksum.
fn marker_fixture() -> JournalMarker {
    JournalMarker {
        marker_type: JournalMarkerType::Prepared,
        journal_uuid: restart_fixture().journal_uuid,
        transaction_id: 0x0102_0304_0506_0708,
        before_image_count: 4,
        manifest_checksum: 0x89AB_CDEF,
    }
}

/// Checks both marker types against literal bytes and independent CRC
/// composition.
///
/// # Panics
///
/// Panics if marker fields, padding, checksums, or parsed contents are
/// incorrect.
fn test_marker_serialization() {
    use JournalMarkerType::{Prepared, Commit};
    let mut expected_header: [u8; 56] = [
        0x43, 0x52, 0x41, 0x50, 0x4A, 0x52, 0x4E, 0x4C,
        1, 0, 3, 0, 0, 0, 0, 0,
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
        13, 7, 6, 5, 4, 3, 2, 1,
        8, 7, 6, 5, 4, 3, 2, 1,
        5, 0, 0, 0, 7, 0, 0, 0,
    ];

    let expected_body = [
        1, 0, 0, 0, 4, 0, 0, 0, 0xEF, 0xCD, 0xAB, 0x89,
    ];

    for (marker_type, record_type, index, sequence_low, position) in [
        (Prepared, 3, 5, 13, 105),
        (Commit, 4, 6, 14, 106),
    ] {
        let marker = JournalMarker { marker_type, ..marker_fixture() };
        let mut page = [0xA5; JOURNAL_PAGE_SIZE];
        marker.write_to(&mut page, 2046, 100).unwrap();
        expected_header[10] = record_type;
        expected_header[32] = sequence_low;
        expected_header[48] = index;

        assert_eq!(&page[..56], &expected_header);
        assert_eq!(&page[64..76], &expected_body);
        assert!(page[60..64].iter().chain(
            page[76..].iter()).all(|&byte| byte == 0));
        let stored_crc = [page[56], page[57], page[58], page[59]];
        page[56..60].fill(0);
        assert_eq!(stored_crc, crc32c(&page).to_le_bytes());
        page[56..60].copy_from_slice(&stored_crc);
        assert_eq!(
            JournalMarker::parse(&page, marker.journal_uuid,
                marker.transaction_id, 2046, 100, position),
            Ok(marker),
        );
    }
}

/// Checks stale, misplaced, damaged, and checksum-valid malformed markers.
///
/// # Panics
///
/// Panics if malformed records are accepted or diagnostics are incorrect.
fn test_marker_validation() {
    use JournalMarkerError::*;
    let marker = marker_fixture();
    let mut page = [0; JOURNAL_PAGE_SIZE];
    marker.write_to(&mut page, 2046, 100).unwrap();

    assert_eq!(
        JournalMarker::parse(&page[..4095], marker.journal_uuid,
            marker.transaction_id, 2046, 100, 105),
        Err(InvalidPageSize),
    );
    assert_eq!(
        JournalMarker::parse(&page, Uuid::from_bytes([0xFF; 16]),
            marker.transaction_id, 2046, 100, 105),
        Err(WrongJournal),
    );
    assert_eq!(
        JournalMarker::parse(&page, marker.journal_uuid,
            marker.transaction_id + 1, 2046, 100, 105),
        Err(WrongTransaction),
    );
    assert_eq!(
        JournalMarker::parse(&page, marker.journal_uuid,
            marker.transaction_id, 2046, 100, 106),
        Err(WrongPosition),
    );
    assert_eq!(
        JournalMarker::parse(&page, marker.journal_uuid,
            marker.transaction_id, 2046, 2044, 105),
        Err(InvalidPackagePlacement),
    );

    for offset in [16, 32, 40, 48, 52, 56, 60, 64, 68, 72, 4095] {
        page[offset] ^= 1;
        assert_eq!(
            JournalMarker::parse(&page, marker.journal_uuid,
                marker.transaction_id, 2046, 100, 105),
            Err(ChecksumMismatch),
        );
        page[offset] ^= 1;
    }

    for (offset, value, error) in [
        (0, b'X', InvalidSignature),
        (8, 2, UnsupportedVersion(2)),
        (10, 2, UnexpectedRecordType(2)),
        (10, 4, WrongPageIndex),
        (12, 1, UnsupportedFlags(1)),
        (32, 0, WrongSequence),
        (40, 0, WrongTransaction),
        (48, 6, WrongPageIndex),
        (52, 8, InvalidPackageCounts),
        (64, 2, InvalidPackageCounts),
        (68, 5, InvalidPackageCounts),
        (60, 1, NonzeroReservedBytes),
        (76, 1, NonzeroReservedBytes),
        (4095, 1, NonzeroReservedBytes),
    ] {
        marker.write_to(&mut page, 2046, 100).unwrap();
        page[offset] = value;
        seal_control(&mut page);
        assert_eq!(
            JournalMarker::parse(&page, marker.journal_uuid,
                marker.transaction_id, 2046, 100, 105),
            Err(error),
        );
    }
}

/// Checks rejected writes, manifest-count boundaries, and sequence exhaustion.
///
/// # Panics
///
/// Panics if rejected writes modify output or valid package boundaries fail.
fn test_marker_bounds() {
    use JournalMarkerError::{InvalidPageSize, InvalidPackagePlacement, Plan};
    let marker = marker_fixture();
    let mut page = [0xA5; JOURNAL_PAGE_SIZE];
    assert_eq!(
        marker.write_to(&mut page[..4095], 2046, 100),
        Err(InvalidPageSize),
    );

    for (invalid, ring_pages, position, error) in [
        (marker, 2046, 2046, Plan(JournalPlanError::InvalidRingGeometry)),
        (marker, 6, 0, Plan(JournalPlanError::PackageExceedsRing)),
        (marker, 2046, 2044, InvalidPackagePlacement),
        (JournalMarker { transaction_id: 0, ..marker },
            2046, 100, Plan(JournalPlanError::InvalidSequence)),
        (JournalMarker { transaction_id: u64::MAX, ..marker },
            2046, 100, Plan(JournalPlanError::SequenceExhausted)),
        (JournalMarker { before_image_count: u32::MAX, ..marker },
            2046, 100, Plan(JournalPlanError::PackagePageCountOverflow)),
    ] {
        assert_eq!(
            invalid.write_to(&mut page, ring_pages, position), Err(error));
        assert!(page.iter().all(|&byte| byte == 0xA5));
    }

    for images in [0, 250, 251] {
        for marker_type in [
            JournalMarkerType::Prepared, JournalMarkerType::Commit
        ] {
            let marker = JournalMarker {
                marker_type, transaction_id: 100, before_image_count: images,
                ..marker
            };
            let plan = plan_package(images, 4096, 10, 100).unwrap();
            let index = match marker_type {
                JournalMarkerType::Prepared => plan.prepared_page_index,
                JournalMarkerType::Commit => plan.commit_page_index,
            };
            marker.write_to(&mut page, 4096, 10).unwrap();
            assert_eq!(
                JournalMarker::parse(&page, marker.journal_uuid,
                    100, 4096, 10, 10 + u64::from(index)),
                Ok(marker),
            );
        }
    }

    for (marker_type, position) in [
        (JournalMarkerType::Prepared, 105),
        (JournalMarkerType::Commit, 106),
    ] {
        let boundary = JournalMarker {
            marker_type, transaction_id: u64::MAX - 7, ..marker
        };
        boundary.write_to(&mut page, 2046, 100).unwrap();
        assert_eq!(
            JournalMarker::parse(&page, boundary.journal_uuid,
                boundary.transaction_id, 2046, 100, position),
            Ok(boundary),
        );
    }
}

/// Constructs WRAP contents for ring position 2000 in a 2046-page ring.
///
/// # Returns
///
/// Returns a record skipping the final 46 ring pages.
fn wrap_fixture() -> JournalWrap {
    JournalWrap {
        journal_uuid: restart_fixture().journal_uuid,
        sequence: 0x0102_0304_0506_0708,
        skipped_page_count: 46,
    }
}

/// Rechecksums a modified control-page fixture using the single-call CRC API.
///
/// # Arguments
///
/// * `page` - Complete control page to checksum in place.
fn seal_control(page: &mut [u8; JOURNAL_PAGE_SIZE]) {
    page[56..60].fill(0);
    let checksum = crc32c(page);
    page[56..60].copy_from_slice(&checksum.to_le_bytes());
}

/// Checks WRAP field offsets, byte order, padding, and checksum coverage.
///
/// # Panics
///
/// Panics if serialized bytes or parsed contents differ from the fixtures.
fn test_wrap_serialization() {
    let expected_header: [u8; 56] = [
        0x43, 0x52, 0x41, 0x50, 0x4A, 0x52, 0x4E, 0x4C,
        1, 0, 2, 0, 0, 0, 0, 0,
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
        8, 7, 6, 5, 4, 3, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 0, 0,
    ];
    let expected_body: [u8; 24] = [
        46, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        9, 7, 6, 5, 4, 3, 2, 1,
    ];

    let record = wrap_fixture();
    let mut page = [0xA5; JOURNAL_PAGE_SIZE];
    record.write_to(&mut page, 2046, 2000).unwrap();
    assert_eq!(&page[..56], &expected_header);
    assert_eq!(&page[64..88], &expected_body);
    assert!(
        page[60..64].iter().chain(page[88..].iter()).all(|&byte| byte == 0));

    let stored_crc = [page[56], page[57], page[58], page[59]];
    page[56..60].fill(0);
    assert_eq!(stored_crc, crc32c(&page).to_le_bytes());

    page[56..60].copy_from_slice(&stored_crc);
    assert_eq!(
        JournalWrap::parse(
            &page, record.journal_uuid, record.sequence, 2046, 2000),
        Ok(record),
    );
}

/// Checks damaged, stale, misplaced, and checksum-valid malformed WRAP pages.
///
/// # Panics
///
/// Panics if invalid records are accepted or diagnostics are incorrect.
fn test_wrap_validation() {
    use JournalWrapError::*;
    let record = wrap_fixture();
    let mut page = [0; JOURNAL_PAGE_SIZE];
    record.write_to(&mut page, 2046, 2000).unwrap();

    assert_eq!(
        JournalWrap::parse(&page[..4095], record.journal_uuid,
            record.sequence, 2046, 2000),
        Err(InvalidPageSize),
    );
    assert_eq!(
        JournalWrap::parse(&page, Uuid::from_bytes([0xFF; 16]),
            record.sequence, 2046, 2000),
        Err(WrongJournal),
    );
    assert_eq!(
        JournalWrap::parse(&page, record.journal_uuid,
            record.sequence + 1, 2046, 2000),
        Err(WrongSequence),
    );
    assert_eq!(
        JournalWrap::parse(&page, record.journal_uuid,
            record.sequence, 2046, 2001),
        Err(InvalidGeometry),
    );

    for offset in [16, 32, 40, 48, 52, 56, 60, 64, 72, 80, 4095] {
        page[offset] ^= 1;
        assert_eq!(
            JournalWrap::parse(&page, record.journal_uuid,
                record.sequence, 2046, 2000),
            Err(ChecksumMismatch),
        );
        page[offset] ^= 1;
    }

    for (offset, value, error) in [
        (0, b'X', InvalidSignature),
        (8, 2, UnsupportedVersion(2)),
        (10, 1, UnexpectedRecordType(1)),
        (12, 1, UnsupportedFlags(1)),
        (40, 1, InvalidControlFields),
        (48, 1, InvalidControlFields),
        (52, 0, InvalidControlFields),
        (60, 1, NonzeroReservedBytes),
        (64, 45, InvalidGeometry),
        (72, 1, InvalidNextPosition),
        (80, 0, InvalidNextSequence),
        (88, 1, NonzeroReservedBytes),
        (4095, 1, NonzeroReservedBytes),
    ] {
        record.write_to(&mut page, 2046, 2000).unwrap();
        page[offset] = value;
        seal_control(&mut page);
        assert_eq!(
            JournalWrap::parse(&page, record.journal_uuid,
                record.sequence, 2046, 2000),
            Err(error),
        );
    }
}

/// Checks rejected serialization, sequence limits, and package-plan
/// compatibility.
///
/// # Panics
///
/// Panics if rejected writes modify output or WRAP disagrees with its plan.
fn test_wrap_bounds() {
    use JournalWrapError::*;
    let record = wrap_fixture();
    let mut page = [0xA5; JOURNAL_PAGE_SIZE];
    assert_eq!(
        record.write_to(&mut page[..4095], 2046, 2000),
        Err(InvalidPageSize),
    );

    for (invalid, ring_pages, position, error) in [
        (record, 0, 0, InvalidGeometry),
        (record, 2046, 2046, InvalidGeometry),
        (JournalWrap { skipped_page_count: 0, ..record },
            2046, 2000, InvalidGeometry),
        (JournalWrap { sequence: 0, ..record },
            2046, 2000, InvalidSequence),
        (JournalWrap { sequence: u64::MAX, ..record },
            2046, 2000, SequenceExhausted),
    ] {
        assert_eq!(
            invalid.write_to(&mut page, ring_pages, position), Err(error));
        assert!(page.iter().all(|&byte| byte == 0xA5));
    }

    let boundary = JournalWrap {
        sequence: u64::MAX - 1,
        skipped_page_count: 1,
        ..record
    };
    boundary.write_to(&mut page, 2046, 2045).unwrap();
    assert_eq!(
        JournalWrap::parse(&page, boundary.journal_uuid,
            boundary.sequence, 2046, 2045),
        Ok(boundary),
    );

    let plan = plan_package(4, 2046, 2044, 100).unwrap();
    let wrap_plan = plan.wrap.unwrap();
    let planned_record = JournalWrap {
        journal_uuid: record.journal_uuid,
        sequence: wrap_plan.sequence,
        skipped_page_count: wrap_plan.skipped_page_count,
    };
    planned_record.write_to(&mut page, 2046, wrap_plan.ring_position).unwrap();
    assert_eq!(&page[80..88], &plan.transaction_id.to_le_bytes());
    assert_eq!(
        JournalWrap::parse(&page, record.journal_uuid,
            wrap_plan.sequence, 2046, wrap_plan.ring_position),
        Ok(planned_record),
    );
}

/// Creates sparse storage with four durable restart pages and valid geometry.
///
/// # Returns
///
/// Returns the device and its bootstrap arrangement. Bootstrap pages themselves
/// are not written; this fixture exercises the subsequent restart-read stage.
///
/// # Panics
///
/// Panics if restart serialization or fixture initialization fails.
fn restart_device() -> (TestBlockDevice, Bootstrap) {
    let restart = restart_fixture();
    let device = TestBlockDevice::new(262_144);
    let bootstrap = Bootstrap {
        volume_uuid: Uuid::from_bytes([0xAA; 16]),
        generation: 1,
        volume_size_bytes: 0x4000_0000,
        catalog_a: 32,
        catalog_b: 196_608,
        journal_uuid: restart.journal_uuid,
        journal_a: 256,
        journal_b: 131_072,
        journal_page_count: 2048,
    };
    let mut page = [0; JOURNAL_PAGE_SIZE];
    restart.write_to(&mut page, 2048).unwrap();

    // Literal addresses independently specify this fixture's physical layout.
    for block in [256, 257, 131_072, 131_073] {
        device.write_block(block, &page).unwrap();
    }
    device.flush().unwrap();
    device.crash();
    (device, bootstrap)
}

/// Checks durable discovery, torn restart writes, and newer checkpoint
/// selection.
///
/// # Panics
///
/// Panics if discovery loses diagnostics or performs unexpected writes/flushes.
fn test_restart_device_discovery() {
    use JournalRestartLocation::{ReplicaARestartA, ReplicaBRestartA};
    use JournalRestartPageStatus::{Matching, OlderGeneration, Unusable};
    use JournalRestartReadError::Invalid;

    let (device, bootstrap) = restart_device();
    let restart = restart_fixture();
    let selected = read_restart(&device, &bootstrap).unwrap();
    assert_eq!(selected.restart, restart);
    assert_eq!(selected.source, ReplicaARestartA);
    assert_eq!(selected.page_status, [Matching; 4]);
    assert!(!selected.needs_repair());

    let newer = JournalRestart {
        generation: restart.generation + 1,
        recovery_start_ring_page: restart.recovery_start_ring_page + 1,
        ..restart
    };
    let mut page = [0; JOURNAL_PAGE_SIZE];
    newer.write_to(&mut page, 2048).unwrap();
    device.write_block(131_072, &page).unwrap();
    device.persist_bytes(131_072, 32, 8).unwrap();
    device.crash();

    let selected = read_restart(&device, &bootstrap).unwrap();
    assert_eq!(selected.restart, restart);
    assert_eq!(
        selected.page_status,
        [
            Matching,
            Matching,
            Unusable(Invalid(JournalRestartError::ChecksumMismatch)),
            Matching,
        ],
    );
    assert!(selected.needs_repair());

    device.write_block(131_072, &page).unwrap();
    device.flush().unwrap();
    device.crash();
    device.fail_next(IoOperation::Write);
    device.fail_next(IoOperation::Flush);

    let selected = read_restart(&device, &bootstrap).unwrap();
    assert_eq!(selected.restart, newer);
    assert_eq!(selected.source, ReplicaBRestartA);
    assert_eq!(
        selected.page_status,
        [
            OlderGeneration { generation: restart.generation },
            OlderGeneration { generation: restart.generation },
            Matching,
            OlderGeneration { generation: restart.generation },
        ],
    );
    assert!(selected.needs_repair());
    assert_eq!(device.resident_page_count(), 4);

    // Discovery must leave both scheduled mutation faults unconsumed.
    assert_eq!(
        device.write_block(256, &page),
        Err(FileSystemError::DiskWriteError),
    );
    assert_eq!(device.flush(), Err(FileSystemError::DiskWriteError));
}

/// Checks independent read failures and every physical sole-survivor location.
///
/// # Panics
///
/// Panics if discovery skips a location or parses stale bytes after a failed
/// read.
fn test_restart_device_failures() {
    use JournalRestartLocation::*;
    use JournalRestartPageStatus::{Matching, Unusable};
    use JournalRestartReadError::{Invalid, Unreadable};
    let locations = [
        ReplicaARestartA, ReplicaARestartB,
        ReplicaBRestartA, ReplicaBRestartB,
    ];
    let blocks = [256, 257, 131_072, 131_073];
    let (device, bootstrap) = restart_device();
    let restart = restart_fixture();

    for failed in 0..4 {
        device.fail_read_at(blocks[failed]);
        let selected = read_restart(&device, &bootstrap).unwrap();
        assert_eq!(selected.restart, restart);
        assert_eq!(selected.source, locations[if failed == 0 { 1 } else { 0 }]);
        let mut expected = [Matching; 4];
        expected[failed] = Unusable(Unreadable);
        assert_eq!(selected.page_status, expected);
        assert!(selected.needs_repair());
        assert!(!read_restart(&device, &bootstrap).unwrap().needs_repair());
    }

    let mut page = [0; JOURNAL_PAGE_SIZE];
    restart.write_to(&mut page, 2048).unwrap();
    for survivor in 0..4 {
        let isolated = TestBlockDevice::new(device.block_count());
        isolated.write_block(blocks[survivor], &page).unwrap();
        isolated.flush().unwrap();
        isolated.crash();
        let selected = read_restart(&isolated, &bootstrap).unwrap();
        assert_eq!(selected.restart, restart);
        assert_eq!(selected.source, locations[survivor]);
        let mut expected = [
            Unusable(Invalid(JournalRestartError::InvalidSignature)); 4
        ];
        expected[survivor] = Matching;
        assert_eq!(selected.page_status, expected);
        assert!(selected.needs_repair());
    }

    let blank = TestBlockDevice::new(device.block_count());
    assert_eq!(
        read_restart(&blank, &bootstrap),
        Err(JournalRestartDiscoveryError::Selection(
            JournalRestartSelectionError::NoUsablePage {
                failures: [
                    Invalid(JournalRestartError::InvalidSignature); 4
                ],
            },
        )),
    );
}

/// Checks capacity and bootstrap-context rejection before device reads.
///
/// # Panics
///
/// Panics if invalid context is accepted or consumes a scheduled read fault.
fn test_restart_device_context() {
    use JournalRestartDiscoveryError::{InvalidBootstrap, InvalidDeviceSize};
    let (device, bootstrap) = restart_device();
    let mut page = [0; JOURNAL_PAGE_SIZE];
    for (invalid, error) in [
        (Bootstrap {
            volume_size_bytes: bootstrap.volume_size_bytes - 4096,
            ..bootstrap
        }, BootstrapError::VolumeLengthMismatch),
        (Bootstrap {
            journal_b: bootstrap.journal_a,
            ..bootstrap
        }, BootstrapError::OverlappingRegions),
        (Bootstrap {
            journal_page_count: 2,
            ..bootstrap
        }, BootstrapError::InvalidJournalCapacity),
        (Bootstrap {
            journal_a: u64::MAX,
            ..bootstrap
        }, BootstrapError::InvalidRegion { start: u64::MAX, count: 2048 }),
    ] {
        device.fail_next(IoOperation::Read);
        assert_eq!(
            read_restart(&device, &invalid), Err(InvalidBootstrap(error))
        );
        assert_eq!(
            device.read_block(256, &mut page),
            Err(FileSystemError::DiskReadError),
        );
    }

    let oversized = TestBlockDevice::new(u64::MAX);
    assert_eq!(
        read_restart(&oversized, &bootstrap),
        Err(InvalidDeviceSize { block_count: u64::MAX }),
    );
}

/// Checks all survivor locations and combinations of old/new checkpoints.
///
/// # Panics
///
/// Panics if selection loses its source, page statuses, or repair indication.
fn test_restart_selection() {
    use JournalRestartLocation::*;
    use JournalRestartPageStatus::{Matching, OlderGeneration, Unusable};
    use JournalRestartReadError::Unreadable;

    let locations = [
        ReplicaARestartA, ReplicaARestartB,
        ReplicaBRestartA, ReplicaBRestartB,
    ];
    let older = JournalRestart { generation: 0, ..restart_fixture() };
    let newer = JournalRestart {
        generation: u64::MAX,
        recovery_start_ring_page: older.recovery_start_ring_page + 1,
        ..older
    };
    let mut old_page = [0; JOURNAL_PAGE_SIZE];
    let mut new_page = [0; JOURNAL_PAGE_SIZE];
    older.write_to(&mut old_page, 2048).unwrap();
    newer.write_to(&mut new_page, 2048).unwrap();

    let matching = select_restart(
        [Some(&old_page[..]); 4], older.journal_uuid, 2048,
    ).unwrap();
    assert_eq!(matching.restart, older);
    assert_eq!(matching.source, ReplicaARestartA);
    assert_eq!(matching.page_status, [Matching; 4]);
    assert!(!matching.needs_repair());

    // Every physical location must work as the sole surviving checkpoint.
    for survivor in 0..4 {
        let mut pages = [None; 4];
        pages[survivor] = Some(&old_page[..]);
        let selected = select_restart(pages, older.journal_uuid, 2048).unwrap();
        assert_eq!(selected.restart, older);
        assert_eq!(selected.source, locations[survivor]);
        let mut expected = [Unusable(Unreadable); 4];
        expected[survivor] = Matching;
        assert_eq!(selected.page_status, expected);
        assert!(selected.needs_repair());
    }

    // Exercise every nonempty combination of locations containing the newer
    // state.
    for newer_mask in 1u8..16 {
        let mut pages = [Some(&old_page[..]); 4];
        let mut expected = [OlderGeneration { generation: 0 }; 4];
        for index in 0..4 {
            if newer_mask & (1 << index) != 0 {
                pages[index] = Some(&new_page[..]);
                expected[index] = Matching;
            }
        }
        let selected = select_restart(pages, older.journal_uuid, 2048).unwrap();
        assert_eq!(selected.restart, newer);
        assert_eq!(
            selected.source,
            locations[newer_mask.trailing_zeros() as usize],
        );
        assert_eq!(selected.page_status, expected);
        assert_eq!(selected.needs_repair(), newer_mask != 15);
    }

    old_page[80] ^= 1;
    let selected = select_restart(
        [Some(&old_page[..]), Some(&new_page[..]), None, Some(&new_page[..])],
        newer.journal_uuid,
        2048,
    ).unwrap();
    assert_eq!(selected.source, ReplicaARestartB);
    assert_eq!(
        selected.page_status,
        [
            Unusable(JournalRestartReadError::Invalid(
                JournalRestartError::ChecksumMismatch,
            )),
            Matching,
            Unusable(Unreadable),
            Matching,
        ],
    );
    assert!(selected.needs_repair());
}

/// Checks unusable-page diagnostics and conflicts at every pair of locations.
///
/// # Panics
///
/// Panics if conflicts are hidden by newer pages or failure details are lost.
fn test_restart_selection_failures() {
    use JournalRestartLocation::*;
    use JournalRestartReadError::{Invalid, Unreadable};
    use JournalRestartSelectionError::{ConflictingPages, NoUsablePage};

    let restart = restart_fixture();
    let locations = [
        ReplicaARestartA, ReplicaARestartB,
        ReplicaBRestartA, ReplicaBRestartB,
    ];
    let mut page = [0; JOURNAL_PAGE_SIZE];
    let mut conflicting_page = [0; JOURNAL_PAGE_SIZE];
    restart.write_to(&mut page, 2048).unwrap();
    let conflicting = JournalRestart {
        recovery_start_ring_page: restart.recovery_start_ring_page + 1,
        ..restart
    };
    conflicting.write_to(&mut conflicting_page, 2048).unwrap();

    assert_eq!(
        select_restart([None; 4], restart.journal_uuid, 2048),
        Err(NoUsablePage { failures: [Unreadable; 4] }),
    );

    for first in 0..4 {
        for second in first + 1..4 {
            let mut pages = [None; 4];
            pages[first] = Some(&page[..]);
            pages[second] = Some(&conflicting_page[..]);
            assert_eq!(
                select_restart(pages, restart.journal_uuid, 2048),
                Err(ConflictingPages {
                    generation: restart.generation,
                    first: locations[first],
                    second: locations[second],
                }),
            );
        }
    }

    // Contradictory older checkpoints remain an error despite a newer survivor.
    let newer = JournalRestart {generation: restart.generation + 1, ..restart};
    let mut newer_page = [0; JOURNAL_PAGE_SIZE];
    newer.write_to(&mut newer_page, 2048).unwrap();
    assert_eq!(
        select_restart(
            [Some(&page[..]), Some(&newer_page[..]),
             Some(&conflicting_page[..]), None],
            restart.journal_uuid,
            2048,
        ),
        Err(ConflictingPages {
            generation: restart.generation,
            first: ReplicaARestartA,
            second: ReplicaBRestartA,
        }),
    );

    page[80] ^= 1;
    assert_eq!(
        select_restart(
            [None, Some(&page[..]), None, Some(&page[..])],
            restart.journal_uuid,
            2048,
        ),
        Err(NoUsablePage {
            failures: [
                Unreadable,
                Invalid(JournalRestartError::ChecksumMismatch),
                Unreadable,
                Invalid(JournalRestartError::ChecksumMismatch),
            ],
        }),
    );
}

/// Constructs deterministic restart contents for a 2048-page journal replica.
///
/// # Returns
///
/// Returns a valid checkpoint with a nonempty sequence reservation.
fn restart_fixture() -> JournalRestart {
    JournalRestart {
        journal_uuid: Uuid::from_bytes([
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ]),
        generation: 0x0123_4567_89AB_CDEF,
        ring_page_count: 2046,
        recovery_start_ring_page: 0x123,
        expected_sequence: 0x0102_0304_0506_0708,
        reserved_sequence_upper_bound: 0x0102_0304_0506_0800,
    }
}

/// Rechecksums a modified restart fixture with the single-call CRC API.
///
/// # Arguments
///
/// * `page` - Complete restart page to checksum in place.
fn seal_restart(page: &mut [u8; JOURNAL_PAGE_SIZE]) {
    page[80..84].fill(0);
    let checksum = crc32c(page);
    page[80..84].copy_from_slice(&checksum.to_le_bytes());
}

/// Checks restart bytes against a literal layout and independent CRC
/// composition.
///
/// # Panics
///
/// Panics if field offsets, byte order, padding, checksum, or parsing is wrong.
fn test_restart_serialization() {
    let expected_fields: [u8; 80] = [
        0x43, 0x52, 0x41, 0x50, 0x4A, 0x52, 0x4E, 0x4C,
        1, 0, 1, 0, 0, 0, 0, 0,
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
        0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01,
        2, 0, 0, 0, 0, 0, 0, 0,
        0xFE, 7, 0, 0, 0, 0, 0, 0,
        0x23, 1, 0, 0, 0, 0, 0, 0,
        8, 7, 6, 5, 4, 3, 2, 1,
        0, 8, 6, 5, 4, 3, 2, 1,
    ];

    let restart = restart_fixture();
    let mut page = [0xA5; JOURNAL_PAGE_SIZE];
    restart.write_to(&mut page, 2048).unwrap();
    assert_eq!(&page[..80], &expected_fields);
    assert!(page[84..].iter().all(|&byte| byte == 0));

    let stored_crc = [page[80], page[81], page[82], page[83]];
    page[80..84].fill(0);
    assert_eq!(stored_crc, crc32c(&page).to_le_bytes());

    page[80..84].copy_from_slice(&stored_crc);
    assert_eq!(
        JournalRestart::parse(&page, restart.journal_uuid, 2048),
        Ok(restart),
    );
}

/// Checks damaged pages and checksum-valid records with invalid contents.
///
/// # Panics
///
/// Panics if invalid records are accepted or return unexpected diagnostics.
fn test_restart_validation() {
    use JournalRestartError::*;
    let restart = restart_fixture();
    let mut page = [0; JOURNAL_PAGE_SIZE];
    restart.write_to(&mut page, 2048).unwrap();

    assert_eq!(
        JournalRestart::parse(&page[..4095], restart.journal_uuid, 2048),
        Err(InvalidPageSize),
    );
    assert_eq!(
        JournalRestart::parse(&page, Uuid::from_bytes([0xFF; 16]), 2048),
        Err(WrongJournal),
    );
    assert_eq!(
        JournalRestart::parse(&page, restart.journal_uuid, 2049),
        Err(InvalidGeometry),
    );

    for offset in [16, 32, 40, 48, 56, 64, 72, 80, 4095] {
        page[offset] ^= 1;
        assert_eq!(
            JournalRestart::parse(&page, restart.journal_uuid, 2048),
            Err(ChecksumMismatch),
        );
        page[offset] ^= 1;
    }

    for (offset, value, error) in [
        (0, b'X', InvalidSignature),
        (8, 2, UnsupportedVersion(2)),
        (10, 2, UnexpectedRecordType(2)),
        (12, 1, UnsupportedFlags(1)),
        (40, 3, InvalidGeometry),
        (48, 0, InvalidGeometry),
        (84, 1, NonzeroReservedBytes),
        (4095, 1, NonzeroReservedBytes),
    ] {
        restart.write_to(&mut page, 2048).unwrap();
        page[offset] = value;
        seal_restart(&mut page);
        assert_eq!(
            JournalRestart::parse(&page, restart.journal_uuid, 2048),
            Err(error),
        );
    }

    // A correctly checksummed recovery position still must lie inside the ring.
    restart.write_to(&mut page, 2048).unwrap();
    page[56..64].copy_from_slice(&2046u64.to_le_bytes());
    seal_restart(&mut page);
    assert_eq!(
        JournalRestart::parse(&page, restart.journal_uuid, 2048),
        Err(InvalidGeometry),
    );

    restart.write_to(&mut page, 2048).unwrap();
    page[64..72].fill(0);
    seal_restart(&mut page);
    assert_eq!(
        JournalRestart::parse(&page, restart.journal_uuid, 2048),
        Err(InvalidSequenceBounds),
    );
}

/// Checks rejected serialization and valid empty/exhausted reservation bounds.
///
/// # Panics
///
/// Panics if invalid output changes or valid sequence boundaries are rejected.
fn test_restart_bounds() {
    use JournalRestartError::*;
    let restart = restart_fixture();
    let mut page = [0xA5; JOURNAL_PAGE_SIZE];
    assert_eq!(restart.write_to(&mut page[..4095], 2048), Err(InvalidPageSize));

    for capacity in [0, 2, u64::MAX] {
        assert_eq!(restart.write_to(&mut page, capacity), Err(InvalidGeometry));
        assert!(page.iter().all(|&byte| byte == 0xA5));
    }

    for (invalid, error) in [
        (JournalRestart { ring_page_count: 0, ..restart }, InvalidGeometry),
        (JournalRestart { recovery_start_ring_page: 2046, ..restart },
            InvalidGeometry),
        (JournalRestart { expected_sequence: 0, ..restart },
            InvalidSequenceBounds),
        (JournalRestart { reserved_sequence_upper_bound: 0, ..restart },
            InvalidSequenceBounds),
        (JournalRestart {
            expected_sequence: restart.reserved_sequence_upper_bound + 1,
            ..restart
        }, InvalidSequenceBounds),
    ] {
        assert_eq!(invalid.write_to(&mut page, 2048), Err(error));
        assert!(page.iter().all(|&byte| byte == 0xA5));
    }

    for sequence in [1, u64::MAX] {
        let boundary = JournalRestart {
            generation: 0,
            recovery_start_ring_page: 0,
            expected_sequence: sequence,
            reserved_sequence_upper_bound: sequence,
            ..restart
        };
        boundary.write_to(&mut page, 2048).unwrap();
        assert_eq!(
            JournalRestart::parse(&page, boundary.journal_uuid, 2048),
            Ok(boundary),
        );
    }
}

/// Checks manifest boundaries and marker indexes against fixed expected counts.
///
/// # Panics
///
/// Panics if package counts, indexes, positions, or sequences are incorrect.
fn test_package_geometry() {
    // Images, manifests, total pages, PREPARED index, COMMIT index.
    for (images, manifests, pages, prepared, commit) in [
        (0, 1, 3, 1, 2),
        (4, 1, 7, 5, 6),
        (20, 1, 23, 21, 22),
        (100, 1, 103, 101, 102),
        (250, 1, 253, 251, 252),
        (251, 2, 255, 253, 254),
        (500, 2, 504, 502, 503),
        (501, 3, 506, 504, 505),
    ] {
        let plan = plan_package(images, 4096, 10, 100).unwrap();
        assert_eq!(plan.before_image_count, images);
        assert_eq!(plan.manifest_page_count, manifests);
        assert_eq!(plan.package_page_count, pages);
        assert_eq!(plan.prepared_page_index, prepared);
        assert_eq!(plan.commit_page_index, commit);
        assert_eq!(plan.package_start_ring_page, 10);
        assert_eq!(plan.next_append_ring_page, 10 + u64::from(pages));
        assert_eq!(plan.transaction_id, 100);
        assert_eq!(plan.next_sequence, 100 + u64::from(pages));
        assert_eq!(plan.wrap, None);
    }
}

/// Checks exact-end placement and WRAP sequence consumption.
///
/// # Panics
///
/// Panics if placement crosses ring end or assigns incorrect WRAP information.
fn test_ring_placement() {
    let exact_end = plan_package(0, 8, 5, 100).unwrap();
    assert_eq!(exact_end.package_start_ring_page, 5);
    assert_eq!(exact_end.next_append_ring_page, 0);
    assert_eq!(exact_end.transaction_id, 100);
    assert_eq!(exact_end.next_sequence, 103);
    assert_eq!(exact_end.wrap, None);

    // A package occupying the complete ring also needs no WRAP at position
    // zero.
    let full_ring = plan_package(5, 8, 0, 100).unwrap();
    assert_eq!(full_ring.package_page_count, 8);
    assert_eq!(full_ring.next_append_ring_page, 0);
    assert_eq!(full_ring.next_sequence, 108);
    assert_eq!(full_ring.wrap, None);

    for (append_position, skipped_pages) in [(6, 2), (7, 1)] {
        assert_eq!(
            plan_package(0, 8, append_position, 100),
            Ok(JournalPackagePlan {
                manifest_page_count: 1,
                before_image_count: 0,
                package_page_count: 3,
                prepared_page_index: 1,
                commit_page_index: 2,
                package_start_ring_page: 0,
                next_append_ring_page: 3,
                transaction_id: 101,
                next_sequence: 104,
                wrap: Some(JournalWrapPlan {
                    ring_position: append_position,
                    skipped_page_count: skipped_pages,
                    sequence: 100,
                }),
            }),
        );
    }

    let wrapped_full_ring = plan_package(5, 8, 3, 100).unwrap();
    assert_eq!(wrapped_full_ring.package_start_ring_page, 0);
    assert_eq!(wrapped_full_ring.next_append_ring_page, 0);
    assert_eq!(wrapped_full_ring.transaction_id, 101);
    assert_eq!(wrapped_full_ring.next_sequence, 109);
    assert_eq!(
        wrapped_full_ring.wrap,
        Some(JournalWrapPlan {
            ring_position: 3,
            skipped_page_count: 5,
            sequence: 100,
        }),
    );
}

/// Checks invalid inputs and sequence boundaries without counter wraparound.
///
/// # Panics
///
/// Panics if invalid arithmetic is accepted or a representable boundary fails.
fn test_limits() {
    use JournalPlanError::*;

    for (images, ring_pages, append, sequence, error) in [
        (0, 0, 0, 1, InvalidRingGeometry),
        (0, 8, 8, 1, InvalidRingGeometry),
        (0, 8, u64::MAX, 1, InvalidRingGeometry),
        (0, 8, 0, 0, InvalidSequence),
        (6, 8, 0, 1, PackageExceedsRing),
        (u32::MAX, u64::MAX, 0, 1, PackagePageCountOverflow),
    ] {
        assert_eq!(
            plan_package(images, ring_pages, append, sequence),
            Err(error),
        );
    }

    // Three package pages can end at the maximum exclusive sequence bound.
    let last_contiguous = plan_package(0, 8, 0, u64::MAX - 3).unwrap();
    assert_eq!(last_contiguous.next_sequence, u64::MAX);
    assert_eq!(
        plan_package(0, 8, 0, u64::MAX - 2),
        Err(SequenceExhausted),
    );

    // WRAP requires one additional sequence before those three pages.
    let last_wrapped = plan_package(0, 8, 6, u64::MAX - 4).unwrap();
    assert_eq!(last_wrapped.transaction_id, u64::MAX - 3);
    assert_eq!(last_wrapped.next_sequence, u64::MAX);
    assert_eq!(
        plan_package(0, 8, 6, u64::MAX - 3),
        Err(SequenceExhausted),
    );
    assert_eq!(
        plan_package(0, 8, 0, u64::MAX),
        Err(SequenceExhausted),
    );

    // Ring-position arithmetic must also work at the u64 boundary.
    let large_ring = plan_package(0, u64::MAX, u64::MAX - 3, 1).unwrap();
    assert_eq!(large_ring.next_append_ring_page, 0);
    assert_eq!(large_ring.wrap, None);
}
