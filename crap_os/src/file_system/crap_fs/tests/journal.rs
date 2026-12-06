//! Regression checks for journal package and sequence planning.
//!
//! Expected counts cover descriptor-page boundaries. Small rings exercise
//! exact-end placement and WRAP without allocating journal storage.

use super::super::journal::{
    plan_package, JournalPackagePlan, JournalPlanError, JournalWrapPlan,
};

/// Runs journal package geometry, placement, and exhaustion checks.
///
/// # Panics
///
/// Panics if any planning assertion fails.
pub(super) fn run() {
    crate::sprintln!("[*] CrapFS: journal package geometry");
    test_package_geometry();

    crate::sprintln!("[*] CrapFS: journal ring placement");
    test_ring_placement();

    crate::sprintln!("[*] CrapFS: journal planning limits");
    test_limits();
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
