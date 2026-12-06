//! Journal package geometry and sequence planning.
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
