//! Sparse block storage and deterministic persistence controls for tests.
//!
//! The device exposes 4096-byte blocks. Unwritten storage reads as zero,
//! without allocating memory for the device's entire logical capacity.
//! Pending writes override durable contents during reads. Successful flush
//! persists every pending block; a simulated crash discards pending contents.
//!
//! Tests can persist selected bytes from the latest pending block image before
//! flush. This permits early persistence, torn writes, and explicit ordering
//! between blocks. One-shot faults independently reject reads, writes, or
//! flushes. A failed flush preserves both pending data and any bytes already
//! made durable through the explicit persistence controls.
//!
//! A plain spinlock protects device state. This fixture is for synchronous
//! test code, not interrupt handlers. Allocations use the kernel allocator.
//! Simulated crashes affect device state only; callers must separately discard
//! filesystem RAM state when testing remount or recovery.

use alloc::boxed::Box;
use crate::file_system::virtual_fs::driver::BlockDevice;
use crate::file_system::virtual_fs::types::FileSystemError;
use crate::kernel_hashmap::KernelHashMap;
use crate::spinlock::SpinLock;

/// Logical block size exposed by the persistence fixture, in bytes.
pub(super) const BLOCK_SIZE: usize = 4096;

/// Device operation whose next otherwise-valid invocation should fail.
#[derive(Clone, Copy, Debug)]
pub(super) enum IoOperation {
    /// Fail the next block read.
    Read,

    /// Fail the next block write.
    Write,

    /// Fail the next flush.
    Flush,
}

/// Errors in explicit test-control requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TestDeviceError {
    /// No pending write exists for the requested block.
    NoPendingWrite,

    /// The requested byte range extends beyond one block.
    InvalidRange,
}

/// Storage and one-shot fault settings protected by the device lock.
struct DeviceState {
    /// Persisted block images; absent entries represent zero-filled blocks.
    durable: KernelHashMap<u64, Box<[u8]>>,

    /// Latest unflushed image of each modified block.
    pending: KernelHashMap<u64, Box<[u8]>>,

    /// One-shot fault flags indexed by `IoOperation`.
    failures: [bool; 3],

    /// Block whose next otherwise-valid read should fail.
    read_failure_at: Option<u64>,
}

/// Memory-backed device with independently controlled visible and durable data.
///
/// Storage grows with materialized blocks rather than logical capacity.
/// Pending and durable versions of the same block occupy separate buffers.
pub(super) struct TestBlockDevice {
    /// Number of addressable logical blocks, fixed for this device.
    block_count: u64,

    /// Mutable block images and fault settings.
    state: SpinLock<DeviceState>,
}

impl TestBlockDevice {
    /// Creates zero-filled logical storage without allocating block images.
    ///
    /// # Arguments
    ///
    /// * `block_count` - Number of exposed 4096-byte blocks.
    ///
    /// # Returns
    ///
    /// Returns an empty sparse device with no scheduled faults.
    pub fn new(block_count: u64) -> Self {
        Self {
            block_count,
            state: SpinLock::new(DeviceState {
                durable: KernelHashMap::new(),
                pending: KernelHashMap::new(),
                failures: [false; 3],
                read_failure_at: None,
            }),
        }
    }

    /// Schedules a one-shot failure for an otherwise-valid device operation.
    ///
    /// Invalid block numbers or buffer sizes do not consume scheduled faults.
    /// Scheduling the same operation twice still causes only one failure.
    ///
    /// # Arguments
    ///
    /// * `operation` - Kind of operation whose next invocation should fail.
    pub fn fail_next(&self, operation: IoOperation) {
        self.state.lock().failures[operation as usize] = true;
    }

    /// Schedules one read failure at a specific logical block.
    ///
    /// Reads of other blocks do not consume this fault. A new request replaces
    /// the previous target. This setting is independent of `fail_next(Read)`.
    ///
    /// # Arguments
    ///
    /// * `block_number` - Block whose next otherwise-valid read should fail.
    pub fn fail_read_at(&self, block_number: u64) {
        self.state.lock().read_failure_at = Some(block_number);
    }

    /// Makes selected bytes of a pending block durable without flushing.
    ///
    /// Other durable bytes retain their previous contents, or zeroes if the
    /// block has never persisted. The full pending image remains available
    /// for reads and a later flush. Requests may be issued in any block order.
    ///
    /// # Arguments
    ///
    /// * `block_number` - Block with an existing pending write.
    /// * `offset`       - First byte within that block to persist.
    /// * `length`       - Number of bytes to persist; zero changes no storage.
    ///
    /// # Returns
    ///
    /// Returns success, `NoPendingWrite` if no pending image exists, or
    /// `InvalidRange` if the requested bytes do not fit. Errors change nothing.
    pub fn persist_bytes(
        &self,
        block_number: u64,
        offset: usize,
        length: usize,
    ) -> Result<(), TestDeviceError> {
        let mut state = self.state.lock();
        let DeviceState { durable, pending, .. } = &mut *state;

        let source = pending
            .get(&block_number)
            .ok_or(TestDeviceError::NoPendingWrite)?;

        let source = source
            .get(offset..)
            .and_then(|tail| tail.get(..length))
            .ok_or(TestDeviceError::InvalidRange)?;

        if length == 0 {
            return Ok(());
        }

        // Successful source slicing proves this addition fits within a block.
        let end = offset + length;
        if let Some(destination) = durable.get_mut(&block_number) {
            destination[offset..end].copy_from_slice(source);
        }
        else {
            let mut destination = alloc::vec![0; BLOCK_SIZE].into_boxed_slice();
            destination[offset..end].copy_from_slice(source);
            durable.insert(block_number, destination);
        }
        Ok(())
    }

    /// Discards pending writes and scheduled faults while retaining durable
    /// data.
    ///
    /// This simulates a crash after the test has explicitly chosen which
    /// unflushed bytes, if any, reached persistent storage.
    pub fn crash(&self) {
        let mut state = self.state.lock();
        state.pending = KernelHashMap::new();
        state.failures = [false; 3];
        state.read_failure_at = None;
    }

    /// Counts materialized block buffers in pending and durable storage.
    ///
    /// # Returns
    ///
    /// Returns the total resident buffer count. A block with both versions
    /// contributes two; logical zero-filled blocks contribute none.
    pub fn resident_page_count(&self) -> usize {
        let state = self.state.lock();
        state.pending.len() + state.durable.len()
    }
}

impl BlockDevice for TestBlockDevice {
    /// Gets the fixed logical block size.
    ///
    /// # Returns
    ///
    /// Returns 4096 bytes.
    fn block_size(&self) -> u32 {
        BLOCK_SIZE as u32
    }

    /// Gets the device's logical capacity in blocks.
    ///
    /// # Returns
    ///
    /// Returns the block count supplied at construction.
    fn block_count(&self) -> u64 {
        self.block_count
    }

    /// Reads the latest visible block contents without allocating storage.
    ///
    /// Pending contents take precedence over durable contents. Blocks absent
    /// from both stores read as zeroes.
    ///
    /// # Arguments
    ///
    /// * `block_number` - Zero-based logical block number.
    /// * `buffer`       - Destination containing exactly 4096 bytes.
    ///
    /// # Returns
    ///
    /// Returns success, or `DiskReadError` for bounds, size, or injected
    /// errors. Rejected reads leave the destination unchanged.
    fn read_block(
        &self,
        block_number: u64,
        buffer: &mut [u8],
    ) -> Result<(), FileSystemError> {
        if block_number >= self.block_count || buffer.len() != BLOCK_SIZE {
            return Err(FileSystemError::DiskReadError);
        }

        let mut state = self.state.lock();

        if core::mem::take(&mut state.failures[IoOperation::Read as usize]) {
            return Err(FileSystemError::DiskReadError);
        }

        if state.read_failure_at == Some(block_number) {
            state.read_failure_at = None;
            return Err(FileSystemError::DiskReadError);
        }

        match state.pending.get(&block_number)
            .or_else(|| state.durable.get(&block_number))
        {
            Some(page) => buffer.copy_from_slice(page),
            None => buffer.fill(0),
        }

        Ok(())
    }

    /// Replaces a block's pending image without making it durable.
    ///
    /// The input is copied into owned storage. Repeated writes to one block
    /// retain only its latest pending image.
    ///
    /// # Arguments
    ///
    /// * `block_number` - Zero-based logical block number.
    /// * `buffer`       - Source containing exactly 4096 bytes.
    ///
    /// # Returns
    ///
    /// Returns success, or `DiskWriteError` for bounds, size, or injected
    /// errors. Rejected writes preserve existing pending and durable contents.
    fn write_block(
        &self,
        block_number: u64,
        buffer: &[u8],
    ) -> Result<(), FileSystemError> {
        if block_number >= self.block_count || buffer.len() != BLOCK_SIZE {
            return Err(FileSystemError::DiskWriteError);
        }

        let mut state = self.state.lock();
        if core::mem::take(&mut state.failures[IoOperation::Write as usize]) {
            return Err(FileSystemError::DiskWriteError);
        }

        state.pending.insert(block_number, buffer.to_vec().into_boxed_slice());
        Ok(())
    }

    /// Makes all pending block images durable on successful completion.
    ///
    /// Pending buffers are copied into durable storage, then released.
    /// An injected failure occurs before this copying and leaves pending
    /// contents available for retry. Explicitly persisted bytes remain durable.
    ///
    /// # Returns
    ///
    /// Returns success after persistence, or `DiskWriteError` for an injected
    /// failure.
    fn flush(&self) -> Result<(), FileSystemError> {
        let mut state = self.state.lock();
        if core::mem::take(&mut state.failures[IoOperation::Flush as usize]) {
            return Err(FileSystemError::DiskWriteError);
        }

        let DeviceState { durable, pending, .. } = &mut *state;
        for (&block_number, page) in pending.iter() {
            durable.insert(block_number, page.clone());
        }

        *pending = KernelHashMap::new();
        Ok(())
    }
}

/// Runs sparse-storage, persistence, and device-failure regression groups.
///
/// # Panics
///
/// Panics if any storage-model assertion fails.
pub(super) fn run() {
    crate::sprintln!("[*] CrapFS: sparse block storage");
    test_storage();

    crate::sprintln!("[*] CrapFS: partial and reordered persistence");
    test_persistence();

    crate::sprintln!("[*] CrapFS: block-device failures");
    test_failures();
}

/// Checks sparse capacity, visible writes, flush persistence, and crash loss.
///
/// # Panics
///
/// Panics if reads, allocation counts, or crash results are incorrect.
fn test_storage() {
    // A logical 1 GB volume starts with no resident block buffers.
    let device = TestBlockDevice::new(262_144);
    let mut page = [0xA5; BLOCK_SIZE];
    assert_eq!(device.block_size(), 4096);
    assert_eq!(device.block_count(), 262_144);
    assert_eq!(device.resident_page_count(), 0);
    device.read_block(262_143, &mut page).unwrap();
    assert_eq!(page, [0; BLOCK_SIZE]);
    assert_eq!(device.resident_page_count(), 0);

    device.write_block(7, &[0x11; BLOCK_SIZE]).unwrap();
    device.write_block(262_143, &[0x22; BLOCK_SIZE]).unwrap();
    device.write_block(7, &[0x33; BLOCK_SIZE]).unwrap();
    assert_eq!(device.resident_page_count(), 2);
    device.read_block(7, &mut page).unwrap();
    assert_eq!(page, [0x33; BLOCK_SIZE]);
    device.read_block(262_143, &mut page).unwrap();
    assert_eq!(page, [0x22; BLOCK_SIZE]);

    device.crash();
    assert_eq!(device.resident_page_count(), 0);
    device.read_block(7, &mut page).unwrap();
    assert_eq!(page, [0; BLOCK_SIZE]);
    device.read_block(262_143, &mut page).unwrap();
    assert_eq!(page, [0; BLOCK_SIZE]);

    device.write_block(7, &[0x44; BLOCK_SIZE]).unwrap();
    device.flush().unwrap();
    assert_eq!(device.resident_page_count(), 1);
    device.write_block(7, &[0x55; BLOCK_SIZE]).unwrap();
    assert_eq!(device.resident_page_count(), 2);
    device.crash();
    device.read_block(7, &mut page).unwrap();
    assert_eq!(page, [0x44; BLOCK_SIZE]);
    assert_eq!(device.resident_page_count(), 1);
    device.flush().unwrap();
}

/// Checks torn writes, early persistence, reordering, and repeated crashes.
///
/// # Panics
///
/// Panics if explicitly persisted bytes or their unchanged neighbors are lost.
fn test_persistence() {
    let device = TestBlockDevice::new(8);
    let mut page = [0; BLOCK_SIZE];
    device.write_block(1, &[0x11; BLOCK_SIZE]).unwrap();
    device.write_block(2, &[0x22; BLOCK_SIZE]).unwrap();
    device.flush().unwrap();

    device.write_block(1, &[0xAA; BLOCK_SIZE]).unwrap();
    device.write_block(2, &[0xBB; BLOCK_SIZE]).unwrap();
    device.persist_bytes(2, 0, BLOCK_SIZE).unwrap();
    device.persist_bytes(1, 17, 31).unwrap();

    // Visible data remains the full pending image despite partial persistence.
    device.read_block(1, &mut page).unwrap();
    assert_eq!(page, [0xAA; BLOCK_SIZE]);
    device.crash();
    device.read_block(1, &mut page).unwrap();
    assert!(page[..17].iter().all(|&byte| byte == 0x11));
    assert!(page[17..48].iter().all(|&byte| byte == 0xAA));
    assert!(page[48..].iter().all(|&byte| byte == 0x11));
    device.read_block(2, &mut page).unwrap();
    assert_eq!(page, [0xBB; BLOCK_SIZE]);
    device.crash();
    device.read_block(2, &mut page).unwrap();
    assert_eq!(page, [0xBB; BLOCK_SIZE]);
}

/// Checks rejected requests, one-shot faults, and flush retry behavior.
///
/// # Panics
///
/// Panics if failures alter protected contents or prevent a valid retry.
fn test_failures() {
    use FileSystemError::{DiskReadError, DiskWriteError};
    let device = TestBlockDevice::new(8);
    let mut page = [0xA5; BLOCK_SIZE];

    for block in [8, u64::MAX] {
        assert_eq!(device.read_block(block, &mut page), Err(DiskReadError));
        assert_eq!(device.write_block(block, &page), Err(DiskWriteError));
    }
    assert_eq!(
        device.read_block(0, &mut page[..BLOCK_SIZE - 1]),
        Err(DiskReadError),
    );
    assert_eq!(
        device.write_block(0, &page[..BLOCK_SIZE - 1]),
        Err(DiskWriteError),
    );
    assert_eq!(page, [0xA5; BLOCK_SIZE]);
    assert_eq!(device.resident_page_count(), 0);

    device.fail_next(IoOperation::Read);
    assert_eq!(device.read_block(0, &mut page), Err(DiskReadError));
    assert_eq!(page, [0xA5; BLOCK_SIZE]);
    device.read_block(0, &mut page).unwrap();
    assert_eq!(page, [0; BLOCK_SIZE]);

    device.write_block(1, &[0x11; BLOCK_SIZE]).unwrap();
    device.fail_next(IoOperation::Write);
    assert_eq!(
        device.write_block(1, &[0x22; BLOCK_SIZE]),
        Err(DiskWriteError),
    );
    device.read_block(1, &mut page).unwrap();
    assert_eq!(page, [0x11; BLOCK_SIZE]);

    assert_eq!(
        device.persist_bytes(2, 0, 1),
        Err(TestDeviceError::NoPendingWrite),
    );
    for (offset, length) in [(BLOCK_SIZE, 1), (usize::MAX, 1), (1, usize::MAX)]
    {
        assert_eq!(
            device.persist_bytes(1, offset, length),
            Err(TestDeviceError::InvalidRange),
        );
    }
    device.persist_bytes(1, BLOCK_SIZE, 0).unwrap();
    assert_eq!(device.resident_page_count(), 1);

    device.fail_next(IoOperation::Flush);
    assert_eq!(device.flush(), Err(DiskWriteError));
    device.read_block(1, &mut page).unwrap();
    assert_eq!(page, [0x11; BLOCK_SIZE]);
    device.flush().unwrap();
    device.crash();
    device.read_block(1, &mut page).unwrap();
    assert_eq!(page, [0x11; BLOCK_SIZE]);

    // Failed flush does not undo bytes already persisted before the failure.
    device.write_block(1, &[0x33; BLOCK_SIZE]).unwrap();
    device.persist_bytes(1, 0, 13).unwrap();
    device.fail_next(IoOperation::Flush);
    assert_eq!(device.flush(), Err(DiskWriteError));
    device.crash();
    device.read_block(1, &mut page).unwrap();
    assert!(page[..13].iter().all(|&byte| byte == 0x33));
    assert!(page[13..].iter().all(|&byte| byte == 0x11));
}
