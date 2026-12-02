//! Checked access to explicitly encoded CrapFS fields.
//!
//! Offsets are measured in bytes from the supplied slice's beginning.
//! Integers use little-endian encoding; fixed byte arrays retain their order.
//! UUID callers use these arrays with `Uuid::from_bytes` and `Uuid::as_bytes`.
//!
//! Every access validates its full range before copying. Invalid ranges return
//! an error without panicking or partially modifying the destination. Record
//! codecs remain responsible for signatures, checksums, reserved bytes, and
//! semantic validation. Successful field access does not validate a record.

#![allow(dead_code)]

/// Errors encountered while accessing encoded CrapFS fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CodecError {
    /// The offset or requested field length exceeds the buffer bounds.
    OutOfBounds,
}

/// Copies a fixed number of bytes without changing their order.
///
/// The two slice checks avoid computing `offset + N`, so even an overflowing
/// requested range is rejected safely. Empty reads permit an offset exactly
/// at the end of the slice.
///
/// # Arguments
///
/// * `buffer` - Encoded bytes containing the field.
/// * `offset` - Field's starting byte offset.
///
/// # Returns
///
/// Returns the copied array, or `OutOfBounds` if the entire field does not fit.
pub(super) fn read_bytes<const N: usize>(
    buffer: &[u8],
    offset: usize,
) -> Result<[u8; N], CodecError> {
    let source = buffer
        .get(offset..)
        .and_then(|tail| tail.get(..N))
        .ok_or(CodecError::OutOfBounds)?;

    let mut bytes = [0u8; N];
    bytes.copy_from_slice(source);

    Ok(bytes)
}

/// Writes bytes after validating the complete destination range.
///
/// An invalid range leaves every destination byte unchanged. Empty writes
/// permit an offset exactly at the end of the slice.
///
/// # Arguments
///
/// * `buffer` - Destination bytes to modify.
/// * `offset` - Field's starting byte offset.
/// * `bytes`  - Field bytes in their required disk order.
///
/// # Returns
///
/// Returns success after copying, or `OutOfBounds` without changing the buffer.
pub(super) fn write_bytes(
    buffer: &mut [u8],
    offset: usize,
    bytes: &[u8],
) -> Result<(), CodecError> {
    let destination = buffer
        .get_mut(offset..)
        .and_then(|tail| tail.get_mut(..bytes.len()))
        .ok_or(CodecError::OutOfBounds)?;

    destination.copy_from_slice(bytes);
    Ok(())
}

/// Reads a little-endian 16-bit integer without requiring alignment.
///
/// # Arguments
///
/// * `buffer` - Encoded bytes containing the field.
/// * `offset` - Field's starting byte offset.
///
/// # Returns
///
/// Returns the decoded value, or `OutOfBounds` if two bytes do not fit.
pub(super) fn read_u16(buffer: &[u8], offset: usize) -> Result<u16, CodecError>
{
    Ok(u16::from_le_bytes(read_bytes::<2>(buffer, offset)?))
}

/// Reads a little-endian 32-bit integer without requiring alignment.
///
/// # Arguments
///
/// * `buffer` - Encoded bytes containing the field.
/// * `offset` - Field's starting byte offset.
///
/// # Returns
///
/// Returns the decoded value, or `OutOfBounds` if four bytes do not fit.
pub(super) fn read_u32(buffer: &[u8], offset: usize) -> Result<u32, CodecError>
{
    Ok(u32::from_le_bytes(read_bytes::<4>(buffer, offset)?))
}

/// Reads a little-endian 64-bit integer without requiring alignment.
///
/// # Arguments
///
/// * `buffer` - Encoded bytes containing the field.
/// * `offset` - Field's starting byte offset.
///
/// # Returns
///
/// Returns the decoded value, or `OutOfBounds` if eight bytes do not fit.
pub(super) fn read_u64(buffer: &[u8], offset: usize) -> Result<u64, CodecError>
{
    Ok(u64::from_le_bytes(read_bytes::<8>(buffer, offset)?))
}

/// Writes a 16-bit integer in little-endian order.
///
/// # Arguments
///
/// * `buffer` - Destination bytes to modify.
/// * `offset` - Field's starting byte offset.
/// * `value`  - Integer to encode.
///
/// # Returns
///
/// Returns success, or `OutOfBounds` without changing the buffer.
pub(super) fn write_u16(
    buffer: &mut [u8],
    offset: usize,
    value: u16,
) -> Result<(), CodecError> {
    write_bytes(buffer, offset, &value.to_le_bytes())
}

/// Writes a 32-bit integer in little-endian order.
///
/// # Arguments
///
/// * `buffer` - Destination bytes to modify.
/// * `offset` - Field's starting byte offset.
/// * `value`  - Integer to encode.
///
/// # Returns
///
/// Returns success, or `OutOfBounds` without changing the buffer.
pub(super) fn write_u32(
    buffer: &mut [u8],
    offset: usize,
    value: u32,
) -> Result<(), CodecError> {
    write_bytes(buffer, offset, &value.to_le_bytes())
}

/// Writes a 64-bit integer in little-endian order.
///
/// # Arguments
///
/// * `buffer` - Destination bytes to modify.
/// * `offset` - Field's starting byte offset.
/// * `value`  - Integer to encode.
///
/// # Returns
///
/// Returns success, or `OutOfBounds` without changing the buffer.
pub(super) fn write_u64(
    buffer: &mut [u8],
    offset: usize,
    value: u64,
) -> Result<(), CodecError> {
    write_bytes(buffer, offset, &value.to_le_bytes())
}
