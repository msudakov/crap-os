//! Regression checks for disk-field byte encoding and range failures.
//!
//! Literal byte fixtures independently check encoding and decoding. Bounds
//! cases include truncated fields, extreme offsets, and empty accesses.

#![allow(dead_code)]

use super::super::codec::*;
use crate::crypto::Uuid;

/// Runs encoding and bounds regression groups.
///
/// # Panics
///
/// Panics if a codec produces unexpected bytes, values, or failure behavior.
pub(super) fn run() {
    crate::sprintln!("[*] CrapFS: field encoding");
    test_encoding();

    crate::sprintln!("[*] CrapFS: codec bounds");
    test_bounds();
}

/// Checks integer byte order, unaligned access, and canonical UUID storage.
///
/// # Panics
///
/// Panics if encoding changes surrounding bytes or disagrees with fixtures.
fn test_encoding() {
    let expected = [
        0xA5,
        0x34, 0x12,
        0xEF, 0xCD, 0xAB, 0x89,
        0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01,
        0xA5,
    ];
    assert_eq!(read_u16(&expected, 1), Ok(0x1234));
    assert_eq!(read_u32(&expected, 3), Ok(0x89AB_CDEF));
    assert_eq!(read_u64(&expected, 7), Ok(0x0123_4567_89AB_CDEF));

    let mut encoded = [0xA5; 16];
    write_u16(&mut encoded, 1, 0x1234).unwrap();
    write_u32(&mut encoded, 3, 0x89AB_CDEF).unwrap();
    write_u64(&mut encoded, 7, 0x0123_4567_89AB_CDEF).unwrap();
    assert_eq!(encoded, expected);

    let uuid_bytes = [
        0xA4, 0x8F, 0xE1, 0x83, 0xFD, 0x40, 0x4C, 0x92,
        0xB8, 0x3A, 0xC7, 0xC9, 0xF0, 0x8F, 0xC6, 0x09,
    ];
    let uuid = Uuid::from_bytes(uuid_bytes);
    let mut encoded = [0xA5; 18];
    write_bytes(&mut encoded, 1, uuid.as_bytes()).unwrap();
    assert_eq!(&encoded[1..17], &uuid_bytes);
    assert_eq!(encoded[0], 0xA5);
    assert_eq!(encoded[17], 0xA5);
    assert_eq!(
        Uuid::from_bytes(read_bytes::<16>(&encoded, 1).unwrap()),
        uuid,
    );
}

/// Checks boundary acceptance and rejection without partial writes.
///
/// # Panics
///
/// Panics if an invalid access succeeds or modifies any destination byte.
fn test_bounds() {
    let error = CodecError::OutOfBounds;
    let mut buffer = [0xA5; 16];

    // Exact-end scalar fields fit; shifting one byte farther must fail.
    assert_eq!(read_u16(&buffer, 14), Ok(0xA5A5));
    assert_eq!(read_u32(&buffer, 12), Ok(0xA5A5_A5A5));
    assert_eq!(read_u64(&buffer, 8), Ok(0xA5A5_A5A5_A5A5_A5A5));
    assert_eq!(read_u16(&buffer, 15), Err(error));
    assert_eq!(read_u32(&buffer, 13), Err(error));
    assert_eq!(read_u64(&buffer, 9), Err(error));

    assert_eq!(write_u16(&mut buffer, 15, 0), Err(error));
    assert_eq!(buffer, [0xA5; 16]);
    assert_eq!(write_u32(&mut buffer, 13, 0), Err(error));
    assert_eq!(buffer, [0xA5; 16]);
    assert_eq!(write_u64(&mut buffer, 9, 0), Err(error));
    assert_eq!(buffer, [0xA5; 16]);

    for offset in [17, usize::MAX - 1, usize::MAX] {
        assert_eq!(read_bytes::<16>(&buffer, offset), Err(error));
        assert_eq!(write_bytes(&mut buffer, offset, &[0; 16]), Err(error));
        assert_eq!(buffer, [0xA5; 16]);
    }

    assert_eq!(read_bytes::<0>(&buffer, 16), Ok([]));
    assert_eq!(write_bytes(&mut buffer, 16, &[]), Ok(()));
    assert_eq!(read_bytes::<0>(&buffer, 17), Err(error));
    assert_eq!(write_bytes(&mut buffer, 17, &[]), Err(error));
    assert_eq!(buffer, [0xA5; 16]);

    assert_eq!(read_bytes::<0>(&[], 0), Ok([]));
    assert_eq!(read_u16(&[], 0), Err(error));
    assert_eq!(write_bytes(&mut [], 0, &[]), Ok(()));
    assert_eq!(write_u16(&mut [], 0, 0), Err(error));
}
