//! Integrity-checked LZ4/raw envelope codec for Clara's soul durable records.

use std::time::Instant;

use sha2::{Digest, Sha256};

const MAGIC_V1: [u8; 4] = *b"CLZ4";
const MAGIC_V0: [u8; 4] = *b"CLZ0";
const HEADER_V1_LEN: usize = 4 + 2 + 1 + 8 + 8 + 4 + 4 + 32; // 63 bytes
const HEADER_V0_LEN: usize = 4 + 2 + 8 + 8 + 4; // 26 bytes

/// Payload encoding flag inside the `CLZ4` v1 envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EnvelopeCodec {
    Raw = 0,
    Lz4 = 1,
}

/// Decoded envelope metadata + uncompressed payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedEnvelope {
    pub schema_version: u16,
    pub codec: EnvelopeCodec,
    pub record_id: u64,
    pub sequence: u64,
    pub payload: Vec<u8>,
}

/// Separate timing and size telemetry for codec operations.
#[derive(Debug, Clone, Default)]
pub struct CodecTimings {
    pub serialize_us: u64,
    pub compress_us: u64,
    pub decompress_us: u64,
    pub deserialize_us: u64,
    pub logical_bytes: usize,
    pub stored_bytes: usize,
}

/// Errors returned on corrupted, truncated, checksum-mismatched, or oversized envelopes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    Truncated,
    InvalidMagic,
    UnsupportedVersion(u16),
    InvalidCodecTag(u8),
    Oversized { requested: usize, limit: usize },
    LengthMismatch,
    ChecksumMismatch,
    DecompressFailed(String),
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CodecError::Truncated => write!(f, "corrupt envelope: truncated bytes"),
            CodecError::InvalidMagic => write!(f, "corrupt envelope: invalid magic header"),
            CodecError::UnsupportedVersion(v) => {
                write!(f, "unsupported envelope schema version {v}")
            }
            CodecError::InvalidCodecTag(t) => write!(f, "invalid envelope codec tag {t}"),
            CodecError::Oversized { requested, limit } => {
                write!(f, "envelope output size {requested} exceeds limit {limit}")
            }
            CodecError::LengthMismatch => write!(f, "envelope payload length mismatch"),
            CodecError::ChecksumMismatch => write!(f, "envelope SHA-256 integrity mismatch"),
            CodecError::DecompressFailed(msg) => write!(f, "LZ4 decompression failed: {msg}"),
        }
    }
}

impl std::error::Error for CodecError {}

/// Encodes `payload` into a v1 integrity-checked `CLZ4` envelope.
///
/// Automatically falls back to [`EnvelopeCodec::Raw`] if `payload.len() < min_compress_bytes`,
/// `force_raw` is true, or LZ4 output is not strictly smaller than `payload`.
pub fn encode_record(
    record_id: u64,
    sequence: u64,
    payload: &[u8],
    min_compress_bytes: usize,
    force_raw: bool,
) -> (Vec<u8>, CodecTimings) {
    let t0 = Instant::now();
    let digest: [u8; 32] = Sha256::digest(payload).into();

    let (codec, body) = if force_raw || payload.len() < min_compress_bytes {
        (EnvelopeCodec::Raw, payload.to_vec())
    } else {
        let compressed = lz4_flex::block::compress(payload);
        if compressed.len() < payload.len() {
            (EnvelopeCodec::Lz4, compressed)
        } else {
            (EnvelopeCodec::Raw, payload.to_vec())
        }
    };
    let compress_us = t0.elapsed().as_micros() as u64;

    let mut out = Vec::with_capacity(HEADER_V1_LEN + body.len());
    out.extend_from_slice(&MAGIC_V1);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.push(codec as u8);
    out.extend_from_slice(&record_id.to_le_bytes());
    out.extend_from_slice(&sequence.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(&body);

    let timings = CodecTimings {
        compress_us,
        logical_bytes: payload.len(),
        stored_bytes: out.len(),
        ..CodecTimings::default()
    };
    (out, timings)
}

/// Encodes a legacy `CLZ0` v0 raw envelope (used to test backward-compatible migration/decoding).
pub fn encode_legacy_v0(record_id: u64, sequence: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_V0_LEN + payload.len());
    out.extend_from_slice(&MAGIC_V0);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&record_id.to_le_bytes());
    out.extend_from_slice(&sequence.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decodes and validates a `CLZ4` (v1) or legacy `CLZ0` (v0) envelope within `max_output_bytes`.
pub fn decode_record(
    bytes: &[u8],
    max_output_bytes: usize,
) -> Result<(DecodedEnvelope, CodecTimings), CodecError> {
    if bytes.len() < 6 {
        return Err(CodecError::Truncated);
    }
    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());

    if magic == MAGIC_V0 && version == 0 {
        if bytes.len() < HEADER_V0_LEN {
            return Err(CodecError::Truncated);
        }
        let record_id = u64::from_le_bytes(bytes[6..14].try_into().unwrap());
        let sequence = u64::from_le_bytes(bytes[14..22].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[22..26].try_into().unwrap()) as usize;
        if len > max_output_bytes {
            return Err(CodecError::Oversized {
                requested: len,
                limit: max_output_bytes,
            });
        }
        let body = &bytes[HEADER_V0_LEN..];
        if body.len() != len {
            return Err(CodecError::LengthMismatch);
        }
        let timings = CodecTimings {
            logical_bytes: len,
            stored_bytes: bytes.len(),
            ..CodecTimings::default()
        };
        return Ok((
            DecodedEnvelope {
                schema_version: 0,
                codec: EnvelopeCodec::Raw,
                record_id,
                sequence,
                payload: body.to_vec(),
            },
            timings,
        ));
    }

    if magic != MAGIC_V1 {
        return Err(CodecError::InvalidMagic);
    }
    if version != 1 {
        return Err(CodecError::UnsupportedVersion(version));
    }
    if bytes.len() < HEADER_V1_LEN {
        return Err(CodecError::Truncated);
    }

    let codec = match bytes[6] {
        0 => EnvelopeCodec::Raw,
        1 => EnvelopeCodec::Lz4,
        other => return Err(CodecError::InvalidCodecTag(other)),
    };
    let record_id = u64::from_le_bytes(bytes[7..15].try_into().unwrap());
    let sequence = u64::from_le_bytes(bytes[15..23].try_into().unwrap());
    let uncompressed_len = u32::from_le_bytes(bytes[23..27].try_into().unwrap()) as usize;
    let compressed_len = u32::from_le_bytes(bytes[27..31].try_into().unwrap()) as usize;
    let expected_sha: [u8; 32] = bytes[31..63].try_into().unwrap();

    if uncompressed_len > max_output_bytes {
        return Err(CodecError::Oversized {
            requested: uncompressed_len,
            limit: max_output_bytes,
        });
    }

    let body = &bytes[HEADER_V1_LEN..];
    if body.len() != compressed_len {
        return Err(CodecError::LengthMismatch);
    }

    let t0 = Instant::now();
    let payload = match codec {
        EnvelopeCodec::Raw => {
            if body.len() != uncompressed_len {
                return Err(CodecError::LengthMismatch);
            }
            body.to_vec()
        }
        EnvelopeCodec::Lz4 => lz4_flex::block::decompress(body, uncompressed_len)
            .map_err(|e| CodecError::DecompressFailed(e.to_string()))?,
    };
    let decompress_us = t0.elapsed().as_micros() as u64;

    if payload.len() != uncompressed_len {
        return Err(CodecError::LengthMismatch);
    }

    let actual_sha: [u8; 32] = Sha256::digest(&payload).into();
    if actual_sha != expected_sha {
        return Err(CodecError::ChecksumMismatch);
    }

    let timings = CodecTimings {
        decompress_us,
        logical_bytes: payload.len(),
        stored_bytes: bytes.len(),
        ..CodecTimings::default()
    };
    Ok((
        DecodedEnvelope {
            schema_version: 1,
            codec,
            record_id,
            sequence,
            payload,
        },
        timings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_unicode_compressible_and_incompressible_and_v0() {
        let rep = "Clara Pennington — Victorian London & RTX 5060 Ti.\n".repeat(40);
        let (enc, t_enc) = encode_record(42, 7, rep.as_bytes(), 64, false);
        assert!(enc.len() < rep.len());
        assert_eq!(t_enc.logical_bytes, rep.len());
        let (dec, _) = decode_record(&enc, 1024 * 1024).unwrap();
        assert_eq!(dec.codec, EnvelopeCodec::Lz4);
        assert_eq!(dec.record_id, 42);
        assert_eq!(dec.sequence, 7);
        assert_eq!(dec.payload, rep.as_bytes());

        // Small payload selects Raw automatically
        let tiny = b"hi";
        let (enc_tiny, _) = encode_record(1, 2, tiny, 64, false);
        let (dec_tiny, _) = decode_record(&enc_tiny, 1024).unwrap();
        assert_eq!(dec_tiny.codec, EnvelopeCodec::Raw);
        assert_eq!(dec_tiny.payload, tiny);

        // Legacy v0 decode still works
        let v0 = encode_legacy_v0(9, 10, b"legacy payload");
        let (dec_v0, _) = decode_record(&v0, 1024).unwrap();
        assert_eq!(dec_v0.schema_version, 0);
        assert_eq!(dec_v0.payload, b"legacy payload");
    }

    #[test]
    fn corrupt_truncated_checksum_and_oversize_rejected() {
        let data = "Repeating record payload for corruption test.\n".repeat(16);
        let (mut enc, _) = encode_record(1, 1, data.as_bytes(), 32, false);

        // Oversize check
        assert_eq!(
            decode_record(&enc, 10).unwrap_err(),
            CodecError::Oversized {
                requested: data.len(),
                limit: 10
            }
        );

        // Truncated check
        assert!(decode_record(&enc[..enc.len() - 3], 1024 * 1024).is_err());

        // Checksum tamper check (flip a bit in stored SHA-256)
        enc[35] ^= 0x01;
        assert_eq!(
            decode_record(&enc, 1024 * 1024).unwrap_err(),
            CodecError::ChecksumMismatch
        );
    }
}
