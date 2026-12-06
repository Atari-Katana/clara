use super::*;

#[test]
fn f16_f32_conversions_cover_normals_subnormals_and_specials() {
    // Exact powers of two & small integers
    for &(val, expected_bits) in &[
        (0.0f32, 0x0000u16),
        (-0.0f32, 0x8000u16),
        (1.0f32, 0x3C00u16),
        (-1.0f32, 0xBC00u16),
        (2.0f32, 0x4000u16),
        (0.5f32, 0x3800u16),
        (65504.0f32, 0x7BFFu16),
        (f32::INFINITY, 0x7C00u16),
        (f32::NEG_INFINITY, 0xFC00u16),
    ] {
        let bits = f32_to_f16(val);
        assert_eq!(bits, expected_bits, "f32_to_f16({val})");
        let back = f16_to_f32(bits);
        assert_eq!(back.to_bits(), val.to_bits(), "f16_to_f32(0x{bits:04x})");
    }

    // Smallest positive subnormal f16 = 2^-24
    let min_sub = f16_to_f32(0x0001);
    assert!((min_sub - 2.0f32.powi(-24)).abs() < 1e-12);
    assert_eq!(f32_to_f16(min_sub), 0x0001);

    // NaN preservation
    assert!(f16_to_f32(0x7E01).is_nan());
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
}

#[test]
fn safetensors_f32_and_f16_roundtrip_and_malformed_validation() {
    let w1 = vec![1.25f32, -0.5, 3.5, 0.0, -42.125, 0.00012207031];
    let w2_f16_bytes = f32_slice_to_f16_le_bytes(&[1.0, -2.0, 0.5, 0.25]);
    let w1_bytes = f32_slice_to_le_bytes(&w1);

    let bytes = serialize_safetensors([
        (
            "layer.0.weight",
            TensorView {
                dtype: DType::F32,
                shape: vec![2, 3],
                data: &w1_bytes,
            },
        ),
        (
            "layer.0.half",
            TensorView {
                dtype: DType::F16,
                shape: vec![2, 2],
                data: &w2_f16_bytes,
            },
        ),
    ])
    .unwrap();

    let parsed = deserialize_safetensors(&bytes).unwrap();
    assert_eq!(parsed.len(), 2);
    let t1 = parsed.get("layer.0.weight").unwrap();
    assert_eq!(t1.dtype, DType::F32);
    assert_eq!(t1.shape, vec![2, 3]);
    assert_eq!(t1.to_f32_vec().unwrap(), w1);

    let t2 = parsed.get("layer.0.half").unwrap();
    assert_eq!(t2.dtype, DType::F16);
    assert_eq!(t2.to_f32_vec().unwrap(), vec![1.0, -2.0, 0.5, 0.25]);

    // Test __metadata__ tolerance
    let meta_hdr = br#"{"__metadata__":{"format":"pt"},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut with_meta = Vec::new();
    with_meta.extend_from_slice(&(meta_hdr.len() as u64).to_le_bytes());
    with_meta.extend_from_slice(meta_hdr);
    with_meta.extend_from_slice(&7.5f32.to_le_bytes());
    let parsed_meta = deserialize_safetensors(&with_meta).unwrap();
    assert_eq!(parsed_meta["x"].to_f32_vec().unwrap(), vec![7.5]);

    // Malformed inputs must return Err, never panic
    assert!(deserialize_safetensors(&[]).is_err());
    assert!(deserialize_safetensors(&[0u8; 7]).is_err());
    assert!(deserialize_safetensors(&u64::MAX.to_le_bytes()).is_err());

    // Truncated payload
    let truncated = &bytes[..bytes.len() - 1];
    assert!(deserialize_safetensors(truncated).is_err());

    // Unsupported dtype
    let bad_dtype = br#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}     "#;
    let mut bad_buf = Vec::new();
    bad_buf.extend_from_slice(&(bad_dtype.len() as u64).to_le_bytes());
    bad_buf.extend_from_slice(bad_dtype);
    bad_buf.extend_from_slice(&[0u8; 1]);
    assert!(deserialize_safetensors(&bad_buf).is_err());

    // Out-of-bounds offset
    let oob_hdr = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,999]}}"#;
    let mut oob_buf = Vec::new();
    oob_buf.extend_from_slice(&(oob_hdr.len() as u64).to_le_bytes());
    oob_buf.extend_from_slice(oob_hdr);
    oob_buf.extend_from_slice(&[0u8; 4]);
    assert!(deserialize_safetensors(&oob_buf).is_err());

    // Overlapping offsets
    let ov_hdr = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
    let mut ov_buf = Vec::new();
    ov_buf.extend_from_slice(&(ov_hdr.len() as u64).to_le_bytes());
    ov_buf.extend_from_slice(ov_hdr);
    ov_buf.extend_from_slice(&[0u8; 8]);
    assert!(deserialize_safetensors(&ov_buf).is_err());
}

#[test]
fn bf16_and_eagle3_metadata_dtypes_roundtrip() {
    for &val in &[0.0f32, -0.0f32, 1.0, -1.0, 3.5, 1e10, f32::INFINITY, f32::NEG_INFINITY] {
        let bits = f32_to_bf16(val);
        let back = bf16_to_f32(bits);
        assert_eq!(back.to_bits(), (val.to_bits() & 0xFFFF_0000), "bf16 exact normal/special for {val}");
    }
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    // Rounding tie-to-even test: 1.0078125 (0x3F81_0000) + half-ulp stays even; 0x3F81_8000 rounds to 0x3F82
    assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
    assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);

    let bf16_bytes = f32_slice_to_bf16_le_bytes(&[1.5, -2.25, 0.0, 4.0]);
    let mut i64_bytes = Vec::new();
    for v in [10i64, -3i64] {
        i64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut i32_bytes = Vec::new();
    for v in [7i32, -9i32] {
        i32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let bool_bytes = vec![1u8, 0u8, 1u8];

    let encoded = serialize_safetensors([
        (
            "w_bf16",
            TensorView {
                dtype: DType::BF16,
                shape: vec![2, 2],
                data: &bf16_bytes,
            },
        ),
        (
            "d2t_i64",
            TensorView {
                dtype: DType::I64,
                shape: vec![2],
                data: &i64_bytes,
            },
        ),
        (
            "d2t_i32",
            TensorView {
                dtype: DType::I32,
                shape: vec![2],
                data: &i32_bytes,
            },
        ),
        (
            "t2d",
            TensorView {
                dtype: DType::Bool,
                shape: vec![3],
                data: &bool_bytes,
            },
        ),
    ])
    .unwrap();

    let parsed = deserialize_safetensors(&encoded).unwrap();
    assert_eq!(parsed["w_bf16"].to_f32_vec().unwrap(), vec![1.5, -2.25, 0.0, 4.0]);
    assert!(parsed["d2t_i64"].to_f32_vec().is_err());
    assert_eq!(parsed["d2t_i64"].to_i64_vec().unwrap(), vec![10, -3]);
    assert_eq!(parsed["d2t_i32"].to_i64_vec().unwrap(), vec![7, -9]);
    assert_eq!(parsed["t2d"].to_bool_vec().unwrap(), vec![true, false, true]);
}
