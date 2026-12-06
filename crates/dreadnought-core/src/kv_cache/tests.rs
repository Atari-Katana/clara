use super::*;

#[test]
fn paged_sequence_view_truncate_and_clear_delegate_correctly() {
    let cfg = PageConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 2,
        page_size: 2,
        max_pages: 4,
    };
    let mut pool = PagedKvPool::new_dense(cfg);
    let mut seq = SequenceKvState::new();
    {
        let mut view = PagedSequenceView {
            seq: &mut seq,
            pool: &mut pool,
        };
        view.append_layer_token(0, &[1.0, 2.0], &[3.0, 4.0]);
        view.append_layer_token(0, &[5.0, 6.0], &[7.0, 8.0]);
        view.append_layer_token(0, &[9.0, 10.0], &[11.0, 12.0]);
        assert_eq!(view.seq_len(), 3);

        // Truncating above current length is a safe no-op
        view.truncate(10);
        assert_eq!(view.seq_len(), 3);

        // Truncate down to 1 token
        view.truncate(1);
        assert_eq!(view.seq_len(), 1);
        let mut k = Vec::new();
        let mut v = Vec::new();
        view.read_layer(0, &mut k, &mut v);
        assert_eq!(k, vec![1.0, 2.0]);
        assert_eq!(v, vec![3.0, 4.0]);

        // Clear releases all pages
        view.clear();
        assert_eq!(view.seq_len(), 0);
    }
    assert_eq!(pool.used_pages(), 0);
}

#[test]
fn truncate_cow_out_of_pages_preserves_sequence_consistency() {
    let cfg = PageConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 2,
        page_size: 2,
        max_pages: 2,
    };
    let mut pool = PagedKvPool::new_dense(cfg);
    let mut seq_a = SequenceKvState::new();
    {
        let mut view = PagedSequenceView {
            seq: &mut seq_a,
            pool: &mut pool,
        };
        for i in 0..4 {
            let v = i as f32 + 1.0;
            view.append_layer_token(0, &[v, v], &[v, v]);
        }
    }
    let mut seq_b = SequenceKvState::from_matched_prefix(seq_a.pages().to_vec(), 4, &mut pool)
        .expect("shared prefix");
    assert_eq!(pool.free_pages(), 0);

    let err = seq_b
        .truncate(&mut pool, 1)
        .expect_err("expected OutOfPages on CoW");
    assert_eq!(err, KvError::OutOfPages);
    assert_eq!(seq_b.len(), 4);
    assert_eq!(seq_b.pages().len(), 2);
    assert_eq!(pool.ref_count(seq_a.pages()[0]), 2);
    assert_eq!(pool.ref_count(seq_a.pages()[1]), 2);

    seq_a.release_all(&mut pool);
    seq_b.release_all(&mut pool);
    assert_eq!(pool.used_pages(), 0);
}
