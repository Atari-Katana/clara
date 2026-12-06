use super::*;
use crate::kv::KvCache;
#[cfg(feature = "dreadnought-spec")]
use crate::model::TransformerModel;
use dreadnought_core::kv_cache::{PageConfig, PagedKvPool, PagedSequenceView, SequenceKvState};

#[test]
fn paged_kv_adapter_truncate_and_clear_do_not_panic() {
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
        let mut adapter = PagedKvAdapter::new(&mut view);
        adapter.append(0, &[1.0, 2.0], &[3.0, 4.0]);
        adapter.append(0, &[5.0, 6.0], &[7.0, 8.0]);
        assert_eq!(adapter.seq_len(), 2);

        adapter.truncate(1);
        assert_eq!(adapter.seq_len(), 1);
        let mut k = Vec::new();
        let mut v = Vec::new();
        adapter.read_layer(0, &mut k, &mut v);
        assert_eq!(k, vec![1.0, 2.0]);
        assert_eq!(v, vec![3.0, 4.0]);

        adapter.clear();
        assert_eq!(adapter.seq_len(), 0);
    }
    assert_eq!(pool.used_pages(), 0);
}

#[cfg(feature = "dreadnought-spec")]
#[test]
fn serve_speculative_streaming_emits_exact_tokens_in_order() {
    use crate::engine::fnv1a_logits_hash;
    use crate::model::TransformerConfig;
    use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};

    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let mut engine_a = DreadnoughtServingEngine::new(model.clone(), 4, 32, 2, 0);
    let mut engine_b = DreadnoughtServingEngine::new(model, 4, 32, 2, 0);

    let mut draft_a = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let mut draft_b = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let spec_cfg = Eagle3Config {
        draft_steps: 3,
        fusion_layers: vec![0, 1, 3],
        temperature: 0.0,
        seed: 7,
    };
    let prompt = [1u32, 5, 12, 3, 27, 8];

    let (toks_a, logits_a, stats_a) =
        engine_a.serve_speculative(&prompt, 8, None, &mut draft_a, &spec_cfg);

    let mut streamed = Vec::new();
    let (toks_b, logits_b, stats_b) = engine_b.serve_speculative_streaming(
        &prompt,
        8,
        None,
        &mut draft_b,
        &spec_cfg,
        &mut |tok, step| streamed.push((step, tok)),
    );

    assert_eq!(toks_a, toks_b);
    assert_eq!(fnv1a_logits_hash(&logits_a), fnv1a_logits_hash(&logits_b));
    assert_eq!(stats_a.total_accepted, stats_b.total_accepted);
    assert_eq!(streamed.len(), toks_b.len());
    for (i, &(step, tok)) in streamed.iter().enumerate() {
        assert_eq!(step, i);
        assert_eq!(tok, toks_b[i]);
    }
}

#[cfg(feature = "dreadnought-spec")]
#[test]
fn serve_speculative_locks_matched_prefix_before_eviction_and_avoids_zero_hit() {
    use crate::engine::{fnv1a_logits_hash, Engine, GenerationConfig};
    use crate::model::TransformerConfig;
    use crate::sampler::SamplingParams;
    use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};

    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let base_engine = Engine::new(model.clone());

    // Pool capacity of 3 pages (12 tokens) at page_size=4 forces eviction during Req 2.
    let mut serving = DreadnoughtServingEngine::new(model, 4, 3, 2, 0);
    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let spec_cfg = Eagle3Config {
        draft_steps: 2,
        fusion_layers: vec![0, 1, 3],
        temperature: 0.0,
        seed: 7,
    };

    // Req 1 caches 1 full page [1, 2, 3, 4] (1 cached page, 2 free pages).
    let prompt_1 = [1u32, 2, 3, 4, 5];
    let _ = serving.serve_speculative(&prompt_1, 1, None, &mut draft, &spec_cfg);
    assert_eq!(serving.inner().scheduler().radix().cached_pages(), 1);

    // Req 2 has prompt.len() == page_size (max_usable == 0): must NOT record a prefix hit.
    let prompt_exact_page = [1u32, 2, 3, 4];
    let _ = serving.serve_speculative(&prompt_exact_page, 1, None, &mut draft, &spec_cfg);
    assert_eq!(serving.inner().scheduler().radix().prefix_hits(), 0);

    // Req 3 matches [1, 2, 3, 4] and requests 7 new tokens (needed_pages == 3 > free_pages == 2),
    // triggering evict(1) before allocation. Locking matched.last_node before evict prevents
    // InvalidPage panic.
    let (toks, logits, _) =
        serving.serve_speculative(&prompt_1, 7, None, &mut draft, &spec_cfg);
    let baseline = base_engine.generate(
        &prompt_1,
        &GenerationConfig {
            max_new_tokens: 7,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );
    assert_eq!(toks, baseline.generated_tokens);
    assert_eq!(fnv1a_logits_hash(&logits), fnv1a_logits_hash(&baseline.step_logits));
}

#[cfg(feature = "dreadnought-spec")]
#[test]
fn serve_speculative_partial_page_does_not_poison_radix_cache() {
    use crate::engine::{fnv1a_logits_hash, Engine, GenerationConfig};
    use crate::model::TransformerConfig;
    use crate::sampler::SamplingParams;
    use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};

    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let base_engine = Engine::new(model.clone());

    let mut serving = DreadnoughtServingEngine::new(model, 4, 32, 2, 0);
    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let spec_cfg = Eagle3Config {
        draft_steps: 3,
        fusion_layers: vec![0, 1, 3],
        temperature: 0.0,
        seed: 7,
    };

    // prompt.len() == 3, max_new_tokens == 1, page_size == 4:
    // seq.len() stays 3 (partial page), while prompt + generated has len 4.
    // RadixCache must NOT insert the partial 3-token page as a 4-token block.
    let prompt_a = [1u32, 5, 12];
    let (toks_a, _, _) = serving.serve_speculative(&prompt_a, 1, None, &mut draft, &spec_cfg);
    assert_eq!(toks_a.len(), 1);
    assert_eq!(serving.inner().scheduler().radix().cached_pages(), 0);

    // Follow-up prompt starting with [1, 5, 12, toks_a[0], 9] must match baseline bit-identically.
    let prompt_b = [1u32, 5, 12, toks_a[0], 9];
    let (toks_b, logits_b, _) =
        serving.serve_speculative(&prompt_b, 6, None, &mut draft, &spec_cfg);
    let base_b = base_engine.generate(
        &prompt_b,
        &GenerationConfig {
            max_new_tokens: 6,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );
    assert_eq!(toks_b, base_b.generated_tokens);
    assert_eq!(fnv1a_logits_hash(&logits_b), fnv1a_logits_hash(&base_b.step_logits));
}
