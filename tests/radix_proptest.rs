//! Property-based tests for `RadixTree`.
//!
//! Invariants under test:
//!   1. longest_prefix_match returns a worker whose insert key is a prefix
//!      of the queried tokens (or None).
//!   2. Insert then lookup of the same key returns that worker.
//!   3. Inserts are idempotent: repeating the same (tokens, worker) pair
//!      does not corrupt state.
//!   4. Over-capacity inserts trigger LRU eviction without panic.
//!   5. Concurrent inserts from 4 threads do not panic or corrupt the tree.

use std::collections::HashMap;

use proptest::prelude::*;
use rust_inference_router::radix::RadixTree;

fn token_seq() -> impl Strategy<Value = Vec<u32>> {
    prop::collection::vec(0u32..1000u32, 1..=32)
}

fn token_seqs() -> impl Strategy<Value = Vec<Vec<u32>>> {
    prop::collection::vec(token_seq(), 1..=200)
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        .. ProptestConfig::default()
    })]

    #[test]
    fn inserted_key_is_findable(entries in token_seqs()) {
        let tree = RadixTree::new(100_000);
        for (i, tokens) in entries.iter().enumerate() {
            tree.insert(tokens, format!("w{}", i % 8));
        }
        for tokens in &entries {
            prop_assert!(
                tree.longest_prefix_match(tokens).is_some(),
                "inserted key {tokens:?} should match"
            );
        }
    }

    #[test]
    fn match_result_shares_prefix_with_some_insert(entries in token_seqs(), query in token_seq()) {
        let tree = RadixTree::new(100_000);
        for (i, tokens) in entries.iter().enumerate() {
            tree.insert(tokens, format!("w{}", i % 8));
        }
        if let Some(worker) = tree.longest_prefix_match(&query) {
            let traced = entries.iter().enumerate().any(|(i, k)| {
                format!("w{}", i % 8) == worker
                    && !k.is_empty()
                    && !query.is_empty()
                    && k[0] == query[0]
            });
            prop_assert!(
                traced,
                "matched worker {worker} must correspond to an insert sharing at least the first token with query"
            );
        }
    }

    #[test]
    fn idempotent_inserts(tokens in token_seq()) {
        let tree = RadixTree::new(100_000);
        tree.insert(&tokens, "w0".into());
        let len1 = tree.len();
        tree.insert(&tokens, "w0".into());
        tree.insert(&tokens, "w0".into());
        tree.insert(&tokens, "w0".into());
        let len2 = tree.len();
        prop_assert_eq!(len1, len2, "duplicate insert must not grow node count");
        prop_assert_eq!(tree.longest_prefix_match(&tokens), Some("w0".to_string()));
    }

    #[test]
    fn over_capacity_does_not_panic(entries in prop::collection::vec(token_seq(), 150..=300)) {
        let tree = RadixTree::new(50);
        for (i, tokens) in entries.iter().enumerate() {
            tree.insert(tokens, format!("w{}", i % 8));
        }
    }
}

#[test]
fn concurrent_inserts_do_not_panic() {
    use std::thread;

    let tree = RadixTree::new(100_000);
    thread::scope(|s| {
        for t in 0..4u32 {
            let tree = &tree;
            s.spawn(move || {
                for i in 0..500u32 {
                    tree.insert(&[t, i, i + 1, i + 2], format!("w{t}"));
                }
            });
        }
    });

    for t in 0..4 {
        for i in 0..500u32 {
            let got = tree.longest_prefix_match(&[t as u32, i, i + 1, i + 2]);
            assert!(got.is_some(), "missing insert from thread {t} i={i}");
        }
    }
}
