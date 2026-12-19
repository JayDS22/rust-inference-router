//! Workload generator. Deterministic given seed. Pure CPU, no I/O.
//!
//! Four shapes, each returning `Vec<Vec<u32>>` of prompt token sequences:
//!   - Zipf { alpha }: pool index sampled Zipf(pool_size, alpha). Heavy-tail,
//!     a few prefixes dominate traffic. Realistic for popular-query workloads.
//!   - Uniform: pool index uniform. Worst case for prefix caches.
//!   - Chat { shared_prefix_tokens }: fixed system-prompt prefix plus
//!     per-request tail. Models system prompts shared across sessions.
//!   - Rag { chunks, chunks_per_request }: pool partitioned into chunks;
//!     each request concatenates N random chunks plus a unique query.
//!     Models RAG context stuffing.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Zipf};

#[derive(Debug, Clone, Copy)]
pub enum Workload {
    Zipf {
        alpha: f64,
    },
    Uniform,
    Chat {
        shared_prefix_tokens: usize,
    },
    Rag {
        chunks: usize,
        chunks_per_request: usize,
    },
}

impl Workload {
    pub fn parse(spec: &str) -> Result<Self, String> {
        if spec == "uniform" {
            return Ok(Workload::Uniform);
        }
        if spec == "chat" {
            return Ok(Workload::Chat {
                shared_prefix_tokens: 32,
            });
        }
        if spec == "rag" {
            return Ok(Workload::Rag {
                chunks: 10,
                chunks_per_request: 3,
            });
        }
        if let Some(rest) = spec.strip_prefix("zipf:") {
            let alpha: f64 = rest
                .parse()
                .map_err(|_| format!("zipf alpha must be a float, got {rest}"))?;
            if alpha <= 1.0 {
                return Err(format!(
                    "zipf alpha must be > 1.0 (rand_distr constraint), got {alpha}"
                ));
            }
            return Ok(Workload::Zipf { alpha });
        }
        Err(format!("unknown workload spec: {spec}"))
    }

    pub fn label(&self) -> String {
        match self {
            Workload::Zipf { alpha } => format!("zipf:{alpha}"),
            Workload::Uniform => "uniform".to_string(),
            Workload::Chat { .. } => "chat".to_string(),
            Workload::Rag { .. } => "rag".to_string(),
        }
    }
}

/// Build a prefix pool of `pool_size` distinct seed sequences, each of length
/// `prefix_len`. Tokens are drawn from a 32-bit vocab space.
fn build_pool(pool_size: usize, prefix_len: usize, rng: &mut StdRng) -> Vec<Vec<u32>> {
    (0..pool_size)
        .map(|_| (0..prefix_len).map(|_| rng.gen::<u32>()).collect())
        .collect()
}

pub fn generate_requests(
    workload: Workload,
    pool_size: usize,
    n_requests: usize,
    prefix_len: usize,
    seed: u64,
) -> Vec<Vec<u32>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let pool = build_pool(pool_size, prefix_len, &mut rng);

    match workload {
        Workload::Uniform => (0..n_requests)
            .map(|_| {
                let idx = rng.gen_range(0..pool_size);
                pool[idx].clone()
            })
            .collect(),

        Workload::Zipf { alpha } => {
            let dist = Zipf::new(pool_size as u64, alpha).expect("valid zipf params");
            (0..n_requests)
                .map(|_| {
                    let sample = dist.sample(&mut rng) as usize;
                    let idx = sample.saturating_sub(1).min(pool_size - 1);
                    pool[idx].clone()
                })
                .collect()
        }

        Workload::Chat {
            shared_prefix_tokens,
        } => {
            let shared: Vec<u32> = (0..shared_prefix_tokens)
                .map(|_| rng.gen::<u32>())
                .collect();
            let tail_dist = Zipf::new(pool_size as u64, 1.5).expect("valid zipf params");
            (0..n_requests)
                .map(|_| {
                    let sample = tail_dist.sample(&mut rng) as usize;
                    let idx = sample.saturating_sub(1).min(pool_size - 1);
                    let mut seq = shared.clone();
                    seq.extend_from_slice(&pool[idx]);
                    seq
                })
                .collect()
        }

        Workload::Rag {
            chunks,
            chunks_per_request,
        } => {
            let chunk_size = pool_size / chunks.max(1);
            (0..n_requests)
                .map(|_| {
                    let mut chunk_indices: Vec<usize> = (0..chunks).collect();
                    chunk_indices.shuffle(&mut rng);
                    let picks = chunk_indices.into_iter().take(chunks_per_request);
                    let mut seq: Vec<u32> = Vec::with_capacity(chunks_per_request * prefix_len);
                    for c in picks {
                        let start = c * chunk_size;
                        let end = (start + chunk_size).min(pool_size);
                        if start < end {
                            seq.extend_from_slice(&pool[start]);
                        }
                    }
                    seq.push(rng.gen::<u32>());
                    seq
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_zipf() {
        let w = Workload::parse("zipf:1.1").unwrap();
        matches!(w, Workload::Zipf { .. });
    }

    #[test]
    fn parse_uniform() {
        matches!(Workload::parse("uniform").unwrap(), Workload::Uniform);
    }

    #[test]
    fn parse_chat() {
        matches!(Workload::parse("chat").unwrap(), Workload::Chat { .. });
    }

    #[test]
    fn parse_rag() {
        matches!(Workload::parse("rag").unwrap(), Workload::Rag { .. });
    }

    #[test]
    fn parse_rejects_bad_zipf_alpha() {
        assert!(Workload::parse("zipf:0.5").is_err());
    }

    #[test]
    fn parse_rejects_unknown() {
        assert!(Workload::parse("gibberish").is_err());
    }

    #[test]
    fn deterministic_given_seed() {
        let a = generate_requests(Workload::Uniform, 50, 200, 16, 42);
        let b = generate_requests(Workload::Uniform, 50, 200, 16, 42);
        assert_eq!(a, b);
    }

    #[test]
    fn different_seed_different_output() {
        let a = generate_requests(Workload::Uniform, 50, 100, 16, 1);
        let b = generate_requests(Workload::Uniform, 50, 100, 16, 2);
        assert_ne!(a, b);
    }

    #[test]
    fn request_count_matches() {
        let r = generate_requests(Workload::Uniform, 50, 123, 16, 42);
        assert_eq!(r.len(), 123);
    }

    #[test]
    fn zipf_requests_length_equals_prefix_len() {
        let r = generate_requests(Workload::Zipf { alpha: 1.1 }, 50, 100, 16, 42);
        assert!(r.iter().all(|seq| seq.len() == 16));
    }

    #[test]
    fn chat_requests_carry_shared_prefix() {
        let r = generate_requests(
            Workload::Chat {
                shared_prefix_tokens: 8,
            },
            20,
            100,
            16,
            42,
        );
        let first_eight = &r[0][..8];
        assert!(r.iter().all(|seq| &seq[..8] == first_eight));
    }

    #[test]
    fn rag_requests_nonempty() {
        let r = generate_requests(
            Workload::Rag {
                chunks: 10,
                chunks_per_request: 3,
            },
            100,
            50,
            16,
            42,
        );
        assert!(r.iter().all(|seq| !seq.is_empty()));
    }
}
