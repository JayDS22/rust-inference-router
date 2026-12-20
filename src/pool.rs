//! Worker pool declared in `pool.toml`. Loads worker specs, registers them
//! into the shared `Router`, and exposes per-worker metadata (max_batch,
//! kv_cache_gb) that the router core does not need to know about.
//!
//! The router already tracks per-worker KV-cache state (hot prefixes) via its
//! internal radix tree. This module adds the pool-shape layer: how many
//! workers, where they live, and what each worker's declared capacity is. The
//! core routing path in `Router::route` is unchanged; pool-aware policies
//! read these specs at HTTP boundary time, not on the hot path.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::router::{Router, WorkerId};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerSpec {
    pub id: WorkerId,
    pub url: String,
    #[serde(default = "default_max_batch")]
    pub max_batch: u32,
    #[serde(default)]
    pub kv_cache_gb: u32,
    #[serde(default)]
    pub model: Option<String>,
}

fn default_max_batch() -> u32 {
    32
}

#[derive(Debug, Clone, Deserialize)]
pub struct PoolFile {
    #[serde(default, rename = "worker")]
    pub workers: Vec<WorkerSpec>,
}

#[derive(Debug, Clone, Default)]
pub struct Pool {
    specs: Vec<WorkerSpec>,
    by_id: HashMap<WorkerId, WorkerSpec>,
}

impl Pool {
    pub fn from_toml_str(s: &str) -> Result<Self> {
        let file: PoolFile = toml::from_str(s).context("parse pool.toml")?;
        Self::from_specs(file.workers)
    }

    pub fn from_toml_path(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path)
            .with_context(|| format!("read pool file {}", path.display()))?;
        Self::from_toml_str(&s)
    }

    pub fn from_specs(specs: Vec<WorkerSpec>) -> Result<Self> {
        if specs.is_empty() {
            anyhow::bail!("pool has no workers; need at least one [[worker]]");
        }
        let mut by_id = HashMap::with_capacity(specs.len());
        for w in &specs {
            if w.id.trim().is_empty() {
                anyhow::bail!("worker id must be non-empty");
            }
            if w.url.trim().is_empty() {
                anyhow::bail!("worker {} url must be non-empty", w.id);
            }
            if by_id.insert(w.id.clone(), w.clone()).is_some() {
                anyhow::bail!("duplicate worker id: {}", w.id);
            }
        }
        Ok(Self { specs, by_id })
    }

    pub fn workers(&self) -> &[WorkerSpec] {
        &self.specs
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&WorkerSpec> {
        self.by_id.get(id)
    }

    pub fn models(&self) -> Vec<String> {
        let mut models: Vec<String> = self
            .specs
            .iter()
            .filter_map(|w| w.model.clone())
            .collect();
        models.sort();
        models.dedup();
        if models.is_empty() {
            models.push("default".to_string());
        }
        models
    }

    /// Register every worker into the router. Idempotent per id.
    pub fn apply_to_router(&self, router: &Arc<Router>) -> Result<()> {
        for w in &self.specs {
            router.register_worker(w.id.clone(), w.url.clone())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_worker() {
        let s = r#"
            [[worker]]
            id = "vllm-0"
            url = "http://localhost:8000"
            max_batch = 32
            kv_cache_gb = 40
        "#;
        let pool = Pool::from_toml_str(s).unwrap();
        assert_eq!(pool.len(), 1);
        let w = pool.get("vllm-0").unwrap();
        assert_eq!(w.url, "http://localhost:8000");
        assert_eq!(w.max_batch, 32);
        assert_eq!(w.kv_cache_gb, 40);
    }

    #[test]
    fn parses_multiple_workers() {
        let s = r#"
            [[worker]]
            id = "a"
            url = "http://1"

            [[worker]]
            id = "b"
            url = "http://2"
            max_batch = 64
        "#;
        let pool = Pool::from_toml_str(s).unwrap();
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.get("a").unwrap().max_batch, 32, "default applies");
        assert_eq!(pool.get("b").unwrap().max_batch, 64);
    }

    #[test]
    fn rejects_empty_pool() {
        assert!(Pool::from_toml_str("").is_err());
    }

    #[test]
    fn rejects_duplicate_ids() {
        let s = r#"
            [[worker]]
            id = "a"
            url = "http://1"

            [[worker]]
            id = "a"
            url = "http://2"
        "#;
        assert!(Pool::from_toml_str(s).is_err());
    }

    #[test]
    fn rejects_empty_url() {
        let s = r#"
            [[worker]]
            id = "a"
            url = ""
        "#;
        assert!(Pool::from_toml_str(s).is_err());
    }

    #[test]
    fn models_fallback_to_default() {
        let s = r#"
            [[worker]]
            id = "a"
            url = "http://1"
        "#;
        let pool = Pool::from_toml_str(s).unwrap();
        assert_eq!(pool.models(), vec!["default".to_string()]);
    }

    #[test]
    fn models_dedup_and_sort() {
        let s = r#"
            [[worker]]
            id = "a"
            url = "http://1"
            model = "llama-3-8b"

            [[worker]]
            id = "b"
            url = "http://2"
            model = "llama-3-8b"

            [[worker]]
            id = "c"
            url = "http://3"
            model = "mistral-7b"
        "#;
        let pool = Pool::from_toml_str(s).unwrap();
        assert_eq!(pool.models(), vec!["llama-3-8b", "mistral-7b"]);
    }

    #[test]
    fn apply_to_router_registers_all() {
        let s = r#"
            [[worker]]
            id = "a"
            url = "http://1"

            [[worker]]
            id = "b"
            url = "http://2"
        "#;
        let pool = Pool::from_toml_str(s).unwrap();
        let router = Arc::new(Router::new());
        pool.apply_to_router(&router).unwrap();
        assert_eq!(router.worker_count(), 2);
    }
}
