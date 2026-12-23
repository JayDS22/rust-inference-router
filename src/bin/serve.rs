//! `serve` binary: stands up the OpenAI-compatible HTTP router in front of a
//! pool declared in `pool.toml`. Separate from the Phase 1 gRPC `main.rs` so
//! both surfaces can coexist.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use tracing::info;
use tracing_subscriber::EnvFilter;

use rust_inference_router::pool::Pool;
use rust_inference_router::router::{Router, Strategy};
use rust_inference_router::server::{build_app, AppState};

#[derive(Parser, Debug)]
#[command(name = "serve", version)]
struct Cli {
    /// HTTP bind address, e.g. 0.0.0.0:3000
    #[arg(long, default_value = "0.0.0.0:3000")]
    bind: SocketAddr,

    /// Pool file (TOML). Each [[worker]] block contributes to the pool.
    #[arg(long, default_value = "pool.toml")]
    pool: PathBuf,

    /// Routing policy. One of: prefix_aware (default), round_robin,
    /// least_loaded, consistent_hash. Set this to run the ShareGPT replay
    /// against different baselines on the same worker pool without
    /// recompiling.
    #[arg(long, default_value = "prefix_aware")]
    policy: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let pool = Arc::new(Pool::from_toml_path(&cli.pool).context("load pool.toml")?);
    info!(workers = pool.len(), "pool loaded");

    let strategy = Strategy::parse(&cli.policy).context("--policy")?;

    let router = Arc::new(Router::new());
    pool.apply_to_router(&router).context("register workers")?;

    let state = AppState::with_strategy(Arc::clone(&router), Arc::clone(&pool), strategy)?;
    let app = build_app(state);

    info!(bind = %cli.bind, policy = strategy.as_str(), "router listening (OpenAI-compatible HTTP)");
    let listener = tokio::net::TcpListener::bind(cli.bind)
        .await
        .context("bind")?;
    axum::serve(listener, app).await.context("serve")?;
    Ok(())
}
