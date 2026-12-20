//! Entrypoint for the unified native `visk` binary (macOS menu bar app + CLI + MCP server).

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("visk=info,codictate=info,warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();

    let cli = codictate_app::Cli::parse();
    codictate_app::run_cli(cli)
}
