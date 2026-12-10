use clara::application::lifecycle::ApplicationRuntime;
use clara::configuration::AppConfig;
use clara::persistence::PersonaStateRepository;
use clara::ui::ClaraDesktopApp;
use std::path::PathBuf;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("clara=info")),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();
    let health_check_only = args.iter().any(|a| a == "--health-check");
    let config_path = args
        .windows(2)
        .find(|w| w[0] == "--config")
        .map(|w| PathBuf::from(&w[1]));

    let config = match config_path {
        Some(p) => AppConfig::load_or_create(&p)?,
        None => {
            let default_cfg = AppConfig::default();
            let path = default_cfg.config_file_path();
            AppConfig::load_or_create(&path)?
        }
    };

    let tokio_rt = Arc::new(tokio::runtime::Runtime::new()?);
    let runtime = Arc::new(tokio_rt.block_on(async {
        let rt = ApplicationRuntime::initialize(config).await?;
        let _ = rt.startup_recover().await?;
        let _ = rt.ensure_default_personas_if_empty()?;
        Ok::<ApplicationRuntime, anyhow::Error>(rt)
    })?);

    if health_check_only {
        let personas = runtime.repo.list_personas()?;
        let first_pid = personas.first().map(|p| p.id);
        let report = tokio_rt.block_on(runtime.run_diagnostics(first_pid));
        println!("{}", serde_json::to_string_pretty(&report)?);
        tokio_rt.block_on(runtime.graceful_shutdown());
        return Ok(());
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1320.0, 860.0])
            .with_min_inner_size([960.0, 640.0]),
        ..Default::default()
    };

    let rt_ui = Arc::clone(&runtime);
    let tokio_ui = Arc::clone(&tokio_rt);
    eframe::run_native(
        "Clara — Stateful Multi-Persona AI Companion",
        native_options,
        Box::new(move |cc| Ok(Box::new(ClaraDesktopApp::new(cc, tokio_ui, rt_ui)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe failed: {e}"))?;

    Ok(())
}
