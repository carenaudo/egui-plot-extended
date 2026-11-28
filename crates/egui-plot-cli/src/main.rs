//! Standalone `eplot` binary entrypoint.

#![forbid(unsafe_code)]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(err) = egui_plot_cli::cli::run_cli(&args) {
        eprintln!("eplot error: {err}");
        std::process::exit(1);
    }
}
