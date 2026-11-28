//! Library interface for the `egui-plot-cli` (`eplot`) standalone plotting tool.
//!
//! Unifies tabular file/stdin subcommands, math formula evaluation, stateful scripts/REPL,
//! declarative TOML/JSON figure specifications, headless SVG/PNG rendering, and an optional
//! interactive `eframe` preview window on top of [`egui_plot_ext`].

#![forbid(unsafe_code)]

pub mod cli;
pub mod data;
pub mod expr;
#[cfg(feature = "gui")]
pub mod gui;
pub mod render;
pub mod script;
pub mod spec;
