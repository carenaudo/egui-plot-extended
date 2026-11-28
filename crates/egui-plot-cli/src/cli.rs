//! Command-line argument parsing and dispatch for the `eplot` binary.

use std::io::{self, BufReader, BufWriter};
use std::path::Path;

use crate::data::{MatrixGrid, TableData};
use crate::expr::{Expr, eval_grid_2d, eval_range_1d};
use crate::render::{parse_colormap, parse_shading, parse_theme, save_figure};
use crate::script::{ScriptOutcome, ScriptSession, parse_range_pair, parse_size_pair};
use crate::spec::{
    BarSeriesData, CategoryGroup, FigureSpec, PanelSpec, Plot2dSpec, Plot3dSpec, SeriesSpec,
    Surface3dData,
};

#[derive(Default)]
struct CommonOpts {
    output: Option<String>,
    show: bool,
    emit_spec: Option<String>,
    theme: String,
    width: f32,
    height: f32,
    dpi: f32,
    title: Option<String>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    zlabel: Option<String>,
    xlim: Option<[f64; 2]>,
    ylim: Option<[f64; 2]>,
    colormap: String,
    log_x: bool,
    log_y: bool,
    legend: bool,
    delimiter: Option<char>,
    no_header: bool,
}

impl CommonOpts {
    fn new() -> Self {
        Self {
            output: None,
            show: false,
            emit_spec: None,
            theme: "publication-light".to_owned(),
            width: 800.0,
            height: 500.0,
            dpi: 1.0,
            title: None,
            xlabel: None,
            ylabel: None,
            zlabel: None,
            xlim: None,
            ylim: None,
            colormap: "viridis".to_owned(),
            log_x: false,
            log_y: false,
            legend: true,
            delimiter: None,
            no_header: false,
        }
    }
}

/// Runs the CLI entrypoint over `args` (typically `std::env::args().skip(1)`).
pub fn run_cli(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("{}", main_help_text());
        return Ok(());
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("eplot {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if matches!(args[0].as_str(), "-e" | "--eval") {
        let script = args
            .get(1)
            .ok_or_else(|| "usage: eplot -e \"<commands>\"".to_owned())?;
        let mut session = ScriptSession::new();
        let outcome = session.eval_block(script)?;
        if matches!(outcome, ScriptOutcome::Show) {
            return open_gui_or_err(session.spec);
        }
        return Ok(());
    }

    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "repl" => {
            let mut session = ScriptSession::new();
            if let Some(spec) = session.run_repl()? {
                return open_gui_or_err(spec);
            }
            Ok(())
        }
        "serve" => handle_serve_cmd(rest),
        "script" => {
            let path = rest
                .first()
                .ok_or_else(|| "usage: eplot script <file.eplot>".to_owned())?;
            let mut session = ScriptSession::new();
            let outcome = session.run_file(Path::new(path))?;
            if matches!(outcome, ScriptOutcome::Show) {
                return open_gui_or_err(session.spec);
            }
            Ok(())
        }
        "spec" => handle_spec_cmd(rest),
        "expr" => handle_expr_cmd(rest),
        "line" => handle_line_cmd(rest),
        "scatter" => handle_scatter_cmd(rest),
        "hist" => handle_hist_cmd(rest),
        "box" | "violin" | "raincloud" => handle_categorical_cmd(sub, rest),
        "bar" => handle_bar_cmd(rest),
        "heatmap" => handle_heatmap_cmd(rest),
        "contour" => handle_contour_cmd(rest),
        "surface" => handle_surface_cmd(rest),
        other => Err(format!(
            "unknown subcommand {other:?}\nRun `eplot --help` for usage."
        )),
    }
}

fn parse_common_flag(
    flag: &str,
    next: Option<&String>,
    opts: &mut CommonOpts,
) -> Result<usize, String> {
    match flag {
        "-o" | "--output" => {
            opts.output = Some(next.ok_or("missing value for --output")?.clone());
            Ok(2)
        }
        "--show" => {
            opts.show = true;
            Ok(1)
        }
        "--emit-spec" => {
            opts.emit_spec = Some(next.ok_or("missing value for --emit-spec")?.clone());
            Ok(2)
        }
        "--theme" => {
            let val = next.ok_or("missing value for --theme")?.clone();
            parse_theme(&val)?;
            opts.theme = val;
            Ok(2)
        }
        "--size" => {
            let (w, h) = parse_size_pair(next.ok_or("missing value for --size")?)?;
            opts.width = w;
            opts.height = h;
            Ok(2)
        }
        "--dpi" => {
            let v: f32 = next
                .ok_or("missing value for --dpi")?
                .parse()
                .map_err(|_| "invalid --dpi value".to_owned())?;
            opts.dpi = v.clamp(0.5, 6.0);
            Ok(2)
        }
        "--title" => {
            opts.title = Some(next.ok_or("missing value for --title")?.clone());
            Ok(2)
        }
        "--xlabel" => {
            opts.xlabel = Some(next.ok_or("missing value for --xlabel")?.clone());
            Ok(2)
        }
        "--ylabel" => {
            opts.ylabel = Some(next.ok_or("missing value for --ylabel")?.clone());
            Ok(2)
        }
        "--zlabel" => {
            opts.zlabel = Some(next.ok_or("missing value for --zlabel")?.clone());
            Ok(2)
        }
        "--xlim" => {
            opts.xlim = Some(parse_range_pair(next.ok_or("missing value for --xlim")?)?);
            Ok(2)
        }
        "--ylim" => {
            opts.ylim = Some(parse_range_pair(next.ok_or("missing value for --ylim")?)?);
            Ok(2)
        }
        "--colormap" => {
            let val = next.ok_or("missing value for --colormap")?.clone();
            parse_colormap(&val)?;
            opts.colormap = val;
            Ok(2)
        }
        "--log-x" | "--logx" => {
            opts.log_x = true;
            Ok(1)
        }
        "--log-y" | "--logy" => {
            opts.log_y = true;
            Ok(1)
        }
        "--no-legend" => {
            opts.legend = false;
            Ok(1)
        }
        "--delimiter" | "-d" => {
            let raw = next.ok_or("missing value for --delimiter")?;
            let ch = match raw.as_str() {
                "tab" | "\\t" => '\t',
                "space" => ' ',
                s if s.chars().count() == 1 => s.chars().next().expect("1 char"),
                _ => return Err(format!("invalid delimiter {raw:?}")),
            };
            opts.delimiter = Some(ch);
            Ok(2)
        }
        "--no-header" => {
            opts.no_header = true;
            Ok(1)
        }
        _ => Ok(0),
    }
}

fn finalize_figure(spec: FigureSpec, opts: &CommonOpts) -> Result<(), String> {
    if let Some(target) = &opts.emit_spec {
        match target.to_ascii_lowercase().as_str() {
            "toml" => println!("{}", spec.to_toml_string()?),
            "json" => println!("{}", spec.to_json_string()?),
            _ => {
                let p = Path::new(target);
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let body = if ext == "json" {
                    spec.to_json_string()?
                } else {
                    spec.to_toml_string()?
                };
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(p, body)
                    .map_err(|e| format!("failed writing spec {}: {e}", p.display()))?;
            }
        }
    }

    if let Some(out_path) = &opts.output {
        save_figure(&spec, Path::new(out_path))?;
    }

    if opts.show || (opts.output.is_none() && opts.emit_spec.is_none()) {
        open_gui_or_err(spec)?;
    }

    Ok(())
}

fn make_2d_figure(opts: &CommonOpts, series: Vec<SeriesSpec>) -> FigureSpec {
    FigureSpec {
        title: None,
        theme: opts.theme.clone(),
        width: opts.width,
        height: opts.height,
        dpi: opts.dpi,
        layout: None,
        panels: vec![PanelSpec::Panel2D(Plot2dSpec {
            title: opts.title.clone(),
            xlabel: opts.xlabel.clone(),
            ylabel: opts.ylabel.clone(),
            xlim: opts.xlim,
            ylim: opts.ylim,
            log_x: opts.log_x,
            log_y: opts.log_y,
            legend: opts.legend,
            grid: true,
            colorbar_title: None,
            series,
        })],
    }
}

fn handle_spec_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut file: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let step = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step > 0 {
            i += step;
            continue;
        }
        if file.is_none() && !args[i].starts_with('-') {
            file = Some(args[i].clone());
            i += 1;
        } else {
            return Err(format!("unexpected argument {:?} in `eplot spec`", args[i]));
        }
    }
    let path = file.ok_or_else(|| "usage: eplot spec <figure.toml|figure.json> [-o out.png]".to_owned())?;
    let mut spec = FigureSpec::from_file(Path::new(&path))?;
    if opts.theme != "publication-light" {
        spec.theme = opts.theme.clone();
    }
    if opts.width != 800.0 || opts.height != 500.0 {
        spec.width = opts.width;
        spec.height = opts.height;
    }
    if opts.dpi != 1.0 {
        spec.dpi = opts.dpi;
    }
    if let Some(t) = &opts.title {
        spec.title = Some(t.clone());
    }
    finalize_figure(spec, &opts)
}

fn handle_expr_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut exprs = Vec::new();
    let mut samples = 500usize;
    let mut grid_size = 64usize;
    let mut is_3d = false;
    let mut contour_only = false;
    let mut shading = "lit".to_owned();
    let mut wireframe = false;
    let mut step = false;
    let mut fill = false;
    let mut i = 0;
    while i < args.len() {
        let consumed = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if consumed > 0 {
            i += consumed;
            continue;
        }
        match args[i].as_str() {
            "--samples" | "-n" => {
                samples = args
                    .get(i + 1)
                    .ok_or("missing --samples value")?
                    .parse()
                    .map_err(|_| "invalid --samples integer".to_owned())?;
                i += 2;
            }
            "--grid-size" => {
                grid_size = args
                    .get(i + 1)
                    .ok_or("missing --grid-size value")?
                    .parse()
                    .map_err(|_| "invalid --grid-size integer".to_owned())?;
                i += 2;
            }
            "--3d" | "--surface" => {
                is_3d = true;
                i += 1;
            }
            "--contour" => {
                contour_only = true;
                i += 1;
            }
            "--shading" => {
                shading = args.get(i + 1).ok_or("missing --shading value")?.clone();
                parse_shading(&shading)?;
                i += 2;
            }
            "--wireframe" => {
                wireframe = true;
                i += 1;
            }
            "--step" => {
                step = true;
                i += 1;
            }
            "--fill" => {
                fill = true;
                i += 1;
            }
            s if s.starts_with("--") => {
                return Err(format!("unknown flag {s:?} in `eplot expr`"));
            }
            other => {
                exprs.push(other.to_owned());
                i += 1;
            }
        }
    }

    if exprs.is_empty() {
        return Err("usage: eplot expr \"sin(x)\" [\"cos(x)\"] [--xlim -10:10] [--3d] [-o out.png]".to_owned());
    }

    let first_ast = Expr::parse(&exprs[0])?;
    let uses_2d = first_ast.uses_var("y") || first_ast.uses_var("r");
    if is_3d {
        let dx = opts.xlim.unwrap_or([-3.0, 3.0]);
        let dy = opts.ylim.unwrap_or([-3.0, 3.0]);
        let (x, y, z) = eval_grid_2d(&exprs[0], dx, dy, grid_size, grid_size)?;
        let spec = FigureSpec {
            title: None,
            theme: opts.theme.clone(),
            width: opts.width,
            height: opts.height,
            dpi: opts.dpi,
            layout: None,
            panels: vec![PanelSpec::Panel3D(Box::new(Plot3dSpec {
                title: opts.title.clone(),
                xlabel: opts.xlabel.clone().unwrap_or_else(|| "X".to_owned()),
                ylabel: opts.ylabel.clone().unwrap_or_else(|| "Y".to_owned()),
                zlabel: opts.zlabel.clone().unwrap_or_else(|| "Z".to_owned()),
                colormap: opts.colormap.clone(),
                shading,
                wireframe_overlay: wireframe,
                surface: Some(Surface3dData {
                    x,
                    y,
                    z,
                    cols: grid_size.max(2),
                    ..Default::default()
                }),
                ..Default::default()
            }))],
        };
        return finalize_figure(spec, &opts);
    }

    if (uses_2d || contour_only) && exprs.len() == 1 {
        let dx = opts.xlim.unwrap_or([-3.0, 3.0]);
        let dy = opts.ylim.unwrap_or([-3.0, 3.0]);
        let (x, y, z) = eval_grid_2d(&exprs[0], dx, dy, grid_size, grid_size)?;
        let spec = make_2d_figure(
            &opts,
            vec![SeriesSpec::Contour {
                label: exprs[0].clone(),
                file: None,
                expr: None,
                xlim: None,
                ylim: None,
                grid_size: None,
                x,
                y,
                z,
                cols: grid_size.max(2),
                levels: 12,
                filled: !contour_only,
                clabel: contour_only,
                colormap: opts.colormap.clone(),
            }],
        );
        return finalize_figure(spec, &opts);
    }

    let dx = opts.xlim.unwrap_or([-10.0, 10.0]);
    let mut series = Vec::with_capacity(exprs.len());
    for formula in exprs {
        let (x, y) = eval_range_1d(&formula, dx, samples)?;
        series.push(SeriesSpec::Line {
            label: formula,
            x,
            y,
            file: None,
            x_col: None,
            y_col: None,
            expr: None,
            samples: None,
            xlim: None,
            width: 2.0,
            step,
            fill_to_zero: fill,
            markers: false,
        });
    }
    let spec = make_2d_figure(&opts, series);
    finalize_figure(spec, &opts)
}

fn handle_line_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut input: Option<String> = None;
    let mut x_col: Option<String> = None;
    let mut y_cols: Vec<String> = Vec::new();
    let mut step = false;
    let mut fill = false;
    let mut markers = false;
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "-x" | "--x" => {
                x_col = Some(args.get(i + 1).ok_or("missing -x column")?.clone());
                i += 2;
            }
            "-y" | "--y" => {
                let raw = args.get(i + 1).ok_or("missing -y column(s)")?;
                y_cols.extend(raw.split(',').map(|s| s.trim().to_owned()));
                i += 2;
            }
            "--step" => {
                step = true;
                i += 1;
            }
            "--fill" => {
                fill = true;
                i += 1;
            }
            "--markers" => {
                markers = true;
                i += 1;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot line`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| "usage: eplot line <file|-> [-x col] [-y col1,col2] [-o out.png]".to_owned())?;
    let tbl = TableData::from_path_or_stdin(
        &path,
        opts.delimiter,
        opts.no_header.then_some(false),
    )?;
    let xi = match x_col {
        Some(ref xc) => Some(tbl.resolve_col(xc)?),
        None if tbl.ncols() >= 2 && y_cols.is_empty() => Some(0),
        None => None,
    };
    let x_vals = match xi {
        Some(idx) => tbl.numeric_col(idx)?,
        None => (0..tbl.rows.len()).map(|idx| idx as f64).collect(),
    };
    let target_cols: Vec<usize> = if !y_cols.is_empty() {
        y_cols
            .iter()
            .map(|c| tbl.resolve_col(c))
            .collect::<Result<Vec<_>, _>>()?
    } else if let Some(x_idx) = xi {
        (0..tbl.ncols()).filter(|&c| c != x_idx).collect()
    } else {
        (0..tbl.ncols()).collect()
    };
    if target_cols.is_empty() {
        return Err("no Y columns available to plot".to_owned());
    }
    if opts.xlabel.is_none()
        && let Some(x_idx) = xi
    {
        opts.xlabel = Some(tbl.headers[x_idx].clone());
    }
    let series = target_cols
        .into_iter()
        .map(|yi| {
            let y = tbl.numeric_col(yi)?;
            Ok(SeriesSpec::Line {
                label: tbl.headers[yi].clone(),
                x: x_vals.clone(),
                y,
                file: None,
                x_col: None,
                y_col: None,
                expr: None,
                samples: None,
                xlim: None,
                width: 2.0,
                step,
                fill_to_zero: fill,
                markers,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    finalize_figure(make_2d_figure(&opts, series), &opts)
}

fn handle_scatter_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut input: Option<String> = None;
    let mut x_col: Option<String> = None;
    let mut y_col: Option<String> = None;
    let mut c_col: Option<String> = None;
    let mut s_col: Option<String> = None;
    let mut density = false;
    let mut reg_degree: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "-x" | "--x" => {
                x_col = Some(args.get(i + 1).ok_or("missing -x column")?.clone());
                i += 2;
            }
            "-y" | "--y" => {
                y_col = Some(args.get(i + 1).ok_or("missing -y column")?.clone());
                i += 2;
            }
            "-c" | "--color" => {
                c_col = Some(args.get(i + 1).ok_or("missing -c column")?.clone());
                i += 2;
            }
            "-s" | "--size-col" => {
                s_col = Some(args.get(i + 1).ok_or("missing -s column")?.clone());
                i += 2;
            }
            "--density" => {
                density = true;
                i += 1;
            }
            "--reg" => {
                let d: usize = args
                    .get(i + 1)
                    .ok_or("missing --reg degree")?
                    .parse()
                    .map_err(|_| "invalid --reg integer".to_owned())?;
                reg_degree = Some(d);
                i += 2;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot scatter`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| "usage: eplot scatter <file|-> [-x col] [-y col] [-c col] [--reg 1] [-o out.png]".to_owned())?;
    let tbl = TableData::from_path_or_stdin(
        &path,
        opts.delimiter,
        opts.no_header.then_some(false),
    )?;
    let xi = tbl.resolve_col(x_col.as_deref().unwrap_or("0"))?;
    let yi = tbl.resolve_col(y_col.as_deref().unwrap_or(if tbl.ncols() > 1 { "1" } else { "0" }))?;
    let color_values = match c_col {
        Some(ref cc) => Some(tbl.numeric_col(tbl.resolve_col(cc)?)?),
        None => None,
    };
    let sizes = match s_col {
        Some(ref sc) => Some(tbl.numeric_col(tbl.resolve_col(sc)?)?),
        None => None,
    };
    if opts.xlabel.is_none() {
        opts.xlabel = Some(tbl.headers[xi].clone());
    }
    if opts.ylabel.is_none() {
        opts.ylabel = Some(tbl.headers[yi].clone());
    }
    let spec = make_2d_figure(
        &opts,
        vec![SeriesSpec::Scatter {
            label: tbl.headers[yi].clone(),
            x: tbl.numeric_col(xi)?,
            y: tbl.numeric_col(yi)?,
            file: None,
            x_col: None,
            y_col: None,
            c_col: None,
            radius: 3.5,
            color_values,
            sizes,
            colormap: opts.colormap.clone(),
            density,
            reg_degree,
        }],
    );
    finalize_figure(spec, &opts)
}

fn handle_hist_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut input: Option<String> = None;
    let mut col: Option<String> = None;
    let mut bins: Option<usize> = None;
    let mut kde = false;
    let mut rug = false;
    let mut norm = "count".to_owned();
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "-y" | "--col" => {
                col = Some(args.get(i + 1).ok_or("missing column")?.clone());
                i += 2;
            }
            "--bins" => {
                bins = Some(
                    args.get(i + 1)
                        .ok_or("missing --bins count")?
                        .parse()
                        .map_err(|_| "invalid --bins integer".to_owned())?,
                );
                i += 2;
            }
            "--kde" => {
                kde = true;
                i += 1;
            }
            "--rug" => {
                rug = true;
                i += 1;
            }
            "--norm" => {
                norm = args.get(i + 1).ok_or("missing --norm mode")?.clone();
                i += 2;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot hist`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| "usage: eplot hist <file|-> [-y col] [--bins N] [--kde] [--rug] [-o out.png]".to_owned())?;
    let tbl = TableData::from_path_or_stdin(
        &path,
        opts.delimiter,
        opts.no_header.then_some(false),
    )?;
    let ci = tbl.resolve_col(col.as_deref().unwrap_or("0"))?;
    if opts.xlabel.is_none() {
        opts.xlabel = Some(tbl.headers[ci].clone());
    }
    if opts.ylabel.is_none() {
        opts.ylabel = Some(if kde { "Density" } else { &norm }.to_owned());
    }
    let spec = make_2d_figure(
        &opts,
        vec![SeriesSpec::Histogram {
            label: tbl.headers[ci].clone(),
            values: tbl.numeric_col(ci)?,
            file: None,
            col: None,
            bins,
            norm,
            kde,
            rug,
        }],
    );
    finalize_figure(spec, &opts)
}

fn handle_categorical_cmd(kind: &str, args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut input: Option<String> = None;
    let mut group_col: Option<String> = None;
    let mut val_cols: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "-x" | "--group" => {
                group_col = Some(args.get(i + 1).ok_or("missing group column")?.clone());
                i += 2;
            }
            "-y" | "--y" => {
                let raw = args.get(i + 1).ok_or("missing -y column(s)")?;
                val_cols.extend(raw.split(',').map(|s| s.trim().to_owned()));
                i += 2;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot {kind}`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| format!("usage: eplot {kind} <file|-> [-x group_col] [-y val_col] [-o out.png]"))?;
    let tbl = TableData::from_path_or_stdin(
        &path,
        opts.delimiter,
        opts.no_header.then_some(false),
    )?;
    let groups: Vec<CategoryGroup> = if let Some(ref gc) = group_col {
        let gi = tbl.resolve_col(gc)?;
        let vi = tbl.resolve_col(val_cols.first().map(String::as_str).unwrap_or("1"))?;
        tbl.grouped_numeric(gi, vi)?
            .into_iter()
            .map(|(name, values)| CategoryGroup { name, values })
            .collect()
    } else if tbl.ncols() >= 2 && val_cols.is_empty() && !tbl.numeric_col(0).is_ok() {
        tbl.grouped_numeric(0, 1)?
            .into_iter()
            .map(|(name, values)| CategoryGroup { name, values })
            .collect()
    } else {
        let cols: Vec<usize> = if val_cols.is_empty() {
            (0..tbl.ncols()).collect()
        } else {
            val_cols
                .iter()
                .map(|c| tbl.resolve_col(c))
                .collect::<Result<Vec<_>, _>>()?
        };
        cols.into_iter()
            .map(|ci| {
                Ok(CategoryGroup {
                    name: tbl.headers[ci].clone(),
                    values: tbl.numeric_col(ci)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?
    };

    let series = match kind {
        "violin" => SeriesSpec::Violin {
            label: kind.to_owned(),
            groups,
        },
        "raincloud" => SeriesSpec::Raincloud {
            label: kind.to_owned(),
            groups,
        },
        _ => SeriesSpec::BoxPlot {
            label: "box".to_owned(),
            groups,
        },
    };
    finalize_figure(make_2d_figure(&opts, vec![series]), &opts)
}

fn handle_bar_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut input: Option<String> = None;
    let mut x_col: Option<String> = None;
    let mut y_cols: Vec<String> = Vec::new();
    let mut stacked = false;
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "-x" | "--x" => {
                x_col = Some(args.get(i + 1).ok_or("missing -x column")?.clone());
                i += 2;
            }
            "-y" | "--y" => {
                let raw = args.get(i + 1).ok_or("missing -y column(s)")?;
                y_cols.extend(raw.split(',').map(|s| s.trim().to_owned()));
                i += 2;
            }
            "--stacked" => {
                stacked = true;
                i += 1;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot bar`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| "usage: eplot bar <file|-> [-x cat_col] [-y val1,val2] [--stacked] [-o out.png]".to_owned())?;
    let tbl = TableData::from_path_or_stdin(
        &path,
        opts.delimiter,
        opts.no_header.then_some(false),
    )?;
    let xi = tbl.resolve_col(x_col.as_deref().unwrap_or("0"))?;
    let categories = tbl.string_col(xi);
    let cols: Vec<usize> = if y_cols.is_empty() {
        (0..tbl.ncols()).filter(|&c| c != xi).collect()
    } else {
        y_cols
            .iter()
            .map(|c| tbl.resolve_col(c))
            .collect::<Result<Vec<_>, _>>()?
    };
    let series = cols
        .into_iter()
        .map(|ci| {
            Ok(BarSeriesData {
                name: tbl.headers[ci].clone(),
                values: tbl.numeric_col(ci)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    finalize_figure(
        make_2d_figure(
            &opts,
            vec![SeriesSpec::Bar {
                categories,
                series,
                stacked,
            }],
        ),
        &opts,
    )
}

fn handle_heatmap_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut input: Option<String> = None;
    let mut annot = false;
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "--annot" => {
                annot = true;
                i += 1;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot heatmap`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| "usage: eplot heatmap <matrix.csv|-> [--annot] [-o out.png]".to_owned())?;
    let g = MatrixGrid::from_path_or_stdin(&path, opts.delimiter)?;
    let spec = make_2d_figure(
        &opts,
        vec![SeriesSpec::Heatmap {
            label: "heatmap".to_owned(),
            file: None,
            x: g.x,
            y: g.y,
            z: g.z,
            cols: g.cols,
            colormap: opts.colormap.clone(),
            annot,
        }],
    );
    finalize_figure(spec, &opts)
}

fn handle_contour_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts::new();
    let mut input: Option<String> = None;
    let mut levels = 12usize;
    let mut filled = true;
    let mut clabel = false;
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "--levels" => {
                levels = args
                    .get(i + 1)
                    .ok_or("missing --levels count")?
                    .parse()
                    .map_err(|_| "invalid --levels integer".to_owned())?;
                i += 2;
            }
            "--lines" => {
                filled = false;
                i += 1;
            }
            "--clabel" => {
                clabel = true;
                i += 1;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot contour`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| "usage: eplot contour <matrix.csv|-> [--levels N] [--lines] [--clabel] [-o out.png]".to_owned())?;
    let g = MatrixGrid::from_path_or_stdin(&path, opts.delimiter)?;
    let spec = make_2d_figure(
        &opts,
        vec![SeriesSpec::Contour {
            label: "contour".to_owned(),
            file: None,
            expr: None,
            xlim: None,
            ylim: None,
            grid_size: None,
            x: g.x,
            y: g.y,
            z: g.z,
            cols: g.cols,
            levels,
            filled,
            clabel,
            colormap: opts.colormap.clone(),
        }],
    );
    finalize_figure(spec, &opts)
}

fn handle_surface_cmd(args: &[String]) -> Result<(), String> {
    let mut opts = CommonOpts {
        colormap: "plasma".to_owned(),
        ..CommonOpts::new()
    };
    let mut input: Option<String> = None;
    let mut shading = "lit".to_owned();
    let mut wireframe = false;
    let mut perspective = false;
    let mut use_wgpu = false;
    let mut yaw = -0.67_f64;
    let mut pitch = 0.50_f64;
    let mut i = 0;
    while i < args.len() {
        let step_c = parse_common_flag(&args[i], args.get(i + 1), &mut opts)?;
        if step_c > 0 {
            i += step_c;
            continue;
        }
        match args[i].as_str() {
            "--shading" => {
                shading = args.get(i + 1).ok_or("missing --shading value")?.clone();
                parse_shading(&shading)?;
                i += 2;
            }
            "--wireframe" => {
                wireframe = true;
                i += 1;
            }
            "--perspective" => {
                perspective = true;
                i += 1;
            }
            "--wgpu" => {
                use_wgpu = true;
                i += 1;
            }
            "--yaw" => {
                yaw = args
                    .get(i + 1)
                    .ok_or("missing --yaw radians")?
                    .parse()
                    .map_err(|_| "invalid --yaw angle".to_owned())?;
                i += 2;
            }
            "--pitch" => {
                pitch = args
                    .get(i + 1)
                    .ok_or("missing --pitch radians")?
                    .parse()
                    .map_err(|_| "invalid --pitch angle".to_owned())?;
                i += 2;
            }
            s if s != "-" && s.starts_with('-') => {
                return Err(format!("unknown flag {s:?} in `eplot surface`"));
            }
            other => {
                input = Some(other.to_owned());
                i += 1;
            }
        }
    }
    let path = input.ok_or_else(|| "usage: eplot surface <matrix.csv|-> [--shading lit|flat|wireframe|surfc] [--wireframe] [-o out.png]".to_owned())?;
    let g = MatrixGrid::from_path_or_stdin(&path, opts.delimiter)?;
    let spec = FigureSpec {
        title: None,
        theme: opts.theme.clone(),
        width: opts.width,
        height: opts.height,
        dpi: opts.dpi,
        layout: None,
        panels: vec![PanelSpec::Panel3D(Box::new(Plot3dSpec {
            title: opts.title.clone(),
            xlabel: opts.xlabel.clone().unwrap_or_else(|| "X".to_owned()),
            ylabel: opts.ylabel.clone().unwrap_or_else(|| "Y".to_owned()),
            zlabel: opts.zlabel.clone().unwrap_or_else(|| "Z".to_owned()),
            colormap: opts.colormap.clone(),
            shading,
            wireframe_overlay: wireframe,
            yaw,
            pitch,
            zoom: 1.0,
            perspective,
            use_wgpu,
            surface: Some(Surface3dData {
                x: g.x,
                y: g.y,
                z: g.z,
                cols: g.cols,
                ..Default::default()
            }),
            ..Default::default()
        }))],
    };
    finalize_figure(spec, &opts)
}

fn handle_serve_cmd(args: &[String]) -> Result<(), String> {
    let mut gui = false;
    for arg in args {
        match arg.as_str() {
            "--gui" => gui = true,
            other => return Err(format!("unknown flag {other:?} in `eplot serve`")),
        }
    }
    if gui {
        #[cfg(feature = "gui")]
        {
            crate::gui::open_live_server_window()
        }
        #[cfg(not(feature = "gui"))]
        {
            Err("`eplot serve --gui` requires rebuilding `egui-plot-cli` with `--features gui`".to_owned())
        }
    } else {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = BufReader::new(stdin.lock());
        let mut writer = BufWriter::new(stdout.lock());
        let mut session = ScriptSession::new();
        session.run_serve(&mut reader, &mut writer, |_| {})
    }
}

fn open_gui_or_err(spec: FigureSpec) -> Result<(), String> {
    #[cfg(feature = "gui")]
    {
        crate::gui::open_interactive_window(spec)
    }
    #[cfg(not(feature = "gui"))]
    {
        let _ = spec;
        Err("GUI preview requires rebuilding `egui-plot-cli` with `--features gui` (pass `-o file.png` or `-o file.svg` for headless output)".to_owned())
    }
}

fn main_help_text() -> &'static str {
    "eplot — standalone CLI & GUI plotter powered by egui_plot_ext\n\n\
USAGE:\n  \
  eplot <subcommand> [options]\n  \
  eplot -e \"<script commands>\"\n\n\
SUBCOMMANDS:\n  \
  line <file|->          Line / step / filled-area chart from CSV/TSV/whitespace/stdin\n  \
  scatter <file|->       Scatter plot with optional color, size, density, and regression fit\n  \
  hist <file|->          Histogram with optional FFT KDE and rug plot\n  \
  box <file|->           Categorical box plot\n  \
  violin <file|->        Categorical violin plot\n  \
  raincloud <file|->     Categorical raincloud plot\n  \
  bar <file|->           Grouped or stacked categorical bar chart\n  \
  heatmap <matrix|->     2D matrix heatmap\n  \
  contour <matrix|->     Filled or line contours from 2D matrix\n  \
  surface <matrix|->     3D surface plot (`Plot3D`)\n  \
  expr <f(x)> [...]      Plot 1D curves, 2D contours f(x,y), or 3D surfaces (--3d)\n  \
  spec <file.toml|json>  Render single or multi-panel figures from a TOML/JSON spec\n  \
  script <file.eplot>    Run stateful `.eplot` script commands\n  \
  serve [--gui]          Open persistent IPC process reading stdin (`OK`/`ERR`, `load-bin`)\n  \
  repl                   Interactive command-line REPL session\n\n\
COMMON OPTIONS:\n  \
  -o, --output <path>    Export SVG or PNG headlessly (no window opened unless --show)\n  \
      --show             Open interactive GUI preview window (`gui` feature)\n  \
      --emit-spec <tgt>  Print `toml`/`json` or write reusable spec file\n  \
      --theme <preset>   publication-light | classic-matlab | seaborn-darkgrid | seaborn-whitegrid | dark-ide\n  \
      --colormap <name>  viridis | plasma | inferno | magma | cividis | turbo | coolwarm | rdbu | grayscale\n  \
      --size <WxH>       Canvas size in logical pixels (default 800x500)\n  \
      --dpi <scale>      PNG scale multiplier (default 1.0)\n  \
      --title <text>     Plot/figure title\n  \
      --xlabel/--ylabel/--zlabel <text>\n  \
      --xlim/--ylim <min:max>\n  \
      --log-x / --log-y / --no-legend / --no-header / -d <delim>\n"
}
