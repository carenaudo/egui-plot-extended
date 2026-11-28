//! Stateful script, `-e` one-liner, interactive REPL, and persistent `serve` command engine.

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;

use crate::data::{MatrixGrid, TableData};
use crate::expr::{eval_grid_2d, eval_range_1d};
use crate::render::save_figure;
use crate::spec::{
    FigureSpec, PanelSpec, Plot2dSpec, Plot3dSpec, SeriesSpec, Surface3dData,
};

/// Result returned when executing a script line or block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScriptOutcome {
    /// Continue processing further commands.
    Continue,
    /// Open interactive window (`show` command).
    Show,
    /// Exit loop (`quit` / `exit`).
    Quit,
}

/// In-memory row-major `f64` table/matrix uploaded via `load-bin` or `load-bin-file`.
#[derive(Clone, Debug)]
pub struct BinaryDataset {
    /// Number of rows (`rows >= 1`).
    pub rows: usize,
    /// Number of columns (`cols >= 1`).
    pub cols: usize,
    /// Tight row-major `rows * cols` `f64` payload.
    pub data: Vec<f64>,
}

impl BinaryDataset {
    /// Extracts column `col` across all rows.
    pub fn col_vec(&self, col: usize) -> Result<Vec<f64>, String> {
        if col >= self.cols {
            return Err(format!(
                "dataset column {col} out of range (dataset has {} columns)",
                self.cols
            ));
        }
        Ok((0..self.rows)
            .map(|r| self.data[r * self.cols + col])
            .collect())
    }

    /// Returns `(xs, ys, z, cols)` treating the dataset as a `rows x cols` 2D grid.
    #[must_use]
    pub fn to_matrix_axes(
        &self,
        xlim: Option<[f64; 2]>,
        ylim: Option<[f64; 2]>,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, usize) {
        let xs = match xlim {
            Some([x0, x1]) if self.cols >= 2 => (0..self.cols)
                .map(|c| x0 + (x1 - x0) * (c as f64 / (self.cols - 1) as f64))
                .collect(),
            _ => (0..self.cols).map(|c| c as f64).collect(),
        };
        let ys = match ylim {
            Some([y0, y1]) if self.rows >= 2 => (0..self.rows)
                .map(|r| y0 + (y1 - y0) * (r as f64 / (self.rows - 1) as f64))
                .collect(),
            _ => (0..self.rows).map(|r| r as f64).collect(),
        };
        (xs, ys, self.data.clone(), self.cols)
    }
}

/// Stateful plotting session supporting scripts, REPL, and persistent `eplot serve` IPC.
#[derive(Clone, Debug)]
pub struct ScriptSession {
    /// Current accumulated figure specification.
    pub spec: FigureSpec,
    datasets: HashMap<String, BinaryDataset>,
    mode_3d: bool,
    colormap: String,
    shading: String,
    wireframe: bool,
    yaw: f64,
    pitch: f64,
    zoom: f64,
    xlim: [f64; 2],
    ylim: [f64; 2],
    grid_size: usize,
    samples: usize,
    panel_title: Option<String>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    zlabel: Option<String>,
    log_x: bool,
    log_y: bool,
    legend: bool,
    explicit_xlim: bool,
    explicit_ylim: bool,
}

impl Default for ScriptSession {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptSession {
    /// Creates a blank script session with publication defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            spec: FigureSpec::default(),
            datasets: HashMap::new(),
            mode_3d: false,
            colormap: "plasma".to_owned(),
            shading: "lit".to_owned(),
            wireframe: false,
            yaw: -0.67,
            pitch: 0.50,
            zoom: 1.0,
            xlim: [-10.0, 10.0],
            ylim: [-3.0, 3.0],
            grid_size: 64,
            samples: 500,
            panel_title: None,
            xlabel: None,
            ylabel: None,
            zlabel: None,
            log_x: false,
            log_y: false,
            legend: true,
            explicit_xlim: false,
            explicit_ylim: false,
        }
    }

    /// Inserts or replaces a named in-memory numeric dataset (`@name`).
    pub fn insert_dataset(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    ) -> Result<(), String> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| "dataset dimensions overflow".to_owned())?;
        if rows == 0 || cols == 0 || data.len() != expected {
            return Err(format!(
                "invalid binary dataset shape {rows}x{cols} for {} elements",
                data.len()
            ));
        }
        self.datasets
            .insert(name.into(), BinaryDataset { rows, cols, data });
        Ok(())
    }

    /// Executes a script file line-by-line cleanly reporting line numbers on error.
    pub fn run_file(&mut self, path: &Path) -> Result<ScriptOutcome, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed reading script {}: {e}", path.display()))?;
        self.eval_block(&text)
    }

    /// Evaluates newline- or semicolon-separated script statements.
    pub fn eval_block(&mut self, script: &str) -> Result<ScriptOutcome, String> {
        for (line_no, raw_line) in script.lines().enumerate() {
            let clean = strip_comment(raw_line).trim();
            if clean.is_empty() {
                continue;
            }
            for stmt in split_statements(clean) {
                let stmt = stmt.trim();
                if stmt.is_empty() {
                    continue;
                }
                match self.eval_line(stmt) {
                    Ok(ScriptOutcome::Continue) => {}
                    Ok(other) => return Ok(other),
                    Err(e) => {
                        return Err(format!("script line {}: {e}", line_no + 1));
                    }
                }
            }
        }
        Ok(ScriptOutcome::Continue)
    }

    /// Runs a persistent, prompt-free IPC server loop reading commands from `reader` and writing
    /// `OK` / `ERR <message>` responses to `writer`.
    ///
    /// Also handles inline little-endian `f64` transfers via:
    /// `load-bin <name> <rows> <cols>\n<raw rows*cols*8 LE bytes>`
    pub fn run_serve<R: BufRead, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
        mut on_update: impl FnMut(&FigureSpec),
    ) -> Result<(), String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("serve read error: {e}"))?;
            if n == 0 {
                break;
            }
            let trimmed = strip_comment(line.trim_end_matches(['\r', '\n'])).trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Some(rest) = strip_command_prefix(trimmed, "load-bin") {
                match self.handle_load_bin_stream(rest, reader) {
                    Ok(()) => {
                        writeln!(writer, "OK").map_err(|e| format!("serve write error: {e}"))?;
                    }
                    Err(e) => {
                        let clean_err = e.replace(['\r', '\n'], " ");
                        writeln!(writer, "ERR {clean_err}")
                            .map_err(|we| format!("serve write error: {we}"))?;
                        if clean_err.starts_with("fatal:") {
                            let _ = writer.flush();
                            return Err(clean_err);
                        }
                    }
                }
                writer.flush().map_err(|e| format!("serve flush error: {e}"))?;
                continue;
            }

            if trimmed.eq_ignore_ascii_case("ping") {
                writeln!(writer, "OK pong").map_err(|e| format!("serve write error: {e}"))?;
                writer.flush().map_err(|e| format!("serve flush error: {e}"))?;
                continue;
            }

            let mut step_err: Option<String> = None;
            let mut should_quit = false;
            for stmt in split_statements(trimmed) {
                let stmt = stmt.trim();
                if stmt.is_empty() {
                    continue;
                }
                match self.eval_line(stmt) {
                    Ok(ScriptOutcome::Continue | ScriptOutcome::Show) => {}
                    Ok(ScriptOutcome::Quit) => {
                        should_quit = true;
                        break;
                    }
                    Err(e) => {
                        step_err = Some(e);
                        break;
                    }
                }
            }

            if let Some(e) = step_err {
                let clean_err = e.replace(['\r', '\n'], " ");
                writeln!(writer, "ERR {clean_err}")
                    .map_err(|we| format!("serve write error: {we}"))?;
                writer.flush().map_err(|we| format!("serve flush error: {we}"))?;
                continue;
            }

            if should_quit {
                writeln!(writer, "OK").map_err(|e| format!("serve write error: {e}"))?;
                writer.flush().map_err(|e| format!("serve flush error: {e}"))?;
                break;
            }

            on_update(&self.spec);
            writeln!(writer, "OK").map_err(|e| format!("serve write error: {e}"))?;
            writer.flush().map_err(|e| format!("serve flush error: {e}"))?;
        }
        Ok(())
    }

    fn handle_load_bin_stream<R: BufRead>(
        &mut self,
        rest: &str,
        reader: &mut R,
    ) -> Result<(), String> {
        let tokens = tokenize_shell(rest)?;
        if tokens.len() != 3 {
            return Err("usage: load-bin <name> <rows> <cols>".to_owned());
        }
        let name = tokens[0].trim_start_matches('@');
        let rows: usize = tokens[1]
            .parse()
            .map_err(|_| format!("invalid rows count {:?}", tokens[1]))?;
        let cols: usize = tokens[2]
            .parse()
            .map_err(|_| format!("invalid cols count {:?}", tokens[2]))?;
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| "binary dataset size overflow".to_owned())?;
        let byte_len = elems
            .checked_mul(8)
            .ok_or_else(|| "binary byte size overflow".to_owned())?;
        if rows == 0 || cols == 0 || byte_len > 1024 * 1024 * 1024 {
            return Err(format!("invalid binary payload size {rows}x{cols} ({byte_len} bytes)"));
        }

        let mut raw = vec![0_u8; byte_len];
        reader
            .read_exact(&mut raw)
            .map_err(|e| format!("fatal: failed reading {byte_len} binary f64 bytes: {e}"))?;
        let data = bytes_to_f64_le(&raw)?;
        self.insert_dataset(name, rows, cols, data)
    }

    /// Evaluates a single command statement.
    pub fn eval_line(&mut self, line: &str) -> Result<ScriptOutcome, String> {
        let tokens = tokenize_shell(line)?;
        if tokens.is_empty() {
            return Ok(ScriptOutcome::Continue);
        }
        let cmd = tokens[0].to_ascii_lowercase();
        let args = &tokens[1..];
        match cmd.as_str() {
            "quit" | "exit" => Ok(ScriptOutcome::Quit),
            "help" | "?" => {
                println!("{}", script_help_text());
                Ok(ScriptOutcome::Continue)
            }
            "reset" | "clear" => {
                let clear_datasets = matches!(args.first().map(String::as_str), Some("all"));
                let preserved = if clear_datasets {
                    HashMap::new()
                } else {
                    std::mem::take(&mut self.datasets)
                };
                *self = Self::new();
                self.datasets = preserved;
                Ok(ScriptOutcome::Continue)
            }
            "clear-data" => {
                self.datasets.clear();
                Ok(ScriptOutcome::Continue)
            }
            "drop-data" => {
                let name = args
                    .first()
                    .ok_or_else(|| "usage: drop-data <name>".to_owned())?
                    .trim_start_matches('@');
                self.datasets.remove(name);
                Ok(ScriptOutcome::Continue)
            }
            "load-bin-file" => {
                self.handle_load_bin_file(args)?;
                Ok(ScriptOutcome::Continue)
            }
            "set" => {
                self.handle_set(args)?;
                Ok(ScriptOutcome::Continue)
            }
            "plot" | "line" => {
                self.handle_plot_line(args)?;
                Ok(ScriptOutcome::Continue)
            }
            "scatter" => {
                self.handle_scatter(args)?;
                Ok(ScriptOutcome::Continue)
            }
            "hist" | "histogram" => {
                self.handle_hist(args)?;
                Ok(ScriptOutcome::Continue)
            }
            "heatmap" => {
                self.handle_heatmap(args)?;
                Ok(ScriptOutcome::Continue)
            }
            "contour" | "contourf" => {
                self.handle_contour(args, cmd != "contourf")?;
                Ok(ScriptOutcome::Continue)
            }
            "surface" | "splot" => {
                self.handle_surface(args)?;
                Ok(ScriptOutcome::Continue)
            }
            "save" | "export" => {
                let path_str = args
                    .first()
                    .ok_or_else(|| "usage: save <path.png|path.svg>".to_owned())?;
                save_figure(&self.spec, Path::new(path_str))?;
                Ok(ScriptOutcome::Continue)
            }
            "dump-spec" | "spec" => {
                let fmt = args.first().map(|s| s.to_ascii_lowercase());
                let out = match fmt.as_deref() {
                    Some("json") => self.spec.to_json_string()?,
                    _ => self.spec.to_toml_string()?,
                };
                println!("{out}");
                Ok(ScriptOutcome::Continue)
            }
            "show" => Ok(ScriptOutcome::Show),
            other => Err(format!(
                "unknown script command {other:?} (type `help` for syntax)"
            )),
        }
    }

    /// Runs an interactive prompt loop reading commands from stdin.
    pub fn run_repl(&mut self) -> Result<Option<FigureSpec>, String> {
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let mut line = String::new();
        println!("eplot interactive REPL (type `help` for commands, `quit` to exit)");
        loop {
            print!("eplot> ");
            let _ = stdout.flush();
            line.clear();
            let n = stdin
                .lock()
                .read_line(&mut line)
                .map_err(|e| format!("REPL read error: {e}"))?;
            if n == 0 {
                break;
            }
            let trimmed = strip_comment(line.trim()).trim();
            if trimmed.is_empty() {
                continue;
            }
            for stmt in split_statements(trimmed) {
                let stmt = stmt.trim();
                if stmt.is_empty() {
                    continue;
                }
                match self.eval_line(stmt) {
                    Ok(ScriptOutcome::Continue) => {}
                    Ok(ScriptOutcome::Show) => return Ok(Some(self.spec.clone())),
                    Ok(ScriptOutcome::Quit) => return Ok(None),
                    Err(e) => eprintln!("error: {e}"),
                }
            }
        }
        Ok(None)
    }

    fn get_dataset(&self, src: &str) -> Result<&BinaryDataset, String> {
        let key = src.trim_start_matches('@');
        self.datasets
            .get(key)
            .ok_or_else(|| format!("unknown dataset @{key} (load with `load-bin` first)"))
    }

    fn handle_load_bin_file(&mut self, args: &[String]) -> Result<(), String> {
        if args.len() != 4 {
            return Err("usage: load-bin-file <name> <path> <rows> <cols>".to_owned());
        }
        let name = args[0].trim_start_matches('@');
        let path = Path::new(&args[1]);
        let rows: usize = args[2]
            .parse()
            .map_err(|_| format!("invalid rows count {:?}", args[2]))?;
        let cols: usize = args[3]
            .parse()
            .map_err(|_| format!("invalid cols count {:?}", args[3]))?;
        let raw = fs::read(path)
            .map_err(|e| format!("failed reading binary file {}: {e}", path.display()))?;
        let data = bytes_to_f64_le(&raw)?;
        self.insert_dataset(name, rows, cols, data)
    }

    fn ensure_2d_panel(&mut self) -> &mut Plot2dSpec {
        self.mode_3d = false;
        let has_2d = matches!(self.spec.panels.last(), Some(PanelSpec::Panel2D(_)));
        if !has_2d {
            self.spec.panels.clear();
            self.spec.panels.push(PanelSpec::Panel2D(Plot2dSpec {
                title: self.panel_title.clone(),
                xlabel: self.xlabel.clone(),
                ylabel: self.ylabel.clone(),
                xlim: self.explicit_xlim.then_some(self.xlim),
                ylim: self.explicit_ylim.then_some(self.ylim),
                log_x: self.log_x,
                log_y: self.log_y,
                legend: self.legend,
                grid: true,
                colorbar_title: None,
                series: Vec::new(),
            }));
        }
        match self.spec.panels.last_mut().expect("panel exists") {
            PanelSpec::Panel2D(p) => p,
            PanelSpec::Panel3D(_) => unreachable!(),
        }
    }

    fn ensure_3d_panel(&mut self) -> &mut Plot3dSpec {
        self.mode_3d = true;
        let has_3d = matches!(self.spec.panels.last(), Some(PanelSpec::Panel3D(_)));
        if !has_3d {
            self.spec.panels.clear();
            self.spec.panels.push(PanelSpec::Panel3D(Box::new(Plot3dSpec {
                title: self.panel_title.clone(),
                xlabel: self.xlabel.clone().unwrap_or_else(|| "X".to_owned()),
                ylabel: self.ylabel.clone().unwrap_or_else(|| "Y".to_owned()),
                zlabel: self.zlabel.clone().unwrap_or_else(|| "Z".to_owned()),
                colormap: self.colormap.clone(),
                shading: self.shading.clone(),
                wireframe_overlay: self.wireframe,
                yaw: self.yaw,
                pitch: self.pitch,
                zoom: self.zoom,
                perspective: false,
                use_wgpu: false,
                surface: None,
                scatter: None,
                line: None,
            })));
        }
        match self.spec.panels.last_mut().expect("3d panel exists") {
            PanelSpec::Panel3D(p) => p,
            PanelSpec::Panel2D(_) => unreachable!(),
        }
    }

    fn handle_set(&mut self, args: &[String]) -> Result<(), String> {
        let key = args
            .first()
            .ok_or_else(|| "usage: set <key> <value>".to_owned())?
            .to_ascii_lowercase();
        let rest = &args[1..];
        let val = rest.join(" ");
        match key.as_str() {
            "title" => {
                self.panel_title = (!val.is_empty()).then_some(val.clone());
                self.spec.title = None;
                if let Some(p) = self.spec.panels.last_mut() {
                    match p {
                        PanelSpec::Panel2D(p2) => p2.title = self.panel_title.clone(),
                        PanelSpec::Panel3D(p3) => p3.title = self.panel_title.clone(),
                    }
                }
            }
            "xlabel" => {
                self.xlabel = Some(val.clone());
                if let Some(p) = self.spec.panels.last_mut() {
                    match p {
                        PanelSpec::Panel2D(p2) => p2.xlabel = Some(val),
                        PanelSpec::Panel3D(p3) => p3.xlabel = val,
                    }
                }
            }
            "ylabel" => {
                self.ylabel = Some(val.clone());
                if let Some(p) = self.spec.panels.last_mut() {
                    match p {
                        PanelSpec::Panel2D(p2) => p2.ylabel = Some(val),
                        PanelSpec::Panel3D(p3) => p3.ylabel = val,
                    }
                }
            }
            "zlabel" => {
                self.zlabel = Some(val.clone());
                if let Some(PanelSpec::Panel3D(p3)) = self.spec.panels.last_mut() {
                    p3.zlabel = val;
                }
            }
            "theme" => {
                if val.is_empty() {
                    return Err("usage: set theme <preset>".to_owned());
                }
                self.spec.theme = val;
            }
            "colormap" => {
                if val.is_empty() {
                    return Err("usage: set colormap <name>".to_owned());
                }
                self.colormap = val.clone();
                if let Some(PanelSpec::Panel3D(p3)) = self.spec.panels.last_mut() {
                    p3.colormap = val;
                }
            }
            "size" => {
                let (w, h) = parse_size_pair(rest.first().map(String::as_str).unwrap_or(""))?;
                self.spec.width = w;
                self.spec.height = h;
            }
            "dpi" => {
                let d: f32 = val
                    .parse()
                    .map_err(|_| format!("invalid dpi value {val:?}"))?;
                self.spec.dpi = d.clamp(0.5, 6.0);
            }
            "xlim" => {
                let lim = parse_range_pair(rest.first().map(String::as_str).unwrap_or(""))?;
                self.xlim = lim;
                self.explicit_xlim = true;
                if let Some(PanelSpec::Panel2D(p2)) = self.spec.panels.last_mut() {
                    p2.xlim = Some(lim);
                }
            }
            "ylim" => {
                let lim = parse_range_pair(rest.first().map(String::as_str).unwrap_or(""))?;
                self.ylim = lim;
                self.explicit_ylim = true;
                if let Some(PanelSpec::Panel2D(p2)) = self.spec.panels.last_mut() {
                    p2.ylim = Some(lim);
                }
            }
            "samples" => {
                self.samples = val
                    .parse()
                    .map_err(|_| format!("invalid sample count {val:?}"))?;
            }
            "gridsize" | "grid_size" => {
                self.grid_size = val
                    .parse()
                    .map_err(|_| format!("invalid grid size {val:?}"))?;
            }
            "logx" => {
                self.log_x = parse_bool(&val)?;
                if let Some(PanelSpec::Panel2D(p2)) = self.spec.panels.last_mut() {
                    p2.log_x = self.log_x;
                }
            }
            "logy" => {
                self.log_y = parse_bool(&val)?;
                if let Some(PanelSpec::Panel2D(p2)) = self.spec.panels.last_mut() {
                    p2.log_y = self.log_y;
                }
            }
            "legend" => {
                self.legend = parse_bool(&val)?;
                if let Some(PanelSpec::Panel2D(p2)) = self.spec.panels.last_mut() {
                    p2.legend = self.legend;
                }
            }
            "shading" => {
                self.shading = val.clone();
                if let Some(PanelSpec::Panel3D(p3)) = self.spec.panels.last_mut() {
                    p3.shading = val;
                }
            }
            "wireframe" => {
                self.wireframe = parse_bool(&val)?;
                if let Some(PanelSpec::Panel3D(p3)) = self.spec.panels.last_mut() {
                    p3.wireframe_overlay = self.wireframe;
                }
            }
            "camera" => {
                for item in rest {
                    if let Some((k, v)) = item.split_once('=') {
                        let fv: f64 = v
                            .parse()
                            .map_err(|_| format!("invalid camera number {v:?}"))?;
                        match k {
                            "yaw" => self.yaw = fv,
                            "pitch" => self.pitch = fv,
                            "zoom" => self.zoom = fv,
                            _ => return Err(format!("unknown camera attribute {k:?}")),
                        }
                    }
                }
                if let Some(PanelSpec::Panel3D(p3)) = self.spec.panels.last_mut() {
                    p3.yaw = self.yaw;
                    p3.pitch = self.pitch;
                    p3.zoom = self.zoom;
                }
            }
            other => return Err(format!("unknown `set` key {other:?}")),
        }
        Ok(())
    }

    fn handle_plot_line(&mut self, args: &[String]) -> Result<(), String> {
        let src = args.first().ok_or_else(|| {
            "usage: plot <expr|file|@name> [xlim=a:b] [x=col] [y=col] [step] [area]".to_owned()
        })?;
        let mut x_col = None;
        let mut y_col = None;
        let mut label = None;
        let mut xlim = self.xlim;
        let mut step = false;
        let mut area = false;
        let mut i = 1;
        while i < args.len() {
            let tok = &args[i];
            if tok == "xlim" && i + 1 < args.len() {
                xlim = parse_range_pair(&args[i + 1])?;
                i += 2;
                continue;
            }
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "x" => x_col = Some(v.to_owned()),
                    "y" => y_col = Some(v.to_owned()),
                    "label" => label = Some(v.to_owned()),
                    "xlim" => xlim = parse_range_pair(v)?,
                    _ => {}
                }
            } else if tok == "step" {
                step = true;
            } else if tok == "area" {
                area = true;
            }
            i += 1;
        }

        let series = if src.starts_with('@') {
            let ds = self.get_dataset(src)?;
            let yi = parse_col_index(
                y_col.as_deref().unwrap_or(if ds.cols > 1 { "1" } else { "0" }),
                ds.cols,
            )?;
            let y = ds.col_vec(yi)?;
            let x = if let Some(xc) = x_col.as_deref() {
                ds.col_vec(parse_col_index(xc, ds.cols)?)?
            } else if ds.cols >= 2 && yi != 0 {
                ds.col_vec(0)?
            } else {
                (0..ds.rows).map(|idx| idx as f64).collect()
            };
            SeriesSpec::Line {
                label: label.unwrap_or_else(|| src.trim_start_matches('@').to_owned()),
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
                fill_to_zero: area,
                markers: false,
            }
        } else if Path::new(src).exists() || src == "-" {
            let tbl = TableData::from_path_or_stdin(src, None, None)?;
            let yi = tbl.resolve_col(
                y_col
                    .as_deref()
                    .unwrap_or(if tbl.ncols() > 1 { "1" } else { "0" }),
            )?;
            let y = tbl.numeric_col(yi)?;
            let x = if let Some(xc) = x_col.as_deref() {
                tbl.numeric_col(tbl.resolve_col(xc)?)?
            } else if tbl.ncols() >= 2 && yi != 0 {
                tbl.numeric_col(0)?
            } else {
                (0..y.len()).map(|idx| idx as f64).collect()
            };
            SeriesSpec::Line {
                label: label.unwrap_or_else(|| tbl.headers[yi].clone()),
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
                fill_to_zero: area,
                markers: false,
            }
        } else {
            let (xs, ys) = eval_range_1d(src, xlim, self.samples)?;
            SeriesSpec::Line {
                label: label.unwrap_or_else(|| src.clone()),
                x: xs,
                y: ys,
                file: None,
                x_col: None,
                y_col: None,
                expr: None,
                samples: None,
                xlim: None,
                width: 2.0,
                step,
                fill_to_zero: area,
                markers: false,
            }
        };
        self.ensure_2d_panel().series.push(series);
        Ok(())
    }

    fn handle_scatter(&mut self, args: &[String]) -> Result<(), String> {
        let src = args.first().ok_or_else(|| {
            "usage: scatter <file|@name> [x=col] [y=col] [c=col] [reg=deg]".to_owned()
        })?;
        let mut x_col = None;
        let mut y_col = None;
        let mut c_col = None;
        let mut label = None;
        let mut reg_degree = None;
        for tok in &args[1..] {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "x" => x_col = Some(v.to_owned()),
                    "y" => y_col = Some(v.to_owned()),
                    "c" => c_col = Some(v.to_owned()),
                    "label" => label = Some(v.to_owned()),
                    "reg" => {
                        reg_degree = Some(
                            v.parse::<usize>()
                                .map_err(|_| format!("invalid reg degree {v:?}"))?,
                        );
                    }
                    _ => {}
                }
            }
        }

        let (x, y, color_values, resolved_label) = if src.starts_with('@') {
            let ds = self.get_dataset(src)?;
            let xi = parse_col_index(x_col.as_deref().unwrap_or("0"), ds.cols)?;
            let yi = parse_col_index(
                y_col.as_deref().unwrap_or(if ds.cols > 1 { "1" } else { "0" }),
                ds.cols,
            )?;
            let x = ds.col_vec(xi)?;
            let y = ds.col_vec(yi)?;
            let cv = match c_col.as_deref() {
                Some(cc) => Some(ds.col_vec(parse_col_index(cc, ds.cols)?)?),
                None => None,
            };
            (x, y, cv, src.trim_start_matches('@').to_owned())
        } else {
            let tbl = TableData::from_path_or_stdin(src, None, None)?;
            let xi = tbl.resolve_col(x_col.as_deref().unwrap_or("0"))?;
            let yi = tbl.resolve_col(y_col.as_deref().unwrap_or("1"))?;
            let x = tbl.numeric_col(xi)?;
            let y = tbl.numeric_col(yi)?;
            let cv = match c_col.as_deref() {
                Some(cc) => Some(tbl.numeric_col(tbl.resolve_col(cc)?)?),
                None => None,
            };
            (x, y, cv, tbl.headers[yi].clone())
        };

        let cm = self.colormap.clone();
        self.ensure_2d_panel().series.push(SeriesSpec::Scatter {
            label: label.unwrap_or(resolved_label),
            x,
            y,
            file: None,
            x_col: None,
            y_col: None,
            c_col: None,
            radius: 3.0,
            color_values,
            sizes: None,
            colormap: cm,
            density: false,
            reg_degree,
        });
        Ok(())
    }

    fn handle_hist(&mut self, args: &[String]) -> Result<(), String> {
        let src = args
            .first()
            .ok_or_else(|| "usage: hist <file|@name> [y=col] [bins=N] [kde] [rug]".to_owned())?;
        let mut col = None;
        let mut bins = None;
        let mut kde = false;
        let mut rug = false;
        for tok in &args[1..] {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "y" | "col" => col = Some(v.to_owned()),
                    "bins" => {
                        bins = Some(
                            v.parse::<usize>()
                                .map_err(|_| format!("invalid bins count {v:?}"))?,
                        );
                    }
                    _ => {}
                }
            } else if tok == "kde" {
                kde = true;
            } else if tok == "rug" {
                rug = true;
            }
        }
        let (values, lbl) = if src.starts_with('@') {
            let ds = self.get_dataset(src)?;
            let ci = parse_col_index(col.as_deref().unwrap_or("0"), ds.cols)?;
            (ds.col_vec(ci)?, src.trim_start_matches('@').to_owned())
        } else {
            let tbl = TableData::from_path_or_stdin(src, None, None)?;
            let ci = tbl.resolve_col(col.as_deref().unwrap_or("0"))?;
            (tbl.numeric_col(ci)?, tbl.headers[ci].clone())
        };
        self.ensure_2d_panel().series.push(SeriesSpec::Histogram {
            label: lbl,
            values,
            file: None,
            col: None,
            bins,
            norm: if kde { "density" } else { "count" }.to_owned(),
            kde,
            rug,
        });
        Ok(())
    }

    fn handle_heatmap(&mut self, args: &[String]) -> Result<(), String> {
        let src = args
            .first()
            .ok_or_else(|| "usage: heatmap <file|@name> [annot]".to_owned())?;
        let annot = args[1..].iter().any(|a| a == "annot");
        let (x, y, z, cols, lbl) = if src.starts_with('@') {
            let ds = self.get_dataset(src)?;
            let (xs, ys, zv, nc) = ds.to_matrix_axes(None, None);
            (xs, ys, zv, nc, src.trim_start_matches('@').to_owned())
        } else {
            let g = MatrixGrid::from_path_or_stdin(src, None)?;
            (g.x, g.y, g.z, g.cols, src.clone())
        };
        let cm = self.colormap.clone();
        self.ensure_2d_panel().series.push(SeriesSpec::Heatmap {
            label: lbl,
            file: None,
            x,
            y,
            z,
            cols,
            colormap: cm,
            annot,
        });
        Ok(())
    }

    fn handle_contour(&mut self, args: &[String], line_only: bool) -> Result<(), String> {
        let src = args.first().ok_or_else(|| {
            "usage: contour <expr|file|@name> [xlim=a:b] [ylim=c:d] [levels=N] [lines]".to_owned()
        })?;
        let mut opt_xlim = self.explicit_xlim.then_some(self.xlim);
        let mut opt_ylim = self.explicit_ylim.then_some(self.ylim);
        let mut levels = 12usize;
        let mut filled = !line_only;
        let mut clabel = false;
        for tok in &args[1..] {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "xlim" => opt_xlim = Some(parse_range_pair(v)?),
                    "ylim" => opt_ylim = Some(parse_range_pair(v)?),
                    "levels" => {
                        levels = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid levels {v:?}"))?;
                    }
                    _ => {}
                }
            } else if tok == "lines" {
                filled = false;
            } else if tok == "filled" {
                filled = true;
            } else if tok == "clabel" {
                clabel = true;
            }
        }
        let (x, y, z, cols, lbl) = if src.starts_with('@') {
            let ds = self.get_dataset(src)?;
            let (xs, ys, zv, nc) = ds.to_matrix_axes(opt_xlim, opt_ylim);
            (xs, ys, zv, nc, src.trim_start_matches('@').to_owned())
        } else if Path::new(src).exists() || src == "-" {
            let g = MatrixGrid::from_path_or_stdin(src, None)?;
            (g.x, g.y, g.z, g.cols, src.clone())
        } else {
            let xlim = opt_xlim.unwrap_or(self.ylim);
            let ylim = opt_ylim.unwrap_or(self.ylim);
            let n = self.grid_size;
            let (xs, ys, zv) = eval_grid_2d(src, xlim, ylim, n, n)?;
            (xs, ys, zv, n.max(2), src.clone())
        };
        let cm = self.colormap.clone();
        self.ensure_2d_panel().series.push(SeriesSpec::Contour {
            label: lbl,
            file: None,
            expr: None,
            xlim: None,
            ylim: None,
            grid_size: None,
            x,
            y,
            z,
            cols,
            levels,
            filled,
            clabel,
            colormap: cm,
        });
        Ok(())
    }

    fn handle_surface(&mut self, args: &[String]) -> Result<(), String> {
        let src = args.first().ok_or_else(|| {
            "usage: surface <expr|file|@name> [xlim=a:b] [ylim=c:d] [wireframe] [surfc]".to_owned()
        })?;
        let mut opt_xlim = self.explicit_xlim.then_some(self.xlim);
        let mut opt_ylim = self.explicit_ylim.then_some(self.ylim);
        let mut wireframe = self.wireframe;
        let mut shading = self.shading.clone();
        for tok in &args[1..] {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "xlim" => opt_xlim = Some(parse_range_pair(v)?),
                    "ylim" => opt_ylim = Some(parse_range_pair(v)?),
                    "shading" => shading = v.to_owned(),
                    _ => {}
                }
            } else if tok == "wireframe" {
                wireframe = true;
            } else if tok == "surfc" {
                shading = "surfc".to_owned();
            }
        }
        let (x, y, z, cols) = if src.starts_with('@') {
            let ds = self.get_dataset(src)?;
            ds.to_matrix_axes(opt_xlim, opt_ylim)
        } else if Path::new(src).exists() || src == "-" {
            let g = MatrixGrid::from_path_or_stdin(src, None)?;
            (g.x, g.y, g.z, g.cols)
        } else {
            let xlim = opt_xlim.unwrap_or(self.ylim);
            let ylim = opt_ylim.unwrap_or(self.ylim);
            let n = self.grid_size;
            let (xs, ys, zv) = eval_grid_2d(src, xlim, ylim, n, n)?;
            (xs, ys, zv, n.max(2))
        };
        let panel = self.ensure_3d_panel();
        panel.shading = shading;
        panel.wireframe_overlay = wireframe;
        panel.surface = Some(Surface3dData {
            x,
            y,
            z,
            cols,
            file: None,
            expr: None,
            xlim: None,
            ylim: None,
            grid_size: None,
        });
        Ok(())
    }
}

/// Parses `"min:max"` numeric interval strings.
pub fn parse_range_pair(s: &str) -> Result<[f64; 2], String> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| format!("expected min:max range (got {s:?})"))?;
    let lo: f64 = a
        .trim()
        .parse()
        .map_err(|_| format!("invalid lower bound {a:?}"))?;
    let hi: f64 = b
        .trim()
        .parse()
        .map_err(|_| format!("invalid upper bound {b:?}"))?;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(format!("invalid range {lo}:{hi} (expected finite min < max)"));
    }
    Ok([lo, hi])
}

/// Parses `"WIDTHxHEIGHT"` (or `"WIDTH,HEIGHT"`) image dimension strings.
pub fn parse_size_pair(s: &str) -> Result<(f32, f32), String> {
    let norm = s.trim().to_ascii_lowercase();
    let (a, b) = norm
        .split_once('x')
        .or_else(|| norm.split_once(','))
        .ok_or_else(|| format!("expected WIDTHxHEIGHT size (got {s:?})"))?;
    let w: f32 = a.trim().parse().map_err(|_| format!("invalid width {a:?}"))?;
    let h: f32 = b.trim().parse().map_err(|_| format!("invalid height {b:?}"))?;
    if w < 120.0 || h < 100.0 {
        return Err(format!("minimum canvas size is 120x100 (got {w}x{h})"));
    }
    Ok((w, h))
}

fn parse_col_index(sel: &str, ncols: usize) -> Result<usize, String> {
    let idx: usize = sel
        .trim()
        .parse()
        .map_err(|_| format!("binary dataset requires integer column index (got {sel:?})"))?;
    if idx >= ncols {
        return Err(format!(
            "column index {idx} out of range (dataset has {ncols} columns)"
        ));
    }
    Ok(idx)
}

fn bytes_to_f64_le(raw: &[u8]) -> Result<Vec<f64>, String> {
    if !raw.len().is_multiple_of(8) {
        return Err(format!(
            "binary payload length {} is not a multiple of 8 bytes",
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / 8);
    for &arr in raw.as_chunks::<8>().0 {
        out.push(f64::from_le_bytes(arr));
    }
    Ok(out)
}

fn strip_command_prefix<'a>(line: &'a str, cmd: &str) -> Option<&'a str> {
    if line.len() < cmd.len() {
        return None;
    }
    let head = &line[..cmd.len()];
    if !head.eq_ignore_ascii_case(cmd) {
        return None;
    }
    let tail = &line[cmd.len()..];
    if tail.is_empty() {
        Some("")
    } else if tail.starts_with(char::is_whitespace) {
        Some(tail.trim_start())
    } else {
        None
    }
}

fn parse_bool(s: &str) -> Result<bool, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(format!("expected boolean on/off/true/false, got {s:?}")),
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn split_statements(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            ';' if !in_single && !in_double => {
                out.push(&line[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(&line[start..]);
    out
}

fn tokenize_shell(line: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut has_token = false;
    for ch in line.chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
            has_token = true;
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
            has_token = true;
        } else if ch.is_ascii_whitespace() {
            if has_token {
                out.push(std::mem::take(&mut cur));
                has_token = false;
            }
        } else {
            cur.push(ch);
            has_token = true;
        }
    }
    if quote.is_some() {
        return Err("unterminated string quote in script command".to_owned());
    }
    if has_token {
        out.push(cur);
    }
    Ok(out)
}

fn script_help_text() -> &'static str {
    "Commands:\n  \
     set title|xlabel|ylabel|zlabel <text>\n  \
     set theme publication-light|classic-matlab|seaborn-darkgrid|seaborn-whitegrid|dark-ide\n  \
     set colormap viridis|plasma|inferno|magma|cividis|turbo|coolwarm|rdbu|grayscale\n  \
     set size <WxH> | set dpi <scale> | set xlim <a:b> | set ylim <a:b>\n  \
     set logx on|off | set logy on|off | set legend on|off\n  \
     set shading lit|flat|wireframe|surfc | set wireframe on|off | set camera yaw=-0.6 pitch=0.5\n  \
     load-bin <name> <rows> <cols> (serve mode: followed by rows*cols*8 little-endian f64 bytes)\n  \
     load-bin-file <name> <path> <rows> <cols> | drop-data <name> | clear-data\n  \
     plot <expr|file|@name> [xlim=a:b] [x=col] [y=col] [step] [area]\n  \
     scatter <file|@name> [x=col] [y=col] [c=col] [reg=deg]\n  \
     hist <file|@name> [y=col] [bins=N] [kde] [rug]\n  \
     heatmap <file|@name> [annot]\n  \
     contour <expr|file|@name> [xlim=a:b] [ylim=c:d] [levels=N] [lines] [clabel]\n  \
     surface <expr|file|@name> [xlim=a:b] [ylim=c:d] [wireframe] [surfc]\n  \
     save <path.png|path.svg> | dump-spec [toml|json] | ping | show | reset [all] | quit"
}
