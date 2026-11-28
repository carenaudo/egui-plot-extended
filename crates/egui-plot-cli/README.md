# `egui-plot-cli` (`eplot`)

Standalone command-line and interactive GUI plotting tool built on [`egui_plot_ext`](../../README.md).

It renders headless `.svg` / `.png` outputs without an X11/Wayland/GPU server, or opens an interactive desktop preview window when built with the default `gui` feature.

---

## Building

From the workspace root:

```sh
# Full build with interactive eframe window + headless PNG/SVG export
cargo build --release -p egui-plot-cli

# Headless CLI-only build (no GUI / OpenGL dependencies)
cargo build --release -p egui-plot-cli --no-default-features

# Optional experimental wgpu GPU 3D backend
cargo build --release -p egui-plot-cli --features wgpu
```

The executable is named `eplot`.

---

## Input Modes

### 1. Math Expressions (`expr`)

Plot 1D curves, 2D contours (`f(x, y)`), or 3D surfaces (`--3d`):

```sh
# Multiple 1D curves
eplot expr "sin(x)" "cos(x) * exp(-0.1 * x)" --xlim 0:15 --title "Damped Waves" -o waves.png

# 2D contour plot
eplot expr "sin(x) * cos(y)" --xlim -3.14:3.14 --ylim -3.14:3.14 --colormap rdbu -o contour.svg

# 3D surface with floor contours
eplot expr "cos(sqrt(x^2 + y^2)) * exp(-0.2 * sqrt(x^2 + y^2))" --3d --shading surfc --wireframe -o surf.png
```

Supported functions: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `ln`, `log10`, `log2`, `sqrt`, `cbrt`, `abs`, `floor`, `ceil`, `round`, `sign`, `sinc`, `min`, `max`, `hypot`, `clamp`, `pow`, constants `pi`, `tau`, `e`, and right-associative `^`.

### 2. Tabular Data Subcommands (`csv`, `tsv`, whitespace, or `-` for `stdin`)

```sh
# Line / step / area chart from CSV or stdin
eplot line data.csv -x time -y signal_a,signal_b --theme dark-ide -o trace.png
cat trace.tsv | eplot line - -x 0 -y 1 -o pipe.svg

# Scatter with colormap column and OLS/polynomial regression fit
eplot scatter data.csv -x x -y y -c energy --reg 1 --colormap plasma -o scatter.png

# Histogram with Gaussian KDE and rug ticks
eplot hist samples.csv -y value --kde --rug -o dist.png

# Categorical summaries & bars
eplot box measurements.csv -x group -y score -o box.png
eplot violin measurements.csv -x group -y score -o violin.png
eplot bar categories.csv -x label -y q1,q2 --stacked -o bar.png

# 2D grids & 3D matrices (numeric grids or X/Y coordinate headers)
eplot heatmap matrix.csv --annot --colormap inferno -o heat.png
eplot contour matrix.csv --levels 12 --clabel -o contour.png
eplot surface matrix.csv --shading surfc -o surf.png
```

### 3. Declarative Figure Specs (`spec` — TOML / JSON)

Any CLI invocation can emit a reusable TOML or JSON specification via `--emit-spec <file.toml|file.json>`, and `eplot spec` renders single panels or multi-panel `Subplots` grids combining inline arrays, formulas, and CSV files:

```toml
title = "Signal Overview"
theme = "publication-light"
width = 960.0
height = 500.0
dpi = 1.5

[layout]
rows = 1
cols = 2

[[panels]]
dimension = "2d"
title = "Analytic Response"
xlabel = "t (s)"
ylabel = "y"

[[panels.series]]
kind = "line"
expr = "exp(-0.15 * x) * sin(3 * x)"
xlim = [0.0, 20.0]

[[panels]]
dimension = "2d"
title = "Measured Samples"
xlabel = "x"
ylabel = "y"

[[panels.series]]
kind = "scatter"
file = "samples.csv"
x_col = "x"
y_col = "y"
reg_degree = 1
```

Render with:

```sh
eplot spec figure.toml -o overview.png
```

### 4. Stateful Script (`-e`, `script`) & Interactive REPL (`repl`)

```sh
eplot -e "set title 'Damped'; set theme classic-matlab; plot 'sin(x)*exp(-0.1*x)' xlim=0:15; save damped.png"
eplot script session.eplot
eplot repl
```

### 5. Open Persistent Server Mode (`serve [--gui]`)

Keep one `eplot` process running over `stdin`/`stdout` with prompt-free `OK` / `ERR <message>` handshakes and optional raw little-endian `f64` binary transfers (`load-bin`):

```text
> ping
< OK pong
> load-bin wave 1000 2
> [1000 * 2 * 8 raw little-endian f64 bytes]
< OK
> set title "Streaming"; plot @wave; save "out.png"
< OK
> quit
< OK
```

Pass `--gui` (`eplot serve --gui`) to keep an interactive `eframe` window open that updates live whenever commands arrive over `stdin`.

### 6. Interactive Preview Window (`--show`)

Pass `--show` with any command (or omit `-o`) when built with `gui` enabled to open an interactive `eframe` window supporting pan/zoom, 3D drag-orbit, theme switching, and PNG/SVG saving.
