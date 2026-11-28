//! Unit and end-to-end binary tests for `egui-plot-cli` (`eplot`).

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use egui_plot_cli::data::{MatrixGrid, TableData};
use egui_plot_cli::expr::Expr;

static SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "egui_plot_cli_test_{tag}_{}_{n}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn eplot_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_eplot"))
}

fn assert_valid_png(path: &PathBuf) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("missing PNG {}: {e}", path.display()));
    assert!(
        bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "invalid PNG signature at {}",
        path.display()
    );
    assert!(bytes.len() > 1_000, "unexpectedly tiny PNG ({} bytes)", bytes.len());
}

fn assert_valid_svg(path: &PathBuf) {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("missing SVG {}: {e}", path.display()));
    assert!(text.contains("<svg "), "missing <svg> root");
    assert!(
        text.contains("<path ") || text.contains("<polyline ") || text.contains("<line "),
        "SVG contains no geometry primitives"
    );
}

#[test]
fn expr_parser_evaluates_1d_and_2d_math() {
    let e1 = Expr::parse("2^3^2 + sinc(0)").expect("parse 1d");
    assert!((e1.eval_1d(0.0) - 513.0).abs() < 1e-9);

    let e2 = Expr::parse("cos(r) * exp(-0.2 * r)").expect("parse 2d");
    assert!(e2.uses_var("r"));
    let val = e2.eval_2d(3.0, 4.0);
    let expected = 5.0_f64.cos() * (-1.0_f64).exp();
    assert!((val - expected).abs() < 1e-12);

    assert!(Expr::parse("sin(x").is_err());
    assert!(Expr::parse("unknown_var + 1").is_err());
}

#[test]
fn table_and_matrix_loaders_parse_headers_comments_and_nan() {
    let tbl = TableData::from_str(
        "# comment\ntime, val_a, val_b\n0.0, 1.5, NA\n0.5, 2.5, 4.0\n",
        None,
        None,
    )
    .expect("parse csv");
    assert_eq!(tbl.headers, vec!["time", "val_a", "val_b"]);
    assert_eq!(tbl.resolve_col("val_b").unwrap(), 2);
    let b = tbl.numeric_col(2).unwrap();
    assert!(b[0].is_nan());
    assert_eq!(b[1], 4.0);

    let dir = temp_test_dir("matrix");
    let mat_path = dir.join("grid.csv");
    fs::write(&mat_path, "yx,-1,0,1\n-2,1,2,3\n2,4,5,6\n").unwrap();
    let grid = MatrixGrid::from_path_or_stdin(mat_path.to_str().unwrap(), None).expect("matrix");
    assert_eq!(grid.cols, 3);
    assert_eq!(grid.rows, 2);
    assert_eq!(grid.x, vec![-1.0, 0.0, 1.0]);
    assert_eq!(grid.y, vec![-2.0, 2.0]);
    assert_eq!(grid.z, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_renders_expr_2d_and_3d() {
    let dir = temp_test_dir("expr");
    let out_2d = dir.join("waves.png");
    let st = Command::new(eplot_bin())
        .args([
            "expr",
            "sin(x)",
            "cos(x)*exp(-0.1*x)",
            "--xlim",
            "0:15",
            "--title",
            "Wave Expr",
            "-o",
            out_2d.to_str().unwrap(),
        ])
        .status()
        .expect("run eplot expr 2d");
    assert!(st.success());
    assert_valid_png(&out_2d);

    let out_3d = dir.join("surf.png");
    let st = Command::new(eplot_bin())
        .args([
            "expr",
            "cos(sqrt(x^2+y^2))*exp(-0.2*sqrt(x^2+y^2))",
            "--3d",
            "--shading",
            "surfc",
            "--wireframe",
            "-o",
            out_3d.to_str().unwrap(),
        ])
        .status()
        .expect("run eplot expr 3d");
    assert!(st.success());
    assert_valid_png(&out_3d);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_renders_tabular_subcommands_and_stdin() {
    let dir = temp_test_dir("tabular");

    // 1. Line SVG
    let line_csv = dir.join("line.csv");
    let mut csv = String::from("time,a,b\n");
    for i in 0..40 {
        let t = i as f64 * 0.25;
        csv.push_str(&format!("{t},{},{}\n", t.sin(), 0.7 * t.cos()));
    }
    fs::write(&line_csv, &csv).unwrap();
    let line_svg = dir.join("line.svg");
    assert!(
        Command::new(eplot_bin())
            .args([
                "line",
                line_csv.to_str().unwrap(),
                "-x",
                "time",
                "-y",
                "a,b",
                "--theme",
                "dark-ide",
                "-o",
                line_svg.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_svg(&line_svg);

    // 2. Scatter + regression PNG
    let scatter_csv = dir.join("scatter.csv");
    let mut sc = String::from("x,y,z\n");
    for i in 0..60 {
        let x = i as f64 * 0.2;
        let y = 1.4 * x + 0.5 * (x * 1.7).sin();
        sc.push_str(&format!("{x},{y},{}\n", x * x));
    }
    fs::write(&scatter_csv, sc).unwrap();
    let scatter_png = dir.join("scatter.png");
    assert!(
        Command::new(eplot_bin())
            .args([
                "scatter",
                scatter_csv.to_str().unwrap(),
                "-x",
                "x",
                "-y",
                "y",
                "-c",
                "z",
                "--reg",
                "1",
                "-o",
                scatter_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&scatter_png);

    // 3. Histogram + KDE + rug PNG
    let hist_csv = dir.join("hist.csv");
    let mut hc = String::from("val\n");
    for i in 0..200 {
        let v = ((i as f64 * 0.13).sin() + (i as f64 * 0.37).cos()) * 1.5;
        hc.push_str(&format!("{v}\n"));
    }
    fs::write(&hist_csv, hc).unwrap();
    let hist_png = dir.join("hist.png");
    assert!(
        Command::new(eplot_bin())
            .args([
                "hist",
                hist_csv.to_str().unwrap(),
                "-y",
                "val",
                "--kde",
                "--rug",
                "-o",
                hist_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&hist_png);

    // 4. Categorical box + bar + matrix heatmap + contour
    let cat_csv = dir.join("cat.csv");
    fs::write(
        &cat_csv,
        "grp,score\nA,1.1\nA,1.4\nA,1.9\nB,2.2\nB,2.7\nB,3.1\nC,1.8\nC,2.4\n",
    )
    .unwrap();
    let box_png = dir.join("box.png");
    assert!(
        Command::new(eplot_bin())
            .args([
                "box",
                cat_csv.to_str().unwrap(),
                "-x",
                "grp",
                "-y",
                "score",
                "-o",
                box_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&box_png);

    let bar_csv = dir.join("bar.csv");
    fs::write(&bar_csv, "cat,q1,q2\nNorth,12,18\nSouth,19,14\nWest,9,21\n").unwrap();
    let bar_png = dir.join("bar.png");
    assert!(
        Command::new(eplot_bin())
            .args([
                "bar",
                bar_csv.to_str().unwrap(),
                "-x",
                "cat",
                "-y",
                "q1,q2",
                "--stacked",
                "-o",
                bar_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&bar_png);

    let mat_csv = dir.join("mat.csv");
    let mut mat = String::new();
    for r in 0..8 {
        let row: Vec<String> = (0..8)
            .map(|c| format!("{:.3}", ((r as f64 * 0.5).sin() + (c as f64 * 0.4).cos())))
            .collect();
        mat.push_str(&row.join(","));
        mat.push('\n');
    }
    fs::write(&mat_csv, mat).unwrap();
    let heat_png = dir.join("heat.png");
    let contour_png = dir.join("contour.png");
    assert!(
        Command::new(eplot_bin())
            .args([
                "heatmap",
                mat_csv.to_str().unwrap(),
                "--annot",
                "-o",
                heat_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(eplot_bin())
            .args([
                "contour",
                mat_csv.to_str().unwrap(),
                "--levels",
                "8",
                "-o",
                contour_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&heat_png);
    assert_valid_png(&contour_png);

    // 5. Pipe CSV via stdin
    let stdin_png = dir.join("stdin.png");
    let mut child = Command::new(eplot_bin())
        .args(["line", "-", "-o", stdin_png.to_str().unwrap()])
        .stdin(Stdio::piped())
        .spawn()
        .expect("spawn eplot stdin");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(csv.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
    assert_valid_png(&stdin_png);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_renders_toml_subplots_script_and_emit_spec_roundtrip() {
    let dir = temp_test_dir("spec_script");
    let sample_csv = dir.join("samples.csv");
    fs::write(
        &sample_csv,
        "x,y\n0.0,0.1\n1.0,1.2\n2.0,1.9\n3.0,3.1\n4.0,3.8\n",
    )
    .unwrap();

    let toml_path = dir.join("multi.toml");
    fs::write(
        &toml_path,
        r#"
title = "Two-Panel Layout"
theme = "seaborn-whitegrid"
width = 900.0
height = 460.0

[layout]
rows = 1
cols = 2

[[panels]]
dimension = "2d"
title = "Analytic"
xlabel = "x"
ylabel = "y"

[[panels.series]]
kind = "line"
expr = "sin(x) * exp(-0.1 * x)"
xlim = [0.0, 12.0]

[[panels]]
dimension = "2d"
title = "Observed"
xlabel = "x"
ylabel = "y"

[[panels.series]]
kind = "scatter"
file = "samples.csv"
x_col = "x"
y_col = "y"
reg_degree = 1
"#,
    )
    .unwrap();

    let sub_png = dir.join("subplots.png");
    assert!(
        Command::new(eplot_bin())
            .args([
                "spec",
                toml_path.to_str().unwrap(),
                "-o",
                sub_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&sub_png);

    // One-liner `-e` script
    let script_png = dir.join("scripted.png");
    let cmd_str = format!(
        "set title 'Scripted'; set theme classic-matlab; plot 'sin(x)' xlim=-6:6; save \"{}\"",
        script_png.display()
    );
    assert!(
        Command::new(eplot_bin())
            .args(["-e", &cmd_str])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&script_png);

    // `--emit-spec` -> `spec` roundtrip
    let emitted_toml = dir.join("emitted.toml");
    assert!(
        Command::new(eplot_bin())
            .args([
                "expr",
                "cos(x)",
                "--xlim",
                "-4:4",
                "--emit-spec",
                emitted_toml.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let roundtrip_png = dir.join("roundtrip.png");
    assert!(
        Command::new(eplot_bin())
            .args([
                "spec",
                emitted_toml.to_str().unwrap(),
                "-o",
                roundtrip_png.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_valid_png(&roundtrip_png);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_serve_persistent_process_csv_and_binary_f64() {
    let dir = temp_test_dir("serve");
    let mut child = Command::new(eplot_bin())
        .arg("serve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn eplot serve");

    let mut child_in = child.stdin.take().expect("stdin");
    let mut child_out = BufReader::new(child.stdout.take().expect("stdout"));

    let mut read_reply = || -> String {
        let mut line = String::new();
        let n = child_out.read_line(&mut line).expect("read reply");
        assert!(n > 0, "unexpected EOF from eplot serve");
        line.trim_end_matches(['\r', '\n']).to_owned()
    };

    writeln!(child_in, "ping").unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK pong");

    // 1. Stream 64x2 (x, y) little-endian f64 dataset and render line PNG.
    writeln!(child_in, "load-bin wave 64 2").unwrap();
    let mut bytes = Vec::with_capacity(64 * 2 * 8);
    for i in 0..64 {
        let x = i as f64 * 0.2;
        let y = x.sin();
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.extend_from_slice(&y.to_le_bytes());
    }
    child_in.write_all(&bytes).unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK");

    let wave_png = dir.join("serve_wave.png");
    writeln!(
        child_in,
        "set title 'Serve Binary Line'; plot @wave; save \"{}\"",
        wave_png.display()
    )
    .unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK");
    assert_valid_png(&wave_png);

    // 2. Stream 8x8 matrix dataset and render heatmap + 3D surface without restarting process.
    writeln!(child_in, "load-bin grid 8 8").unwrap();
    let mut grid_bytes = Vec::with_capacity(64 * 8);
    for r in 0..8 {
        for c in 0..8 {
            let x = -2.0 + 4.0 * (c as f64 / 7.0);
            let y = -2.0 + 4.0 * (r as f64 / 7.0);
            let z = (x * x + y * y).sqrt().cos();
            grid_bytes.extend_from_slice(&z.to_le_bytes());
        }
    }
    child_in.write_all(&grid_bytes).unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK");

    let hm_png = dir.join("serve_heatmap.png");
    let surf_png = dir.join("serve_surface.png");
    writeln!(
        child_in,
        "reset; set colormap viridis; heatmap @grid annot; save \"{}\"",
        hm_png.display()
    )
    .unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK");

    writeln!(
        child_in,
        "reset; set colormap plasma; surface @grid xlim=-2:2 ylim=-2:2 surfc; save \"{}\"",
        surf_png.display()
    )
    .unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK");

    assert_valid_png(&hm_png);
    assert_valid_png(&surf_png);

    // 3. Invalid command yields ERR without killing the persistent server process.
    writeln!(child_in, "nonexistent_cmd 123").unwrap();
    child_in.flush().unwrap();
    assert!(read_reply().starts_with("ERR "));

    writeln!(child_in, "ping").unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK pong");

    writeln!(child_in, "quit").unwrap();
    child_in.flush().unwrap();
    assert_eq!(read_reply(), "OK");

    assert!(child.wait().unwrap().success());
    let _ = fs::remove_dir_all(&dir);
}
