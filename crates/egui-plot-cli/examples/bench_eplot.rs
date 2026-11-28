//! Pure-Rust benchmark suite comparing one-shot `eplot` CLI invocations against an open
//! persistent `eplot serve` process (CSV and raw binary `f64` IPC) with no Python or Julia required.
//!
//! Run after building the release `eplot` binary:
//! ```sh
//! cargo build --release -p egui-plot-cli
//! cargo run --release -p egui-plot-cli --example bench_eplot -- --json benchmarks/out/cli_rust.json
//! ```

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

struct ServeClient {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
}

impl ServeClient {
    fn spawn(eplot: &Path) -> Self {
        let mut child = Command::new(eplot)
            .arg("serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("failed spawning {}: {e}", eplot.display()));
        let stdin = BufWriter::new(child.stdin.take().expect("stdin"));
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        let mut client = Self {
            child,
            stdin,
            stdout,
            line_buf: String::new(),
        };
        assert_eq!(client.cmd("ping"), "OK pong");
        client
    }

    fn cmd(&mut self, line: &str) -> String {
        writeln!(self.stdin, "{line}").expect("write serve cmd");
        self.stdin.flush().expect("flush serve cmd");
        self.read_reply()
    }

    fn load_bin(&mut self, name: &str, rows: usize, cols: usize, bytes: &[u8]) {
        assert_eq!(bytes.len(), rows * cols * 8);
        writeln!(self.stdin, "load-bin {name} {rows} {cols}").expect("write load-bin header");
        self.stdin.write_all(bytes).expect("write binary f64 payload");
        self.stdin.flush().expect("flush binary payload");
        let rep = self.read_reply();
        assert_eq!(rep, "OK", "load-bin {name} failed: {rep}");
    }

    fn read_reply(&mut self) -> String {
        self.line_buf.clear();
        let n = self.stdout.read_line(&mut self.line_buf).expect("read reply");
        assert!(n > 0, "eplot serve terminated unexpectedly");
        self.line_buf.trim_end_matches(['\r', '\n']).to_owned()
    }

    fn close(mut self) {
        let rep = self.cmd("quit");
        assert_eq!(rep, "OK");
        let status = self.child.wait().expect("wait eplot serve");
        assert!(status.success(), "eplot serve exited with {status}");
    }
}

struct WorkloadBench {
    id: &'static str,
    oneshot_csv_ms: f64,
    serve_csv_ms: f64,
    serve_bin_ms: f64,
    png_bytes: usize,
    iters: usize,
}

fn synthetic_normal(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next_u = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        out.push((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos());
    }
    out
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn measure_warm(mut f: impl FnMut()) -> (f64, usize) {
    // Untimed warmup
    f();
    let t0 = Instant::now();
    f();
    let probe_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let iters = if probe_ms > 2_000.0 {
        1
    } else if probe_ms > 500.0 {
        3
    } else {
        5
    };
    let mut samples = Vec::with_capacity(iters);
    samples.push(probe_ms);
    for _ in 1..iters {
        let t = Instant::now();
        f();
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    (median_ms(&mut samples), iters)
}

fn write_xy_csv(path: &Path, header: &str, xs: &[f64], ys: &[f64]) {
    let mut out = String::with_capacity(xs.len() * 24 + 16);
    out.push_str(header);
    out.push('\n');
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        out.push_str(&format!("{x:.8},{y:.8}\n"));
    }
    fs::write(path, out).expect("write xy csv");
}

fn write_1d_csv(path: &Path, header: &str, vals: &[f64]) {
    let mut out = String::with_capacity(vals.len() * 12 + 16);
    out.push_str(header);
    out.push('\n');
    for &v in vals {
        out.push_str(&format!("{v:.8}\n"));
    }
    fs::write(path, out).expect("write 1d csv");
}

fn write_matrix_csv(path: &Path, cols: usize, z: &[f64], xs: Option<&[f64]>, ys: Option<&[f64]>) {
    let rows = z.len() / cols;
    let mut out = String::with_capacity(z.len() * 11 + 256);
    if let (Some(xv), Some(yv)) = (xs, ys) {
        out.push_str("yx");
        for &x in xv {
            out.push_str(&format!(",{x:.6}"));
        }
        out.push('\n');
        for r in 0..rows {
            out.push_str(&format!("{:.6}", yv[r]));
            for c in 0..cols {
                out.push_str(&format!(",{:.6}", z[r * cols + c]));
            }
            out.push('\n');
        }
    } else {
        for r in 0..rows {
            for c in 0..cols {
                if c > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{:.6}", z[r * cols + c]));
            }
            out.push('\n');
        }
    }
    fs::write(path, out).expect("write matrix csv");
}

fn pack_xy_le(xs: &[f64], ys: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 16);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
    }
    out
}

fn pack_slice_le(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn run_oneshot(eplot: &Path, args: &[&str]) {
    let status = Command::new(eplot)
        .args(args)
        .status()
        .expect("spawn oneshot eplot");
    assert!(status.success(), "oneshot eplot failed: {args:?}");
}

fn main() {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf();
    let exe_name = if cfg!(windows) { "eplot.exe" } else { "eplot" };
    let mut eplot = workspace_root.join("target/release").join(exe_name);
    let mut json_path: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--eplot" => {
                if let Some(p) = args.next() {
                    eplot = PathBuf::from(p);
                }
            }
            "--json" => {
                if let Some(p) = args.next() {
                    json_path = Some(PathBuf::from(p));
                }
            }
            _ => {}
        }
    }

    assert!(
        eplot.is_file(),
        "release eplot binary not found at {}; build it first with `cargo build --release -p egui-plot-cli`",
        eplot.display()
    );
    let bin_bytes = fs::metadata(&eplot).map(|m| m.len()).unwrap_or(0);

    let work_dir = workspace_root.join("benchmarks/out/_cli_rust_tmp");
    let _ = fs::create_dir_all(&work_dir);
    let tmp_png = work_dir.join("_out.png");
    let tmp_png_s = tmp_png.to_string_lossy().into_owned();

    // Prepare datasets outside timed loops.
    let line_100k_x: Vec<f64> = (0..100_000).map(|i| i as f64 * 0.001).collect();
    let line_100k_y: Vec<f64> = line_100k_x
        .iter()
        .map(|&v| (v * 0.7).sin() + 0.35 * (v * 7.3).cos())
        .collect();
    let line_1m_x: Vec<f64> = (0..1_000_000).map(|i| i as f64 * 0.0001).collect();
    let line_1m_y: Vec<f64> = line_1m_x
        .iter()
        .map(|&v| (v * 0.5).sin() + 0.4 * (v * 6.1).cos())
        .collect();
    let sc_x = synthetic_normal(100_000, 0x1111_2222_3333_4444);
    let sc_y = synthetic_normal(100_000, 0x5555_6666_7777_8888);

    let hm_side = 256usize;
    let mut hm_z = Vec::with_capacity(hm_side * hm_side);
    for r in 0..hm_side {
        let yr = r as f64 / hm_side as f64;
        for c in 0..hm_side {
            let xc = c as f64 / hm_side as f64;
            hm_z.push((yr * 10.0).sin() * (xc * 10.0).cos());
        }
    }

    let cf_side = 128usize;
    let cf_axis: Vec<f64> = (0..cf_side)
        .map(|i| -3.0 + 6.0 * (i as f64 / (cf_side - 1) as f64))
        .collect();
    let mut cf_z = Vec::with_capacity(cf_side * cf_side);
    for &y in &cf_axis {
        for &x in &cf_axis {
            cf_z.push((x * 1.4).sin() * (y * 1.2).cos() + 0.12 * (x * x - y * y));
        }
    }

    let hist_vals = synthetic_normal(100_000, 0xDEAD_BEEF_1234_5678);

    let s_side = 80usize;
    let s_axis: Vec<f64> = (0..s_side)
        .map(|i| -3.0 + 6.0 * (i as f64 / (s_side - 1) as f64))
        .collect();
    let mut s_z = Vec::with_capacity(s_side * s_side);
    for &y in &s_axis {
        for &x in &s_axis {
            let r = x.hypot(y);
            s_z.push((r * 2.0).cos() * (-0.2 * r).exp());
        }
    }

    let mut client = ServeClient::spawn(&eplot);
    let mut results = Vec::new();

    // Helper closure to run all 3 modes (one-shot CSV, serve CSV, serve binary IPC) per workload.
    let mut run_case = |id: &'static str,
                        csv_path: PathBuf,
                        oneshot_args: Vec<String>,
                        serve_csv_cmd: String,
                        bin_dims: (usize, usize),
                        bin_pack: Vec<u8>,
                        serve_bin_cmd: String| {
        let arg_refs: Vec<&str> = oneshot_args.iter().map(String::as_str).collect();
        let (oneshot_csv_ms, iters) = measure_warm(|| {
            run_oneshot(&eplot, &arg_refs);
        });
        let png_bytes = fs::metadata(&tmp_png).map(|m| m.len() as usize).unwrap_or(0);

        let (serve_csv_ms, _) = measure_warm(|| {
            let rep = client.cmd(&serve_csv_cmd);
            assert_eq!(rep, "OK", "serve CSV cmd failed: {rep}");
        });

        let (rows, cols) = bin_dims;
        let (serve_bin_ms, _) = measure_warm(|| {
            client.load_bin("ds", rows, cols, &bin_pack);
            let rep = client.cmd(&serve_bin_cmd);
            assert_eq!(rep, "OK", "serve bin cmd failed: {rep}");
        });

        let _ = fs::remove_file(&csv_path);
        results.push(WorkloadBench {
            id,
            oneshot_csv_ms,
            serve_csv_ms,
            serve_bin_ms,
            png_bytes,
            iters,
        });
    };

    // 1. Line 100k
    {
        let csv = work_dir.join("line_100k.csv");
        write_xy_csv(&csv, "x,y", &line_100k_x, &line_100k_y);
        let cs = csv.to_string_lossy().into_owned();
        run_case(
            "line_100k",
            csv,
            vec!["line".into(), cs.clone(), "-x".into(), "x".into(), "-y".into(), "y".into(), "--title".into(), "Line 100k".into(), "--size".into(), "800x500".into(), "-o".into(), tmp_png_s.clone()],
            format!("reset; set size 800x500; set title 'Line 100k'; plot \"{cs}\" x=x y=y; save \"{tmp_png_s}\""),
            (100_000, 2),
            pack_xy_le(&line_100k_x, &line_100k_y),
            format!("reset; set size 800x500; set title 'Line 100k'; plot @ds; save \"{tmp_png_s}\""),
        );
    }

    // 2. Line 1M
    {
        let csv = work_dir.join("line_1m.csv");
        write_xy_csv(&csv, "x,y", &line_1m_x, &line_1m_y);
        let cs = csv.to_string_lossy().into_owned();
        run_case(
            "line_1m",
            csv,
            vec!["line".into(), cs.clone(), "-x".into(), "x".into(), "-y".into(), "y".into(), "--title".into(), "Line 1M".into(), "--size".into(), "800x500".into(), "-o".into(), tmp_png_s.clone()],
            format!("reset; set size 800x500; set title 'Line 1M'; plot \"{cs}\" x=x y=y; save \"{tmp_png_s}\""),
            (1_000_000, 2),
            pack_xy_le(&line_1m_x, &line_1m_y),
            format!("reset; set size 800x500; set title 'Line 1M'; plot @ds; save \"{tmp_png_s}\""),
        );
    }

    // 3. Scatter 100k
    {
        let csv = work_dir.join("scatter_100k.csv");
        write_xy_csv(&csv, "x,y", &sc_x, &sc_y);
        let cs = csv.to_string_lossy().into_owned();
        run_case(
            "scatter_100k",
            csv,
            vec!["scatter".into(), cs.clone(), "-x".into(), "x".into(), "-y".into(), "y".into(), "--xlim".into(), "-4:4".into(), "--ylim".into(), "-4:4".into(), "--title".into(), "Scatter 100k".into(), "--size".into(), "800x500".into(), "-o".into(), tmp_png_s.clone()],
            format!("reset; set size 800x500; set xlim -4:4; set ylim -4:4; set title 'Scatter 100k'; scatter \"{cs}\" x=x y=y; save \"{tmp_png_s}\""),
            (100_000, 2),
            pack_xy_le(&sc_x, &sc_y),
            format!("reset; set size 800x500; set xlim -4:4; set ylim -4:4; set title 'Scatter 100k'; scatter @ds; save \"{tmp_png_s}\""),
        );
    }

    // 4. Heatmap 256
    {
        let csv = work_dir.join("heatmap_256.csv");
        write_matrix_csv(&csv, hm_side, &hm_z, None, None);
        let cs = csv.to_string_lossy().into_owned();
        run_case(
            "heatmap_256",
            csv,
            vec!["heatmap".into(), cs.clone(), "--colormap".into(), "viridis".into(), "--title".into(), "Heatmap 256x256".into(), "--size".into(), "800x500".into(), "-o".into(), tmp_png_s.clone()],
            format!("reset; set size 800x500; set colormap viridis; set title 'Heatmap 256x256'; heatmap \"{cs}\"; save \"{tmp_png_s}\""),
            (hm_side, hm_side),
            pack_slice_le(&hm_z),
            format!("reset; set size 800x500; set colormap viridis; set title 'Heatmap 256x256'; heatmap @ds; save \"{tmp_png_s}\""),
        );
    }

    // 5. ContourF 128
    {
        let csv = work_dir.join("contourf_128.csv");
        write_matrix_csv(&csv, cf_side, &cf_z, Some(&cf_axis), Some(&cf_axis));
        let cs = csv.to_string_lossy().into_owned();
        run_case(
            "contourf_128",
            csv,
            vec!["contour".into(), cs.clone(), "--levels".into(), "12".into(), "--colormap".into(), "plasma".into(), "--title".into(), "ContourF 128x128".into(), "--size".into(), "800x500".into(), "-o".into(), tmp_png_s.clone()],
            format!("reset; set size 800x500; set colormap plasma; set title 'ContourF 128x128'; contourf \"{cs}\" levels=12; save \"{tmp_png_s}\""),
            (cf_side, cf_side),
            pack_slice_le(&cf_z),
            format!("reset; set size 800x500; set colormap plasma; set title 'ContourF 128x128'; contourf @ds xlim=-3:3 ylim=-3:3 levels=12; save \"{tmp_png_s}\""),
        );
    }

    // 6. Histogram + KDE 100k
    {
        let csv = work_dir.join("hist_kde_100k.csv");
        write_1d_csv(&csv, "val", &hist_vals);
        let cs = csv.to_string_lossy().into_owned();
        run_case(
            "hist_kde_100k",
            csv,
            vec!["hist".into(), cs.clone(), "-y".into(), "val".into(), "--bins".into(), "40".into(), "--kde".into(), "--title".into(), "Hist + KDE 100k".into(), "--size".into(), "800x500".into(), "-o".into(), tmp_png_s.clone()],
            format!("reset; set size 800x500; set title 'Hist + KDE 100k'; hist \"{cs}\" y=val bins=40 kde; save \"{tmp_png_s}\""),
            (100_000, 1),
            pack_slice_le(&hist_vals),
            format!("reset; set size 800x500; set title 'Hist + KDE 100k'; hist @ds bins=40 kde; save \"{tmp_png_s}\""),
        );
    }

    // 7. Surface 3D 80
    {
        let csv = work_dir.join("surface3d_80.csv");
        write_matrix_csv(&csv, s_side, &s_z, Some(&s_axis), Some(&s_axis));
        let cs = csv.to_string_lossy().into_owned();
        run_case(
            "surface3d_80",
            csv,
            vec!["surface".into(), cs.clone(), "--colormap".into(), "plasma".into(), "--shading".into(), "lit".into(), "--title".into(), "Surface 80x80".into(), "--size".into(), "800x500".into(), "-o".into(), tmp_png_s.clone()],
            format!("reset; set size 800x500; set colormap plasma; set shading lit; set title 'Surface 80x80'; surface \"{cs}\"; save \"{tmp_png_s}\""),
            (s_side, s_side),
            pack_slice_le(&s_z),
            format!("reset; set size 800x500; set colormap plasma; set shading lit; set title 'Surface 80x80'; surface @ds xlim=-3:3 ylim=-3:3; save \"{tmp_png_s}\""),
        );
    }

    client.close();
    let _ = fs::remove_file(&tmp_png);
    let _ = fs::remove_dir(&work_dir);

    println!("\n=== Release eplot CLI: One-Shot CSV vs Persistent `serve` (CSV & Binary f64 IPC) | 800x500 PNG ===");
    println!(
        "{:<15} | {:>13} | {:>13} | {:>15} | {:>10}",
        "Workload", "One-Shot CSV", "Serve CSV", "Serve Bin IPC", "PNG Bytes"
    );
    println!("{}", "-".repeat(78));
    for r in &results {
        println!(
            "{:<15} | {:>10.2} ms | {:>10.2} ms | {:>12.2} ms | {:>10}",
            r.id, r.oneshot_csv_ms, r.serve_csv_ms, r.serve_bin_ms, r.png_bytes
        );
    }

    if let Some(path) = json_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut s = format!(
            "{{\n  \"meta\": {{\"eplot_binary_bytes\": {bin_bytes}}},\n  \"workloads\": [\n"
        );
        for (i, r) in results.iter().enumerate() {
            let comma = if i + 1 < results.len() { "," } else { "" };
            s.push_str(&format!(
                "    {{\"id\": \"{}\", \"oneshot_csv_ms\": {:.4}, \"serve_csv_ms\": {:.4}, \"serve_bin_ms\": {:.4}, \"png_bytes\": {}, \"iters\": {}}}{}\n",
                r.id, r.oneshot_csv_ms, r.serve_csv_ms, r.serve_bin_ms, r.png_bytes, r.iters, comma
            ));
        }
        s.push_str("  ]\n}\n");
        fs::write(&path, s).expect("write json");
        println!("\nWrote JSON results to {}", path.display());
    }
}
