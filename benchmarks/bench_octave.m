% Headless 800x500 PNG benchmark for GNU Octave.
%
% Usage:
%   octave-cli --no-gui --quiet benchmarks/bench_octave.m [json_path]

args = argv();
if length(args) >= 1
  json_path = args{1};
else
  json_path = fullfile(fileparts(mfilename("fullpath")), "out", "octave.json");
endif

[out_dir, ~, ~] = fileparts(json_path);
if ~isempty(out_dir) && ~exist(out_dir, "dir")
  mkdir(out_dir);
endif
tmp_png = fullfile(out_dir, "_oct_tmp.png");

warning("off", "Octave:fltk-graphics");
warning("off", "Octave:gnuplot-graphics");
set(0, "defaultfigurevisible", "off");
if ~any(strcmp(available_graphics_toolkits(), "qt"))
  probe_fig = figure();
  graphics_toolkit(probe_fig, "gnuplot");
  close(probe_fig);
  set(0, "defaultfigure__graphics_toolkit__", "gnuplot");
endif

% Deterministic RNG state
randn("state", 12345);

% Pre-generate datasets outside timed regions
x_100k = (0:99999) * 0.001;
y_100k = sin(x_100k * 0.7) + 0.35 * cos(x_100k * 7.3);

x_1m = (0:999999) * 0.0001;
y_1m = sin(x_1m * 0.5) + 0.4 * cos(x_1m * 6.1);

sx = randn(100000, 1);
sy = randn(100000, 1);

hm_side = 256;
r_idx = (0:(hm_side - 1))' / hm_side;
c_idx = (0:(hm_side - 1)) / hm_side;
hm_256 = sin(r_idx * 10.0) * cos(c_idx * 10.0);

cf_axis = linspace(-3.0, 3.0, 128);
[cf_x, cf_y] = meshgrid(cf_axis, cf_axis);
cf_z = sin(cf_x * 1.4) .* cos(cf_y * 1.2) + 0.12 * (cf_x .^ 2 - cf_y .^ 2);

hist_samples = randn(100000, 1);
kde_grid = linspace(-4.2, 4.2, 160);

s_axis = linspace(-3.0, 3.0, 80);
[s_x, s_y] = meshgrid(s_axis, s_axis);
s_r = hypot(s_x, s_y);
s_z = cos(s_r * 2.0) .* exp(-0.2 * s_r);

function res = time_oct_workload(wid, desc, tmp_png, fn)
  % Untimed warmup call so backend startup / font init is excluded.
  fn(tmp_png);
  info = dir(tmp_png);
  png_bytes = 0;
  if ~isempty(info)
    png_bytes = info(1).bytes;
  endif

  t0 = tic();
  fn(tmp_png);
  probe_ms = toc(t0) * 1000.0;

  if probe_ms > 2500.0
    iters = 1;
  elseif probe_ms > 600.0
    iters = 3;
  else
    iters = 5;
  endif

  samples = zeros(1, iters);
  samples(1) = probe_ms;
  for k = 2:iters
    tk = tic();
    fn(tmp_png);
    samples(k) = toc(tk) * 1000.0;
  endfor

  res.id = wid;
  res.description = desc;
  res.warm_median_ms = median(samples);
  res.warm_min_ms = min(samples);
  res.png_bytes = png_bytes;
  res.iters = iters;
  printf("Octave %-16s warm_med=%.1fms (%d iters)\n", wid, res.warm_median_ms, iters);
endfunction

function make_fig_and_save(tmp_png, draw_fn)
  fig = figure("visible", "off", "units", "inches", "position", [0, 0, 8, 5], "paperunits", "inches", "paperposition", [0, 0, 8, 5]);
  draw_fn();
  print(fig, tmp_png, "-dpng", "-r100");
  close(fig);
endfunction

function ky = oct_kde(samples, grid)
  n = numel(samples);
  s = std(samples);
  q = quantile(samples, [0.25, 0.75]);
  sigma = min(s, (q(2) - q(1)) / 1.349);
  bw = 0.9 * sigma * (n ^ (-0.2));
  % Vectorized Gaussian KDE via outer difference matrix (160 x 100k -> batched to bound RAM)
  ky = zeros(size(grid));
  inv_norm = 1.0 / (n * bw * sqrt(2.0 * pi));
  batch = 20000;
  for i = 1:batch:n
    hi = min(i + batch - 1, n);
    diff = (grid(:) - samples(i:hi)') / bw;
    ky = ky + sum(exp(-0.5 * (diff .^ 2)), 2)';
  endfor
  ky = ky * inv_norm;
endfunction

function draw_line(x, y, t)
  plot(x, y, "linewidth", 1.5);
  title(t);
  xlabel("x");
  ylabel("y");
endfunction

function draw_scatter(x, y)
  scatter(x, y, 4);
  xlim([-4, 4]);
  ylim([-4, 4]);
  title("Scatter 100k");
  xlabel("x");
  ylabel("y");
endfunction

function draw_heatmap(m)
  imagesc(m);
  colormap("viridis");
  colorbar();
  title("Heatmap 256x256");
endfunction

function draw_contourf(x, y, z)
  contourf(x, y, z, 12);
  colorbar();
  title("ContourF 128x128");
endfunction

function draw_hist_kde(s, grid)
  edges = range(s);
  bw_hist = max(edges, 1e-9) / 40.0;
  [counts, centers] = hist(s, 40);
  bar(centers, counts / (numel(s) * bw_hist), 1.0);
  hold("on");
  plot(grid, oct_kde(s, grid), "r", "linewidth", 1.8);
  title("Hist + KDE 100k");
endfunction

function draw_surf3d(x, y, z)
  surf(x, y, z, "linestyle", "none");
  title("Surface 80x80");
endfunction

results = {};
results{end+1} = time_oct_workload("line_100k", "Line 100k points", tmp_png, @(p) make_fig_and_save(p, @() draw_line(x_100k, y_100k, "Line 100k")));
results{end+1} = time_oct_workload("line_1m", "Line 1M points", tmp_png, @(p) make_fig_and_save(p, @() draw_line(x_1m, y_1m, "Line 1M")));
results{end+1} = time_oct_workload("scatter_100k", "Scatter 100k points", tmp_png, @(p) make_fig_and_save(p, @() draw_scatter(sx, sy)));
results{end+1} = time_oct_workload("heatmap_256", "Heatmap 256x256", tmp_png, @(p) make_fig_and_save(p, @() draw_heatmap(hm_256)));
results{end+1} = time_oct_workload("contourf_128", "ContourF 128x128 (12 levels)", tmp_png, @(p) make_fig_and_save(p, @() draw_contourf(cf_x, cf_y, cf_z)));
results{end+1} = time_oct_workload("hist_kde_100k", "Histogram + KDE 100k", tmp_png, @(p) make_fig_and_save(p, @() draw_hist_kde(hist_samples, kde_grid)));
results{end+1} = time_oct_workload("surface3d_80", "3D Surface 80x80", tmp_png, @(p) make_fig_and_save(p, @() draw_surf3d(s_x, s_y, s_z)));

if exist(tmp_png, "file")
  delete(tmp_png);
endif

toolkit = get(0, "defaultfigure__graphics_toolkit__");
if isempty(toolkit)
  toolkit = graphics_toolkit();
endif
fid = fopen(json_path, "w");
fprintf(fid, "{\n");
fprintf(fid, "  \"meta\": {\n");
fprintf(fid, "    \"octave_version\": \"%s\",\n", OCTAVE_VERSION);
fprintf(fid, "    \"graphics_toolkit\": \"%s\"\n", toolkit);
fprintf(fid, "  },\n");
fprintf(fid, "  \"octave\": [\n");
for i = 1:length(results)
  r = results{i};
  comma = "";
  if i < length(results)
    comma = ",";
  endif
  fprintf(fid, "    {\"id\": \"%s\", \"description\": \"%s\", \"warm_median_ms\": %.4f, \"warm_min_ms\": %.4f, \"png_bytes\": %d, \"iters\": %d}%s\n", ...
          r.id, r.description, r.warm_median_ms, r.warm_min_ms, r.png_bytes, r.iters, comma);
endfor
fprintf(fid, "  ]\n}\n");
fclose(fid);
printf("Wrote Octave benchmark JSON to %s\n", json_path);
