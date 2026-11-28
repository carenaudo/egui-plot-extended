# Headless 800x500 PNG benchmark for Julia Plots (GR) and CairoMakie.
#
# Usage:
#   julia --startup-file=no benchmarks/bench_julia.jl --json benchmarks/out/julia.json

ENV["GKSwstype"] = "100"

using Random
using Statistics

function parse_json_arg(args)
    out = joinpath(@__DIR__, "out", "julia.json")
    i = 1
    while i <= length(args)
        if args[i] == "--json" && i < length(args)
            out = args[i + 1]
            i += 2
        else
            i += 1
        end
    end
    return out
end

function time_png_workload(id::String, desc::String, tmp_png::String, f::Function)
    # Untimed warmup call so JIT compilation is excluded from benchmark timings.
    f()
    png_bytes = isfile(tmp_png) ? filesize(tmp_png) : 0

    t0 = time_ns()
    f()
    probe_ms = (time_ns() - t0) / 1e6

    iters = probe_ms > 2500.0 ? 1 : (probe_ms > 600.0 ? 3 : 5)
    samples = Float64[probe_ms]
    sizehint!(samples, iters)
    for _ in 2:iters
        t = time_ns()
        f()
        push!(samples, (time_ns() - t) / 1e6)
    end
    return (
        id = id,
        description = desc,
        warm_median_ms = round(median(samples); digits=4),
        warm_min_ms = round(minimum(samples); digits=4),
        png_bytes = png_bytes,
        iters = iters,
    )
end

function gaussian_kde_grid(samples::Vector{Float64}, grid::AbstractVector{Float64})
    n = length(samples)
    s = std(samples)
    iqr = quantile(samples, 0.75) - quantile(samples, 0.25)
    sigma = min(s, iqr / 1.349)
    bw = 0.9 * sigma * (n ^ (-0.2))
    inv_norm = 1.0 / (n * bw * sqrt(2.0 * pi))
    out = zeros(Float64, length(grid))
    @inbounds for i in eachindex(grid)
        g = grid[i]
        acc = 0.0
        for x in samples
            u = (g - x) / bw
            acc += exp(-0.5 * u * u)
        end
        out[i] = acc * inv_norm
    end
    return out
end

function write_json_report(path::String, meta, plots_res, makie_res)
    mkpath(dirname(path))
    esc(s) = replace(replace(string(s), "\\" => "\\\\"), "\"" => "\\\"")
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"meta\": {")
        println(io, "    \"julia_version\": \"", esc(VERSION), "\",")
        println(io, "    \"plots_version\": \"", esc(meta.plots_version), "\",")
        println(io, "    \"cairomakie_version\": \"", esc(meta.makie_version), "\"")
        println(io, "  },")
        for (sec_idx, (name, rows)) in enumerate((("plots_gr", plots_res), ("cairo_makie", makie_res)))
            println(io, "  \"", name, "\": [")
            for (i, r) in enumerate(rows)
                comma = i < length(rows) ? "," : ""
                println(
                    io,
                    "    {\"id\": \"", esc(r.id), "\", \"description\": \"", esc(r.description),
                    "\", \"warm_median_ms\": ", r.warm_median_ms,
                    ", \"warm_min_ms\": ", r.warm_min_ms,
                    ", \"png_bytes\": ", r.png_bytes,
                    ", \"iters\": ", r.iters, "}", comma
                )
            end
            trail = sec_idx == 1 ? "," : ""
            println(io, "  ]", trail)
        end
        println(io, "}")
    end
end

json_path = parse_json_arg(ARGS)
mkpath(dirname(json_path))
tmp_png = joinpath(dirname(json_path), "_jl_tmp.png")

using Plots
gr()
plots_ver = string(pkgversion(Plots))

rng = MersenneTwister(12345)
x_100k = collect(0:99_999) .* 0.001
y_100k = sin.(x_100k .* 0.7) .+ 0.35 .* cos.(x_100k .* 7.3)

x_1m = collect(0:999_999) .* 0.0001
y_1m = sin.(x_1m .* 0.5) .+ 0.4 .* cos.(x_1m .* 6.1)

sx = randn(rng, 100_000)
sy = randn(rng, 100_000)

hm_side = 256
r_idx = (0:(hm_side - 1)) ./ Float64(hm_side)
c_idx = (0:(hm_side - 1)) ./ Float64(hm_side)
hm_256 = [sin(r * 10.0) * cos(c * 10.0) for r in r_idx, c in c_idx]

cf_side = 128
cf_axis = collect(range(-3.0, 3.0; length=cf_side))
cf_z = [sin(x * 1.4) * cos(y * 1.2) + 0.12 * (x * x - y * y) for y in cf_axis, x in cf_axis]

hist_samples = randn(rng, 100_000)
kde_grid = collect(range(-4.2, 4.2; length=160))

s_side = 80
s_axis = collect(range(-3.0, 3.0; length=s_side))
s_z = [begin
    rr = hypot(x, y)
    cos(rr * 2.0) * exp(-0.2 * rr)
end for y in s_axis, x in s_axis]

function run_plots_phase()
    plots_results = Any[]
    push!(plots_results, time_png_workload("line_100k", "Line 100k points", tmp_png, () -> begin
        p = Plots.plot(x_100k, y_100k; size=(800, 500), linewidth=1.5, title="Line 100k", xlabel="x", ylabel="y", legend=false)
        Plots.savefig(p, tmp_png)
    end))
    push!(plots_results, time_png_workload("line_1m", "Line 1M points", tmp_png, () -> begin
        p = Plots.plot(x_1m, y_1m; size=(800, 500), linewidth=1.5, title="Line 1M", xlabel="x", ylabel="y", legend=false)
        Plots.savefig(p, tmp_png)
    end))
    push!(plots_results, time_png_workload("scatter_100k", "Scatter 100k points", tmp_png, () -> begin
        p = Plots.scatter(sx, sy; size=(800, 500), markersize=1.8, markerstrokewidth=0, markeralpha=0.4, xlims=(-4, 4), ylims=(-4, 4), title="Scatter 100k", legend=false)
        Plots.savefig(p, tmp_png)
    end))
    push!(plots_results, time_png_workload("heatmap_256", "Heatmap 256x256", tmp_png, () -> begin
        p = Plots.heatmap(hm_256; size=(800, 500), c=:viridis, title="Heatmap 256x256")
        Plots.savefig(p, tmp_png)
    end))
    push!(plots_results, time_png_workload("contourf_128", "ContourF 128x128 (12 levels)", tmp_png, () -> begin
        p = Plots.contourf(cf_axis, cf_axis, cf_z; size=(800, 500), levels=12, c=:plasma, title="ContourF 128x128")
        Plots.savefig(p, tmp_png)
    end))
    push!(plots_results, time_png_workload("hist_kde_100k", "Histogram + KDE 100k", tmp_png, () -> begin
        ky = gaussian_kde_grid(hist_samples, kde_grid)
        p = Plots.histogram(hist_samples; size=(800, 500), bins=40, normalize=:pdf, fillalpha=0.6, title="Hist + KDE 100k", label="Hist")
        Plots.plot!(p, kde_grid, ky; linewidth=2.0, label="KDE")
        Plots.savefig(p, tmp_png)
    end))
    push!(plots_results, time_png_workload("surface3d_80", "3D Surface 80x80", tmp_png, () -> begin
        p = Plots.surface(s_axis, s_axis, s_z; size=(800, 500), c=:plasma, title="Surface 80x80")
        Plots.savefig(p, tmp_png)
    end))
    return plots_results
end

plots_results = run_plots_phase()

using CairoMakie
makie_ver = string(pkgversion(CairoMakie))

function run_makie_phase()
    makie_results = Any[]
    push!(makie_results, time_png_workload("line_100k", "Line 100k points", tmp_png, () -> begin
        fig = CairoMakie.Figure(; size=(800, 500))
        ax = CairoMakie.Axis(fig[1, 1]; title="Line 100k", xlabel="x", ylabel="y")
        CairoMakie.lines!(ax, x_100k, y_100k; linewidth=1.5)
        CairoMakie.save(tmp_png, fig)
    end))
    push!(makie_results, time_png_workload("line_1m", "Line 1M points", tmp_png, () -> begin
        fig = CairoMakie.Figure(; size=(800, 500))
        ax = CairoMakie.Axis(fig[1, 1]; title="Line 1M", xlabel="x", ylabel="y")
        CairoMakie.lines!(ax, x_1m, y_1m; linewidth=1.5)
        CairoMakie.save(tmp_png, fig)
    end))
    push!(makie_results, time_png_workload("scatter_100k", "Scatter 100k points", tmp_png, () -> begin
        fig = CairoMakie.Figure(; size=(800, 500))
        ax = CairoMakie.Axis(fig[1, 1]; title="Scatter 100k", xlabel="x", ylabel="y", limits=((-4, 4), (-4, 4)))
        CairoMakie.scatter!(ax, sx, sy; markersize=3.5)
        CairoMakie.save(tmp_png, fig)
    end))
    push!(makie_results, time_png_workload("heatmap_256", "Heatmap 256x256", tmp_png, () -> begin
        fig = CairoMakie.Figure(; size=(800, 500))
        ax = CairoMakie.Axis(fig[1, 1]; title="Heatmap 256x256")
        hm = CairoMakie.heatmap!(ax, hm_256; colormap=:viridis)
        CairoMakie.Colorbar(fig[1, 2], hm)
        CairoMakie.save(tmp_png, fig)
    end))
    push!(makie_results, time_png_workload("contourf_128", "ContourF 128x128 (12 levels)", tmp_png, () -> begin
        fig = CairoMakie.Figure(; size=(800, 500))
        ax = CairoMakie.Axis(fig[1, 1]; title="ContourF 128x128")
        cf = CairoMakie.contourf!(ax, cf_axis, cf_axis, cf_z; levels=12, colormap=:plasma)
        CairoMakie.Colorbar(fig[1, 2], cf)
        CairoMakie.save(tmp_png, fig)
    end))
    push!(makie_results, time_png_workload("hist_kde_100k", "Histogram + KDE 100k", tmp_png, () -> begin
        ky = gaussian_kde_grid(hist_samples, kde_grid)
        fig = CairoMakie.Figure(; size=(800, 500))
        ax = CairoMakie.Axis(fig[1, 1]; title="Hist + KDE 100k")
        CairoMakie.hist!(ax, hist_samples; bins=40, normalization=:pdf)
        CairoMakie.lines!(ax, kde_grid, ky; linewidth=2.0)
        CairoMakie.save(tmp_png, fig)
    end))
    push!(makie_results, time_png_workload("surface3d_80", "3D Surface 80x80", tmp_png, () -> begin
        fig = CairoMakie.Figure(; size=(800, 500))
        ax = CairoMakie.Axis3(fig[1, 1]; title="Surface 80x80")
        CairoMakie.surface!(ax, s_axis, s_axis, s_z; colormap=:plasma)
        CairoMakie.save(tmp_png, fig)
    end))
    return makie_results
end

makie_results = run_makie_phase()

if isfile(tmp_png)
    rm(tmp_png; force=true)
end

write_json_report(
    json_path,
    (
        plots_version=plots_ver,
        makie_version=makie_ver,
    ),
    plots_results,
    makie_results,
)
println("Wrote Julia benchmark JSON to ", json_path)
