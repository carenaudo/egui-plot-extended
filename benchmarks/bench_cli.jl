# Headless 800x500 PNG benchmark calling the release `eplot` CLI from Julia.

using DelimitedFiles
using Printf
using Random
using Statistics

function parse_args(args)
    repo_root = dirname(@__DIR__)
    exe_name = Sys.iswindows() ? "eplot.exe" : "eplot"
    eplot_path = joinpath(repo_root, "target", "release", exe_name)
    json_path = joinpath(@__DIR__, "out", "cli_julia.json")
    i = 1
    while i <= length(args)
        if args[i] == "--eplot" && i < length(args)
            eplot_path = args[i + 1]
            i += 2
        elseif args[i] == "--json" && i < length(args)
            json_path = args[i + 1]
            i += 2
        else
            i += 1
        end
    end
    return eplot_path, json_path
end

function json_escape(s::AbstractString)
    s2 = replace(s, "\\" => "\\\\")
    s2 = replace(s2, "\"" => "\\\"")
    return s2
end

function time_cli_workload(wid::String, desc::String, tmp_png::String, run_fn::Function)
    # Untimed warmup call (excludes Julia JIT compilation and cold process caches).
    run_fn()
    png_bytes = isfile(tmp_png) ? filesize(tmp_png) : 0

    t0 = time_ns()
    run_fn()
    probe_ms = (time_ns() - t0) / 1e6

    iters = probe_ms > 2500.0 ? 1 : (probe_ms > 600.0 ? 3 : 5)
    samples = Float64[probe_ms]
    for _ in 2:iters
        t = time_ns()
        run_fn()
        push!(samples, (time_ns() - t) / 1e6)
    end
    return Dict(
        "id" => wid,
        "description" => desc,
        "warm_median_ms" => round(median(samples); digits=4),
        "warm_min_ms" => round(minimum(samples); digits=4),
        "png_bytes" => png_bytes,
        "iters" => iters,
    )
end

function write_xy_csv(path::String, header::String, x::Vector{Float64}, y::Vector{Float64})
    open(path, "w") do io
        write(io, header, "\n")
        writedlm(io, hcat(x, y), ',')
    end
end

function write_1d_csv(path::String, header::String, vals::Vector{Float64})
    open(path, "w") do io
        write(io, header, "\n")
        writedlm(io, vals, ',')
    end
end

function write_matrix_csv(path::String, z::Matrix{Float64}, xs=nothing, ys=nothing)
    open(path, "w") do io
        if xs !== nothing && ys !== nothing
            write(io, "yx,", join(xs, ","), "\n")
            for r in 1:size(z, 1)
                write(io, string(ys[r]), ",")
                writedlm(io, permutedims(@view(z[r, :])), ',')
            end
        else
            writedlm(io, z, ',')
        end
    end
end

function format_results_json(rows::Vector{Dict{String, Any}})
    lines = String[]
    for (idx, r) in enumerate(rows)
        comma = idx < length(rows) ? "," : ""
        push!(lines, @sprintf(
            "    {\"id\": \"%s\", \"description\": \"%s\", \"warm_median_ms\": %.4f, \"warm_min_ms\": %.4f, \"png_bytes\": %d, \"iters\": %d}%s",
            json_escape(r["id"]),
            json_escape(r["description"]),
            r["warm_median_ms"],
            r["warm_min_ms"],
            r["png_bytes"],
            r["iters"],
            comma
        ))
    end
    return join(lines, "\n")
end

function main()
    eplot_path, json_path = parse_args(ARGS)
    isfile(eplot_path) || error("eplot binary not found at $eplot_path")

    out_dir = dirname(json_path)
    mkpath(out_dir)
    work_dir = joinpath(out_dir, "_cli_jl_tmp")
    mkpath(work_dir)
    tmp_png = joinpath(work_dir, "_out.png")

    rng = MersenneTwister(12345)

    x_100k = collect(0:99_999) .* 0.001
    y_100k = sin.(x_100k .* 0.7) .+ 0.35 .* cos.(x_100k .* 7.3)

    x_1m = collect(0:999_999) .* 0.0001
    y_1m = sin.(x_1m .* 0.5) .+ 0.4 .* cos.(x_1m .* 6.1)

    sx = randn(rng, 100_000)
    sy = randn(rng, 100_000)

    hm_side = 256
    r_idx = (collect(0:(hm_side - 1))) ./ Float64(hm_side)
    c_idx = (collect(0:(hm_side - 1)))' ./ Float64(hm_side)
    hm_256 = sin.(r_idx .* 10.0) .* cos.(c_idx .* 10.0)

    cf_axis = collect(range(-3.0, 3.0; length=128))
    cf_z = [sin(x * 1.4) * cos(y * 1.2) + 0.12 * (x * x - y * y) for y in cf_axis, x in cf_axis]

    hist_samples = randn(rng, 100_000)

    s_axis = collect(range(-3.0, 3.0; length=80))
    s_z = [begin
        r = hypot(x, y)
        cos(r * 2.0) * exp(-0.2 * r)
    end for y in s_axis, x in s_axis]

    specs = [
        ("line_100k", "800x500 PNG Line 100k via eplot CLI",
            p -> write_xy_csv(p, "x,y", x_100k, y_100k),
            in_p -> Cmd([eplot_path, "line", in_p, "-x", "x", "-y", "y", "--title", "Line 100k", "--size", "800x500", "-o", tmp_png])),
        ("line_1m", "800x500 PNG Line 1M via eplot CLI",
            p -> write_xy_csv(p, "x,y", x_1m, y_1m),
            in_p -> Cmd([eplot_path, "line", in_p, "-x", "x", "-y", "y", "--title", "Line 1M", "--size", "800x500", "-o", tmp_png])),
        ("scatter_100k", "800x500 PNG Scatter 100k via eplot CLI",
            p -> write_xy_csv(p, "x,y", sx, sy),
            in_p -> Cmd([eplot_path, "scatter", in_p, "-x", "x", "-y", "y", "--xlim", "-4:4", "--ylim", "-4:4", "--title", "Scatter 100k", "--size", "800x500", "-o", tmp_png])),
        ("heatmap_256", "800x500 PNG Heatmap 256x256 via eplot CLI",
            p -> write_matrix_csv(p, hm_256),
            in_p -> Cmd([eplot_path, "heatmap", in_p, "--colormap", "viridis", "--title", "Heatmap 256x256", "--size", "800x500", "-o", tmp_png])),
        ("contourf_128", "800x500 PNG ContourF 128x128 via eplot CLI",
            p -> write_matrix_csv(p, cf_z, cf_axis, cf_axis),
            in_p -> Cmd([eplot_path, "contour", in_p, "--levels", "12", "--colormap", "plasma", "--title", "ContourF 128x128", "--size", "800x500", "-o", tmp_png])),
        ("hist_kde_100k", "800x500 PNG Hist + KDE 100k via eplot CLI",
            p -> write_1d_csv(p, "val", hist_samples),
            in_p -> Cmd([eplot_path, "hist", in_p, "-y", "val", "--bins", "40", "--kde", "--title", "Hist + KDE 100k", "--size", "800x500", "-o", tmp_png])),
        ("surface3d_80", "800x500 PNG 3D Surface 80x80 via eplot CLI",
            p -> write_matrix_csv(p, s_z, s_axis, s_axis),
            in_p -> Cmd([eplot_path, "surface", in_p, "--colormap", "plasma", "--shading", "lit", "--title", "Surface 80x80", "--size", "800x500", "-o", tmp_png])),
    ]

    from_file_results = Dict{String, Any}[]
    from_memory_results = Dict{String, Any}[]

    for (wid, desc, writer_fn, cmd_fn) in specs
        pre_csv = joinpath(work_dir, "$(wid)_pre.csv")
        mem_csv = joinpath(work_dir, "$(wid)_mem.csv")
        writer_fn(pre_csv)

        c_file = cmd_fn(pre_csv)
        c_mem = cmd_fn(mem_csv)

        push!(from_file_results, time_cli_workload(wid, desc, tmp_png, () -> run(c_file)))
        push!(from_memory_results, time_cli_workload(wid, desc, tmp_png, () -> begin
            writer_fn(mem_csv)
            run(c_mem)
        end))

        rm(pre_csv; force=true)
        rm(mem_csv; force=true)
    end

    rm(tmp_png; force=true)
    rm(work_dir; force=true, recursive=true)

    json_body = @sprintf(
        "{\n  \"meta\": {\"julia_version\": \"%s\", \"eplot_binary_bytes\": %d},\n  \"from_file\": [\n%s\n  ],\n  \"from_memory\": [\n%s\n  ]\n}\n",
        string(VERSION),
        filesize(eplot_path),
        format_results_json(from_file_results),
        format_results_json(from_memory_results)
    )
    open(json_path, "w") do io
        write(io, json_body)
    end

    println("\n=== Julia -> Release eplot CLI (800x500 PNG, warm median ms) ===")
    @printf("%-15s | %12s | %12s\n", "Workload", "from_file", "from_memory")
    println("-"^46)
    for (ff, fm) in zip(from_file_results, from_memory_results)
        @printf("%-15s | %9.2f ms | %9.2f ms\n", ff["id"], ff["warm_median_ms"], fm["warm_median_ms"])
    end
end

main()
