# 06 - Level statistics of the N = 3 KT spectrum: why symmetry sectors matter (and why N = 3 is too small).
# Julia version of code/06_level_statistics.py.
#
# Uses the labelled N = 3 spectrum from 03 (data_julia/kt_n3_rows.jls).  The adjacent-gap ratio
# r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1}) is computed for
#   (a) all 8192 eigenvalues          - exact multiplet degeneracies give s = 0;
#   (b) the distinct energies          - mixes unrelated symmetry sectors;
#   (c) each O(3)^3 sector (C_a, C_b, C_c) separately, every multiplet counted once, ratios pooled.
# Reference values: Poisson 0.386, GOE 0.5307, GUE 0.5996, GSE 0.6744.
#
#     julia 06_level_statistics.jl          writes data_julia/kt_level_stats.json

isdefined(@__MODULE__, :KTLib) || include(joinpath(@__DIR__, "ktlib.jl"))
using .TMCore
using .KTLib
using Statistics
using Printf

const G3_STATS = 1 / sqrt(27)

"Gap ratios of the sorted values E (pairs of gaps that are both zero are skipped); also the number skipped."
function ratios(E)
    s = diff(sort(collect(Float64, E)))
    a = s[1:end-1]
    b = s[2:end]
    m = max.(a, b)
    ok = m .> 0
    return min.(a, b)[ok] ./ m[ok], count(!, ok)
end

function level_statistics(rows)
    E = rows[:, 1] ./ G3_STATS
    s = diff(sort(E))
    r_all, undefined = ratios(E)
    distinct = sort(unique(rounded.(E, 6)))
    r_distinct, _ = ratios(distinct)

    sector_levels = Dict{NTuple{3,Float64},Set{Float64}}()
    for i in axes(rows, 1)
        key = (rounded(rows[i, 3], 6), rounded(rows[i, 4], 6), rounded(rows[i, 5], 6))
        push!(get!(sector_levels, key, Set{Float64}()), rounded(rows[i, 1] / G3_STATS, 6))
    end
    pooled = Float64[]
    sizes = Int[]
    for levels in values(sector_levels)
        push!(sizes, length(levels))
        if length(levels) >= 3
            append!(pooled, ratios(collect(levels))[1])
        end
    end
    return (n_eigenvalues = length(E), fraction_zero_spacings = mean(s .< 1e-9),
            r_all_mean = isempty(r_all) ? nothing : mean(r_all), r_all_count = length(r_all), r_all_undefined = undefined,
            n_distinct = length(distinct), r_distinct_mean = mean(r_distinct), r_distinct_count = length(r_distinct),
            n_sectors = length(sector_levels), max_levels_per_sector = maximum(sizes),
            sector_size_histogram = Dict(k => count(==(k), sizes) for k in sort(unique(sizes))),
            r_sector_mean = isempty(pooled) ? nothing : mean(pooled), r_sector_count = length(pooled),
            r_sector_sem = length(pooled) > 1 ? std(pooled) / sqrt(length(pooled)) : nothing,
            reference = (Poisson = 0.386, GOE = 0.5307, GUE = 0.5996, GSE = 0.6744))
end

function main_level_statistics()
    kt_has_result("kt_n3_rows") || error("data_julia/kt_n3_rows.jls is missing: run 03_kt_n3_ed.jl first")
    out = level_statistics(kt_load_result("kt_n3_rows"))
    kt_save_result("kt_level_stats", out)
    for (k, v) in pairs(out)
        println(k, ": ", v)
    end
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_level_statistics()
end
