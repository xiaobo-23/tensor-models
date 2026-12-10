# make_data.jl -- E(T) and S(T) of SYK and KT from exact diagonalisation, as plain CSV tables.
# Julia version of code/data/make_data.py (the large-N Schwinger-Dyson table is not regenerated here).
#
#     julia make_data.jl
#
# Inputs:  data_julia/syk_spectra_N{8..28}.jls   SYK spectra from 02_ed_spectra.jl and 03_ed_n28.jl
#          (sizes without a cache are skipped); the KT spectra are computed here (N = 3 takes about 20 s).
# Outputs: data_julia/syk_ed_thermo.csv and data_julia/kt_ed_thermo.csv, same columns as the Python tables.
# If the Python tables exist in code/data, every common row is compared with them and the largest
# deviation per column is printed.  The seeds are the same, so the SYK columns should agree to ~1e-10.
#
# Conventions (see code/data/README.md): J = 1; per Majorana; canonical ensemble; quenched disorder
# average with standard errors; columns with suffix _mm are moment matched (H -> lambda H with
# lambda = sqrt(n_maj / (64 Tr H^2 / dim)), so that Tr H^2 / (dim n_maj) = 1/64).

isdefined(@__MODULE__, :SYKLib) || include(joinpath(@__DIR__, "syklib.jl"))
isdefined(@__MODULE__, :KTLib) || include(joinpath(@__DIR__, "..", "..", "02_kt", "julia", "ktlib.jl"))
using .TMCore
using .SYKLib
using .KTLib
using Statistics
using Printf

const SYK_SIZES = 8:2:28
const KT_SIZES = (2, 3)
const ROUND_T = (1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
const PYTHON_DATA = joinpath(dirname(@__DIR__), "code", "data")

"n log-spaced temperatures (35 per decade); the point nearest to each value in ROUND_T is moved onto it."
function temperature_grid(; t_min::Real=1e-4, t_max::Real=20.0, n::Integer=186)
    T = exp.(range(log(t_min), log(t_max), length=n))
    for t in ROUND_T
        T[argmin(abs.(log.(T ./ t)))] = t
    end
    T = [parse(Float64, @sprintf("%.6g", t)) for t in T]
    all(diff(T) .> 0) || error("the temperature grid is not increasing")
    return T
end

const T_GRID = temperature_grid()
const GRID_BETAS = 1.0 ./ T_GRID

"lambda with lambda^2 Tr H^2 / (dim n_maj) = 1/64, the N -> infinity value of SYK."
moment_matching_scale(trH2_over_dim::Real, n_maj::Integer) = sqrt(n_maj / (64.0 * trH2_over_dim))

"E/n_maj and S/n_maj on T_GRID for the spectrum scale * E."
function e_and_s(E, n_maj::Integer; scale::Real=1.0, entropy_offset::Real=0.0)
    t = thermodynamics(scale .* E, GRID_BETAS, n_maj)
    return t.E, t.S .+ entropy_offset
end

"Mean over samples and standard error of the mean; per_sample[s] is one curve."
function mean_and_error(per_sample)
    n = length(per_sample)
    table = [per_sample[s][k] for k in 1:length(per_sample[1]), s in 1:n]
    m = vec(mean(table, dims=2))
    e = n > 1 ? vec(std(table, dims=2)) ./ sqrt(n) : fill(NaN, length(m))
    return m, e
end

# ------------------------------------------------------------------ SYK: disorder average over the cached samples
const SYK_COLUMNS = ["N", "n_maj", "samples", "T", "beta", "E_per_maj", "E_per_maj_err", "S_per_maj", "S_per_maj_err",
                     "E_per_maj_mm", "E_per_maj_mm_err", "S_per_maj_mm", "S_per_maj_mm_err"]

function syk_tables(sizes=SYK_SIZES)
    cols = Dict{String,Vector{Float64}}(name => Float64[] for name in SYK_COLUMNS)
    nT = length(T_GRID)
    for N in sizes
        d = load_spectra(N)
        if d === nothing
            println("  SYK N=$(N): no cache ", basename(spectra_path(N)), "; skipped")
            continue
        end
        n = length(d.seeds)
        full = [full_spectrum(d, s) for s in 1:n]
        append!(cols["N"], fill(N, nT))
        append!(cols["n_maj"], fill(N, nT))
        append!(cols["samples"], fill(n, nT))
        append!(cols["T"], T_GRID)
        append!(cols["beta"], GRID_BETAS)
        for (units, scales) in (("", ones(n)), ("_mm", [moment_matching_scale(m, N) for m in d.second_moment]))
            curves = [e_and_s(full[s], N; scale=scales[s]) for s in 1:n]
            E, E_err = mean_and_error([c[1] for c in curves])
            S, S_err = mean_and_error([c[2] for c in curves])
            append!(cols["E_per_maj"*units], E)
            append!(cols["E_per_maj"*units*"_err"], E_err)
            append!(cols["S_per_maj"*units], S)
            append!(cols["S_per_maj"*units*"_err"], S_err)
        end
        println("  SYK N=$(N): $(n) samples x $(length(full[1])) states")
    end
    return cols
end

# ------------------------------------------------------------------ KT: one spectrum per size, no disorder
const KT_COLUMNS = ["N", "n_maj", "T", "beta", "E_per_maj", "S_per_maj", "E_per_maj_mm", "S_per_maj_mm"]

"Spectrum of the O(N)^3 model with J = 1: both parity blocks for even N^3, the irreducible block for odd N^3."
function kt_spectrum(N::Integer)
    g = 1 / sqrt(N^3)
    parities = iseven(N^3) ? (0, 1) : (0,)
    E = Float64[]
    for parity in parities
        append!(E, solve(SectorED((N, N, N); g=g, parity=parity); labels=false)[:, 1])
    end
    return sort(E)
end

function kt_tables(sizes=KT_SIZES)
    cols = Dict{String,Vector{Float64}}(name => Float64[] for name in KT_COLUMNS)
    nT = length(T_GRID)
    for N in sizes
        E = kt_spectrum(N)
        n_maj = N^3
        offset = isodd(n_maj) ? 0.5 * log(2) / n_maj : 0.0          # odd n_maj: unpaired Majorana (README.md)
        m2 = mean(E .^ 2)
        lam = moment_matching_scale(m2, n_maj)
        append!(cols["N"], fill(N, nT))
        append!(cols["n_maj"], fill(n_maj, nT))
        append!(cols["T"], T_GRID)
        append!(cols["beta"], GRID_BETAS)
        E1, S1 = e_and_s(E, n_maj; entropy_offset=offset)
        E2, S2 = e_and_s(E, n_maj; scale=lam, entropy_offset=offset)
        append!(cols["E_per_maj"], E1)
        append!(cols["S_per_maj"], S1)
        append!(cols["E_per_maj_mm"], E2)
        append!(cols["S_per_maj_mm"], S2)
        levels, degeneracy = unique_levels(E)
        @printf("  KT N=%d: %d Majoranas, %d states in %d levels (ground level %d-fold), Tr H^2/(dim n_maj) = %.6f, lambda = %.5f\n",
                N, n_maj, length(E), length(levels), degeneracy[1], m2 / n_maj, lam)
    end
    return cols
end

# ------------------------------------------------------------------ output and comparison with the Python tables
const INTEGER_COLUMNS = ("N", "n_maj", "samples")

function write_table(name::AbstractString, names, cols)
    columns = [c => (c in INTEGER_COLUMNS ? round.(Int, cols[c]) : cols[c]) for c in names]
    return write_csv(data_path(name), columns)
end

"""
Compare a table with the Python table of the same name in code/data.  Rows are matched on the columns
`match_on`; the largest absolute deviation of every other column is printed and returned.
"""
function compare_with_python(name::AbstractString, names, cols; match_on=("N", "T"))
    path = joinpath(PYTHON_DATA, name)
    if !isfile(path)
        println("  ", name, ": no Python table to compare with")
        return nothing
    end
    _, ref = read_csv(path)
    row_of = Dict{Vector{Float64},Int}()
    for r in 1:length(ref[match_on[1]])
        row_of[[ref[k][r] for k in match_on]] = r
    end
    worst = Dict{String,Float64}()
    matched = 0
    for r in 1:length(cols[match_on[1]])
        q = get(row_of, [cols[k][r] for k in match_on], 0)
        q == 0 && continue
        matched += 1
        for c in names
            (c in match_on || !haskey(ref, c)) && continue
            a, b = cols[c][r], ref[c][q]
            isnan(a) && isnan(b) && continue
            worst[c] = max(get(worst, c, 0.0), abs(a - b))
        end
    end
    println("  ", name, ": ", matched, " rows in common with the Python table; largest deviation per column:")
    for c in names
        haskey(worst, c) && @printf("      %-18s %.1e\n", c, worst[c])
    end
    return worst
end

function main_data()
    @printf("temperature grid: %d points, T = %g ... %g J\n", length(T_GRID), T_GRID[1], T_GRID[end])
    syk_cols = syk_tables()
    kt_cols = kt_tables()
    if !isempty(syk_cols["N"])
        println("wrote ", write_table("syk_ed_thermo.csv", SYK_COLUMNS, syk_cols))
        compare_with_python("syk_ed_thermo.csv", SYK_COLUMNS, syk_cols)
    end
    println("wrote ", write_table("kt_ed_thermo.csv", KT_COLUMNS, kt_cols))
    compare_with_python("kt_ed_thermo.csv", KT_COLUMNS, kt_cols)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_data()
end
