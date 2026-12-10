# make_green.jl -- the imaginary-time Green function G(tau) of SYK and KT from exact diagonalisation.
# Julia version of the exact-diagonalisation parts of code/data/make_green.py.
#
#     G(tau) = (1/N_maj) sum_i <chi_i(tau) chi_i(0)>_beta,   0 <= tau <= beta,   G(0) = G(beta) = 1/2
#
#     julia make_green.jl                    SYK N = 8 ... 16 (seconds to minutes)
#     julia make_green.jl 8 10 12 max=20     these sizes, at most 20 samples each
#     julia make_green.jl 20 22 24           larger sizes (N = 24: tens of minutes)
#     julia make_green.jl kt                 KT N = 3 only (one 8192 x 8192 diagonalisation with eigenvectors, ~4 GB)
#
# How: both parity blocks are diagonalised with eigenvectors; every Majorana maps one block onto the
# other, and G follows from the Lehmann sum over pairs of eigenstates.  The spectra are compared with
# the cache of 02_ed_spectra.jl, G(0) = 1/2 holds by construction, and the exact identity
# G'(0+) = 4 <H> / N_maj (any 4-body Majorana Hamiltonian) is checked for the first sample.
# Outputs: data_julia/syk_ed_green.csv and kt_ed_green.csv, with the columns of the Python tables; common
# rows are compared with code/data/*.csv.

isdefined(@__MODULE__, :T_GRID) || include(joinpath(@__DIR__, "make_data.jl"))     # T_GRID, tables, comparison
using LinearAlgebra

const PROFILE_BETAS = (1.0, 5.0, 10.0, 20.0, 100.0)                     # full tau profiles at these beta J
const TAU_FRAC = round.(range(0.0, 1.0, length=101); digits=10)          # tau / beta of the profiles

"(T, beta, tau/beta) rows: tau = beta/2 at every T, the whole profile at the PROFILE_BETAS."
function grid_points(T_values)
    rows = NTuple{3,Float64}[]
    for T in T_values
        beta = 1.0 / T
        fracs = any(isapprox(beta, b; rtol=1e-12) for b in PROFILE_BETAS) ? TAU_FRAC : [0.5]
        for f in fracs
            push!(rows, (T, beta, f))
        end
    end
    return rows
end

"""
    green(Ee, Eo, A, betas, taus, n_avg)

G at the points (betas[k], taus[k]) from the Lehmann sum over even (m) and odd (n) eigenstates, with
`A[m, n] = sum_i |<m|chi_i|n>|^2`:

    G = sum_{m,n} A[m,n] [ e^{-(beta-tau) E_m - tau E_n} + e^{-tau E_m - (beta-tau) E_n} ] / (n_avg Z)
"""
function green(Ee, Eo, A, betas, taus, n_avg::Integer)
    E0 = min(minimum(Ee), minimum(Eo))
    ee = Ee .- E0
    eo = Eo .- E0
    G = zeros(length(betas))
    for k in eachindex(betas)
        b = betas[k]
        t = taus[k]
        term = dot(exp.(-(b - t) .* ee), A * exp.(-t .* eo)) + dot(exp.(-t .* ee), A * exp.(-(b - t) .* eo))
        Z = sum(exp.(-b .* ee)) + sum(exp.(-b .* eo))
        G[k] = term / (n_avg * Z)
    end
    return G
end

"Relative deviation from the exact identity G'(0+) = 4 <H> / N_maj."
function check_derivative(Ee, Eo, A, n_avg::Integer, n_maj::Integer; beta::Real=10.0)
    E0 = min(minimum(Ee), minimum(Eo))
    ee = Ee .- E0
    eo = Eo .- E0
    we = exp.(-beta .* ee)
    wo = exp.(-beta .* eo)
    Z = sum(we) + sum(wo)
    dG = sum(A .* (ee .- eo') .* (we .- wo')) / (n_avg * Z)
    H_mean = (dot(we, Ee) + dot(wo, Eo)) / Z
    return abs(dG - 4 * H_mean / n_maj) / abs(4 * H_mean / n_maj)
end

# ------------------------------------------------------------------ SYK
"Eigenvalues of both blocks and A[m, n] = sum_i |<m|chi_i|n>|^2 for one disorder sample."
function syk_sample(N::Integer, seed::Integer)
    model = syk(N; seed=seed)
    nq = model.n_qubits
    Fe = eigen(Hermitian(matrix(model, 0)))
    Fo = eigen(Hermitian(matrix(model, 1)))
    A = zeros(length(Fe.values), length(Fo.values))
    for i in 1:N
        chi = sparse_block(majorana_pauli(i), nq, 0, 1)                  # rows even, columns odd
        A .+= abs2.(Fe.vectors' * (chi * Fo.vectors))
    end
    return Fe.values, Fo.values, A, second_moment(model)
end

const SYK_GREEN_COLUMNS = ["N", "n_maj", "samples", "T", "beta", "tau_over_beta", "G", "G_err", "G_mm", "G_mm_err"]

function syk_green_tables(sizes; max_samples=nothing)
    pts = grid_points(T_GRID)
    betas = [p[2] for p in pts]
    taus = [p[2] * p[3] for p in pts]
    cols = Dict{String,Vector{Float64}}(name => Float64[] for name in SYK_GREEN_COLUMNS)
    for N in sizes
        d = load_spectra(N)
        if d === nothing
            println("  SYK N=$(N): no cache ", basename(spectra_path(N)), " (run 02_ed_spectra.jl first); skipped")
            continue
        end
        n = max_samples === nothing ? length(d.seeds) : min(max_samples, length(d.seeds))
        t0 = time()
        plain = Vector{Float64}[]
        matched = Vector{Float64}[]
        for s in 1:n
            Ee, Eo, A, m2 = syk_sample(N, d.seeds[s])
            diff_cache = maximum(abs.(sort(vcat(Ee, Eo)) .- full_spectrum(d, s)))
            diff_cache < 1e-9 || error("SYK N=$(N) seed=$(d.seeds[s]): spectrum differs from the cache by $(diff_cache)")
            lam = moment_matching_scale(m2, N)
            if s == 1
                @printf("  SYK N=%d: G'(0+) vs 4<H>/N, relative deviation %.1e\n", N, check_derivative(Ee, Eo, A, N, N))
            end
            push!(plain, green(Ee, Eo, A, betas, taus, N))
            push!(matched, green(lam .* Ee, lam .* Eo, A, betas, taus, N))
        end
        G, G_err = mean_and_error(plain)
        G_mm, G_mm_err = mean_and_error(matched)
        np = length(pts)
        append!(cols["N"], fill(N, np))
        append!(cols["n_maj"], fill(N, np))
        append!(cols["samples"], fill(n, np))
        append!(cols["T"], [p[1] for p in pts])
        append!(cols["beta"], betas)
        append!(cols["tau_over_beta"], [p[3] for p in pts])
        append!(cols["G"], G)
        append!(cols["G_err"], G_err)
        append!(cols["G_mm"], G_mm)
        append!(cols["G_mm_err"], G_mm_err)
        @printf("  SYK N=%d: %d samples in %.0f s\n", N, n, time() - t0)
    end
    return cols
end

# ------------------------------------------------------------------ KT N = 3: one spectrum, no disorder
const KT_GREEN_COLUMNS = ["N", "n_maj", "T", "beta", "tau_over_beta", "G", "G_mm"]

"""
Even parity block only (odd number of Majoranas): the spectator Majorana (label n_maj + 1) commutes with H
and maps the block onto the odd one, V_odd = sqrt(2) chi_s V_even with the same energies.  All N^3
components psi^{abc} have the same G (O(N)^3 symmetry), so psi^{111} (label 1) is used.
"""
function kt_green_table(N::Integer=3)
    t0 = time()
    model = kt(N)
    n = model.n_maj
    nq = model.n_qubits
    isodd(n) || error("kt_green_table uses the spectator Majorana and needs an odd number of Majoranas")
    F = eigen(Hermitian(matrix(model, 0)))
    E = F.values
    V = F.vectors
    Vo = sqrt(2.0) .* (sparse_block(majorana_pauli(n + 1), nq, 1, 0) * V)
    A = abs2.(V' * (sparse_block(majorana_pauli(1), nq, 0, 1) * Vo))
    @printf("  KT N=%d: G'(0+) vs 4<H>/N_maj, relative deviation %.1e\n", N, check_derivative(E, E, A, 1, n))
    lam = moment_matching_scale(second_moment(model), n)
    pts = grid_points(T_GRID)
    betas = [p[2] for p in pts]
    taus = [p[2] * p[3] for p in pts]
    cols = Dict{String,Vector{Float64}}(
        "N" => fill(Float64(N), length(pts)), "n_maj" => fill(Float64(n), length(pts)),
        "T" => [p[1] for p in pts], "beta" => betas, "tau_over_beta" => [p[3] for p in pts],
        "G" => green(E, E, A, betas, taus, 1), "G_mm" => green(lam .* E, lam .* E, A, betas, taus, 1))
    @printf("  KT N=%d: %d-dim block, lambda = %.5f, %.0f s\n", N, length(E), lam, time() - t0)
    return cols
end

function main_green(args)
    sizes = [parse(Int, a) for a in args if all(isdigit, a)]
    max_samples = nothing
    for a in args
        if startswith(a, "max=")
            max_samples = parse(Int, a[5:end])
        end
    end
    match_on = ("N", "T", "tau_over_beta")
    if "kt" in args
        cols = kt_green_table(3)
        println("wrote ", write_table("kt_ed_green.csv", KT_GREEN_COLUMNS, cols))
        compare_with_python("kt_ed_green.csv", KT_GREEN_COLUMNS, cols; match_on=match_on)
        isempty(sizes) && return
    end
    cols = syk_green_tables(isempty(sizes) ? (8:2:16) : sizes; max_samples=max_samples)
    if !isempty(cols["N"])
        println("wrote ", write_table("syk_ed_green.csv", SYK_GREEN_COLUMNS, cols))
        compare_with_python("syk_ed_green.csv", SYK_GREEN_COLUMNS, cols; match_on=match_on)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_green(ARGS)
end
