# syklib.jl -- helpers shared by the SYK exact-diagonalisation scripts.  Julia version of code/syklib.py.
#
# Model and units: N Majoranas with {chi_i, chi_j} = delta_ij and
#     H = sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l,    J_ijkl Gaussian, mean 0, variance 3! J^2 / N^3,
# J = 1, energies and entropies per Majorana.  One disorder sample = one fixed draw of the C(N, 4) couplings.
#
# Contents
#   * paths and output: results go to 01_syk/data_julia, or to $SYK_DATA_DIR
#   * constants used by several scripts (large-N E0 and S0, Poisson <r~>)
#   * the N mod 8 classification of Majorana SYK_4
#   * disorder seeds; exact parity-block spectra with a validated, resumable cache; disorder averages
#   * exact disorder averages of Tr H^2 and of the fourth moment (Wick)
#
# Differences from the Python file: sample numbers start at 1 in arrays (sample s of Python is entry
# s + 1; the seeds are the same, 10 000 N + s with s from 0), and the cache is a Julia serialisation
# file (syk_spectra_N{N}.jls) instead of an .npz file.

isdefined(@__MODULE__, :TMCore) || include(joinpath(@__DIR__, "..", "..", "common", "julia", "TMCore.jl"))

module SYKLib

using LinearAlgebra
using Statistics
using Printf
using Serialization
using ..TMCore

export DATA, data_path, save_result, load_result, has_result, check_threads,
       E0_LARGE_N, S0_LARGE_N, R_POISSON, RMT, rmt_class,
       seed_of, second_moment_seed, block_spectra, spectra_path, load_spectra, first_samples, spectra,
       full_spectrum, averaged_thermodynamics, mean_second_moment_exact, eta_commute

# ------------------------------------------------------------------ paths and output
const CODE = @__DIR__
const PART = dirname(CODE)                                   # .../01_syk
const DATA = Ref(get(ENV, "SYK_DATA_DIR", joinpath(PART, "data_julia")))

data_path(name::AbstractString) = joinpath(DATA[], name)

"Save a result under `name`: `name.jls` (read back by later scripts) and `name.json` (for reading)."
function save_result(name::AbstractString, obj)
    mkpath(DATA[])
    serialize(data_path(name * ".jls"), obj)
    write_json(data_path(name * ".json"), obj)
    return data_path(name * ".json")
end

load_result(name::AbstractString) = deserialize(data_path(name * ".jls"))
has_result(name::AbstractString) = isfile(data_path(name * ".jls"))

"Print the thread settings (dense diagonalisation uses the BLAS threads)."
function check_threads()
    println("threads: julia ", Threads.nthreads(), ", BLAS ", BLAS.get_num_threads())
end

# ------------------------------------------------------------------ constants used by several scripts
const E0_LARGE_N = -0.04063027             # large-N ground-state energy per Majorana (Schwinger-Dyson)
const S0_LARGE_N = 0.23242384958540255     # large-N zero-temperature entropy per Majorana
const R_POISSON = 2 * log(2) - 1           # <r~> of uncorrelated (Poisson) levels, 0.3863

# ------------------------------------------------------------------ N mod 8 classification (q = 4)
# The antiunitary particle-hole operator P (P H P^-1 = H) has P^2 = +1 for N mod 8 in {0, 2} and -1 for {4, 6};
# it preserves fermion parity for N mod 8 in {0, 4} and flips it for {2, 6}.  For one parity block this gives
#   N mod 8 = 0     GOE; the two blocks are not related by any symmetry; levels inside a block are simple
#   N mod 8 = 2, 6  GUE; P maps one block onto the other: the blocks are isospectral, every level of H is doubled
#   N mod 8 = 4     GSE; Kramers pairs: every level is doubly degenerate inside its block
# block_degeneracy: degeneracy of the levels inside one block; r_ref: large-matrix <r~> of the ensemble.
const RMT = Dict(
    0 => (ensemble = "GOE", dyson_beta = 1, r_ref = 0.5307, isospectral_blocks = false, block_degeneracy = 1),
    2 => (ensemble = "GUE", dyson_beta = 2, r_ref = 0.5996, isospectral_blocks = true, block_degeneracy = 1),
    4 => (ensemble = "GSE", dyson_beta = 4, r_ref = 0.6744, isospectral_blocks = false, block_degeneracy = 2),
    6 => (ensemble = "GUE", dyson_beta = 2, r_ref = 0.5996, isospectral_blocks = true, block_degeneracy = 1),
)

"Random-matrix class of SYK_4 with an even number N of Majoranas (see RMT)."
rmt_class(N::Integer) = RMT[mod(N, 8)]

# ------------------------------------------------------------------ disorder seeds
const SEED_STRIDE = 10_000                 # seeds of different N never collide while sample < SEED_STRIDE

"Disorder seed of sample number `sample` (0 <= sample < 10 000) at size N: 10 000 N + sample."
function seed_of(N::Integer, sample::Integer)
    0 <= sample < SEED_STRIDE || throw(ArgumentError("sample must be in [0, $(SEED_STRIDE)), got $(sample)"))
    return SEED_STRIDE * N + sample
end

"Seeds of the Tr H^2 sampling in 01_majorana_basics: 10 000 N + 50 000 + sample."
function second_moment_seed(N::Integer, sample::Integer)
    0 <= sample < SEED_STRIDE || throw(ArgumentError("sample must be in [0, $(SEED_STRIDE)), got $(sample)"))
    return SEED_STRIDE * (N + 5) + sample
end

# ------------------------------------------------------------------ exact spectra of one sample
"""
    block_spectra(N, seed; diagonalise_isospectral_odd=true)

Exact spectrum of one SYK_4 sample: one dense diagonalisation per fermion-parity block.

H conserves fermion parity, so it is block diagonal with two blocks of dimension 2^(N/2 - 1).  For
N mod 8 in {2, 6} the blocks are isospectral; with `diagonalise_isospectral_odd=false` the odd block
is then copied from the even one instead of being diagonalised (half the cost at large N).
Returns `(E_even, E_odd, second_moment, odd_computed)`; `second_moment` is Tr H^2 / dim.
"""
function block_spectra(N::Integer, seed::Integer; diagonalise_isospectral_odd::Bool=true)
    model = syk(N; seed=seed)
    E_even = eigvals(Hermitian(matrix(model, 0)))
    if diagonalise_isospectral_odd || !rmt_class(N).isospectral_blocks
        E_odd = eigvals(Hermitian(matrix(model, 1)))
        return (E_even = E_even, E_odd = E_odd, second_moment = second_moment(model), odd_computed = true)
    end
    return (E_even = E_even, E_odd = copy(E_even), second_moment = second_moment(model), odd_computed = false)
end

# ------------------------------------------------------------------ cached spectra of many samples
spectra_path(N::Integer) = data_path("syk_spectra_N$(N).jls")

"""
    load_spectra(N)

All samples cached in `syk_spectra_N{N}.jls`, or `nothing` if there is no valid cache.  A cache is
valid only if it holds the seeds seed_of(N, 0), seed_of(N, 1), ... in this order.

The result is a named tuple `(N, seeds, E_even, E_odd, odd_computed, second_moment, seconds)`;
`E_even[s]` and `E_odd[s]` are the ascending eigenvalues of the two blocks of entry `s`.
"""
function load_spectra(N::Integer)
    path = spectra_path(N)
    isfile(path) || return nothing
    d = deserialize(path)
    n = length(d.seeds)
    if d.N != N || d.seeds != [seed_of(N, s) for s in 0:n-1]
        println("warning: ", basename(path), " does not hold the seeds seed_of($(N), 0..$(n - 1)); ignoring it")
        return nothing
    end
    return d
end

"The first n samples of a spectra tuple."
function first_samples(d, n::Integer)
    return (N = d.N, seeds = d.seeds[1:n], E_even = d.E_even[1:n], E_odd = d.E_odd[1:n],
            odd_computed = d.odd_computed[1:n], second_moment = d.second_moment[1:n], seconds = d.seconds)
end

function save_spectra(d)
    mkpath(DATA[])
    serialize(spectra_path(d.N), d)
    return d
end

"""
    spectra(N, n_samples; isospectral_odd_up_to=22, checkpoint_seconds=60.0, verbose=true)

Exact parity-block spectra of disorder samples 0 ... n_samples-1 at size N (cached and resumable).

Samples already in the cache are reused, missing ones are computed and appended; the file is
rewritten at least every `checkpoint_seconds`, so a killed run resumes where it stopped.
For N mod 8 in {2, 6} the odd block is diagonalised for N <= isospectral_odd_up_to, and for larger N
only for sample 0 (which checks the isospectrality); otherwise it is a copy of the even block.
"""
function spectra(N::Integer, n_samples::Integer; isospectral_odd_up_to::Integer=22,
                 checkpoint_seconds::Real=60.0, verbose::Bool=true)
    cached = load_spectra(N)
    have = cached === nothing ? 0 : length(cached.seeds)
    if have >= n_samples
        return first_samples(cached, n_samples)
    end
    seeds = cached === nothing ? Int[] : copy(cached.seeds)
    E_even = cached === nothing ? Vector{Float64}[] : copy(cached.E_even)
    E_odd = cached === nothing ? Vector{Float64}[] : copy(cached.E_odd)
    odd_computed = cached === nothing ? Bool[] : copy(cached.odd_computed)
    moments = cached === nothing ? Float64[] : copy(cached.second_moment)
    seconds = cached === nothing ? 0.0 : cached.seconds
    last_write = time()
    for s in have:n_samples-1
        t0 = time()
        seed = seed_of(N, s)
        r = block_spectra(N, seed; diagonalise_isospectral_odd=(N <= isospectral_odd_up_to || s == 0))
        push!(seeds, seed)
        push!(E_even, r.E_even)
        push!(E_odd, r.E_odd)
        push!(odd_computed, r.odd_computed)
        push!(moments, r.second_moment)
        seconds += time() - t0
        if s + 1 < n_samples && time() - last_write > checkpoint_seconds
            save_spectra((N = Int(N), seeds = seeds, E_even = E_even, E_odd = E_odd, odd_computed = odd_computed,
                          second_moment = moments, seconds = seconds))
            last_write = time()
            verbose && @printf("  N=%d: %d/%d samples (%.0f s), checkpoint written\n", N, s + 1, n_samples, seconds)
        end
    end
    out = save_spectra((N = Int(N), seeds = seeds, E_even = E_even, E_odd = E_odd, odd_computed = odd_computed,
                        second_moment = moments, seconds = seconds))
    verbose && @printf("  N=%d: %d samples (%d new), block dim %d, %.1f s -> %s\n", N, n_samples, n_samples - have,
                       length(E_even[1]), seconds, basename(spectra_path(N)))
    return out
end

"Sorted spectrum of H (both parity blocks) of entry `s` (from 1)."
full_spectrum(d, s::Integer) = sort(vcat(d.E_even[s], d.E_odd[s]))

"""
    averaged_thermodynamics(full_spectra, betas, N)

Canonical E/N, S/N and C/N at each beta, averaged over disorder samples (average of the per-sample
values, i.e. quenched), with standard errors of the mean (NaN for a single sample).
"""
function averaged_thermodynamics(full_spectra, betas, N::Integer)
    per_sample = [thermodynamics(E, betas, N) for E in full_spectra]
    n = length(per_sample)
    nb = length(per_sample[1].beta)
    function mean_and_sem(key::Symbol)
        table = [getfield(per_sample[s], key)[k] for k in 1:nb, s in 1:n]         # (beta, sample)
        m = vec(mean(table, dims=2))
        e = n > 1 ? vec(std(table, dims=2)) ./ sqrt(n) : fill(NaN, nb)
        return m, e
    end
    E, E_err = mean_and_sem(:E)
    S, S_err = mean_and_sem(:S)
    C, C_err = mean_and_sem(:C)
    return (beta = per_sample[1].beta, samples = n, E = E, S = S, C = C, E_err = E_err, S_err = S_err, C_err = C_err)
end

# ------------------------------------------------------------------ exact disorder averages
"<Tr H^2 / dim> / N for SYK_4 with <J^2> = 3! J^2 / N^3:  (N-1)(N-2)(N-3) / (64 N^3)  ->  1/64."
mean_second_moment_exact(N::Integer) = (N - 1) * (N - 2) * (N - 3) / (64.0 * N^3)

"""
    eta_commute(N, q=4)

Average sign from commuting two random q-body terms that share k Majoranas (even q):
eta_N = sum_k (-1)^k C(q,k) C(N-q,q-k) / C(N,q).  Wick for Gaussian J: <m4>/<m2>^2 = 2 + eta_N.
"""
eta_commute(N::Integer, q::Integer=4) = sum((-1)^k * binomial(q, k) * binomial(N - q, q - k) for k in 0:q) / binomial(N, q)

end # module
