# 04 - Ground-state energy of SYK_4 at N = 28 and 30 by sparse Lanczos, several samples.
# Julia version of code/04_lanczos_e0.py (scipy's eigsh is replaced by TMCore.lanczos_lowest).
#
# E0 = lowest eigenvalue over the two parity blocks.  For N mod 8 in {2, 6} (here N = 30) the blocks are
# isospectral, so the even block suffices.  Lanczos finds the lowest eigenvalue but not its degeneracy, so
# degeneracies are counted only from the dense spectra (02, 03).
# Results are saved after every sample in data_julia/syk_lanczos_e0.jls (+ .json); a rerun skips the samples
# already done.
#
#     julia 04_lanczos_e0.jl

isdefined(@__MODULE__, :SYKLib) || include(joinpath(@__DIR__, "syklib.jl"))
using .TMCore
using .SYKLib
using Printf

const PLAN = [28 => 10, 30 => 8]            # N => number of disorder samples (raise to scale up)
const RESULTS = "syk_lanczos_e0"

function main_lanczos(plan=PLAN)
    check_threads()
    results = has_result(RESULTS) ? load_result(RESULTS) : Dict{Int,Vector{Any}}()
    for (N, n_samples) in plan
        rows = get!(results, N, Any[])
        done = Set(row.seed for row in rows)
        blocks = rmt_class(N).isospectral_blocks ? (0,) : (0, 1)
        for s in 0:n_samples-1
            seed = seed_of(N, s)
            seed in done && continue
            t0 = time()
            model = syk(N; seed=seed)
            e0_blocks = [lowest(model; parity=p) for p in blocks]
            e0 = minimum(e0_blocks)
            push!(rows, (seed = seed, E0 = e0, E0_even = e0_blocks[1], E0_blocks = e0_blocks, seconds = time() - t0))
            @printf("  N=%d seed=%d: E0/N = %.6f  (%.0f s)\n", N, seed, e0 / N, time() - t0)
            save_result(RESULTS, results)
        end
    end
    save_result(RESULTS, results)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_lanczos()
end
