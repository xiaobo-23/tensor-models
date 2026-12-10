# 03 - Dense exact diagonalisation of SYK_4 at N = 28.  Julia version of code/03_ed_n28.py.
#
# N mod 8 = 4 (GSE): the two parity blocks (dimension 8192 each) are not related by symmetry, so both are
# diagonalised.  Only 2 disorder samples: one 8192 x 8192 complex Hermitian matrix takes 1.07 GB (plus the
# LAPACK work space).  Writes data_julia/syk_spectra_N28.jls (same format as 02_ed_spectra.jl).
#
#     julia 03_ed_n28.jl

isdefined(@__MODULE__, :SYKLib) || include(joinpath(@__DIR__, "syklib.jl"))
using .TMCore
using .SYKLib
using Printf

const N28 = 28
const N28_SAMPLES = 2                 # run plan (raise to scale up; cached samples are reused and extended)

function main_n28()
    check_threads()
    d = spectra(N28, N28_SAMPLES)
    for s in 1:N28_SAMPLES
        E = full_spectrum(d, s)
        @printf("N=%d sample %d: E0/N = %.6f, Tr H^2/(dim N) = %.6f\n", N28, s - 1, E[1] / N28, d.second_moment[s] / N28)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_n28()
end
