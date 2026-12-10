# 01 - Majoranas as Pauli strings, the N = 4 worked example, and the normalisation of SYK_4.
# Julia version of code/01_majorana_basics.py (without the figure).
#
# * Jordan-Wigner: chi_{2k-1} = Z_1 ... Z_{k-1} X_k / sqrt 2,  chi_{2k} = Z_1 ... Z_{k-1} Y_k / sqrt 2
# * checks (N = 8): {chi_i, chi_j} = delta_ij, P = prod_k (-2i chi_{2k-1} chi_{2k}) = diag((-1)^popcount), [H, P] = 0
# * N = 4: H = J_1234 chi_1 chi_2 chi_3 chi_4 = -(J_1234 / 4) P, so E = -J_1234/4 (even) and +J_1234/4 (odd)
# * counting: C(N, 4) quartic terms and their Pauli weights for N = 8 ... 32
# * Tr H^2 / (dim N) over 200 disorder samples versus its exact average (N-1)(N-2)(N-3) / (64 N^3)
#
#     julia 01_majorana_basics.jl          writes data_julia/syk_basics.json
#
# Labels start at 1 here: chi_i of this file is chi_{i-1} of the Python file, qubit k is qubit k-1.

isdefined(@__MODULE__, :SYKLib) || include(joinpath(@__DIR__, "syklib.jl"))
using .TMCore
using .SYKLib
using LinearAlgebra
using Statistics
using Printf

const WORKED_PRODUCTS = ((4, (1, 2)), (4, (1, 2, 3, 4)), (8, (1, 3, 5, 7)), (8, (2, 4, 5, 8)))   # (N, Majorana labels)
const COUNTING_SIZES = (8, 12, 16, 20, 24, 28, 32)
const SECOND_MOMENT_SIZES = (8:2:32..., 40, 48, 56, 64)
const SECOND_MOMENT_SAMPLES = 200

"Write c X^x Z^z as (coefficient, \"Z1 Y2 ...\"), using X_k Z_k = -i Y_k on each qubit."
function pauli_label(p::PauliString, nq::Integer)
    ops = String[]
    coef = p.c
    for k in 1:nq
        has_x = (p.x >> (k - 1)) & 1 == 1
        has_z = (p.z >> (k - 1)) & 1 == 1
        if has_x && has_z
            push!(ops, "Y$(k)")
            coef *= -im
        elseif has_x
            push!(ops, "X$(k)")
        elseif has_z
            push!(ops, "Z$(k)")
        end
    end
    return coef, isempty(ops) ? "1" : join(ops, " ")
end

"Short text for a real, imaginary or general complex coefficient."
function format_coefficient(c::Number)
    abs(imag(c)) < 1e-12 && return @sprintf("%+.4g", real(c))
    abs(real(c)) < 1e-12 && return @sprintf("%+.4gi", imag(c))
    return @sprintf("%.4g%+.4gi", real(c), imag(c))
end

"Pauli strings of a few Majorana products, and the spectrum of the N = 4 model."
function worked_examples()
    examples = []
    for (n_maj, idx) in WORKED_PRODUCTS
        coef, label = pauli_label(monomial(idx), n_qubits(n_maj))
        key = join(["chi$(i)" for i in idx], " ")
        push!(examples, (product = key, n_maj = n_maj, coef = format_coefficient(coef), pauli = label))
        @printf("  %-20s = %s %s\n", key, format_coefficient(coef), label)
    end
    # N = 4 has a single term:  H = J1234 chi1 chi2 chi3 chi4 = -(J1234/4) Z1 Z2 = -(J1234/4) P
    model = syk(4; seed=1)
    J1234 = model.terms[1][1]
    E_even = eigvals(Hermitian(matrix(model, 0)))
    E_odd = eigvals(Hermitian(matrix(model, 1)))
    println("  N=4 SYK (seed 1): J1234 = ", round(J1234; digits=4), "; even block ", round.(E_even; digits=4),
            ", odd block ", round.(E_odd; digits=4), "  (= -/+ J1234/4)")
    return (products = examples, N4_model = (J1234 = J1234, E_even = E_even, E_odd = E_odd, predicted_even = -J1234 / 4))
end

"""
Largest deviations (all should be ~1e-16) from
{chi_i, chi_j} = delta_ij,  P = prod_k (-2i chi_{2k-1} chi_{2k}) = diag((-1)^popcount)  and  [H, P] = 0.
"""
function clifford_checks(n_maj::Integer=8)
    nq = n_qubits(n_maj)
    dim = 1 << nq
    chi = [dense_full(majorana_pauli(i), nq) for i in 1:n_maj]
    eye = Matrix{ComplexF64}(I, dim, dim)
    anticommutator_err = maximum(maximum(abs.(chi[i] * chi[j] + chi[j] * chi[i] - (i == j) * eye))
                                 for i in 1:n_maj, j in 1:n_maj)
    P = copy(eye)
    for k in 1:nq
        P = P * (-2im * chi[2*k-1] * chi[2*k])
    end
    parity_signs = [1.0 - 2.0 * (count_ones(s) % 2) for s in 0:dim-1]
    parity_err = maximum(abs.(P - Diagonal(parity_signs)))               # whole matrix: P must also be diagonal
    H = dense_full(syk(n_maj; seed=1).pauli, nq)
    commutator = maximum(abs.(H * P - P * H))
    @printf("  N=%d: max |{chi_i,chi_j} - delta_ij| = %.1e, max |P - diag((-1)^popcount)| = %.1e, max |[H,P]| = %.1e\n",
            n_maj, anticommutator_err, parity_err, commutator)
    return (n_maj = n_maj, anticommutator_err = anticommutator_err, parity_err = parity_err, H_P_commutator = commutator)
end

"""
Hilbert-space sizes, number C(N, 4) of quartic terms, and Pauli weights (number of qubits on which the
Jordan-Wigner image of a quartic term acts non-trivially).
"""
function counting(sizes=COUNTING_SIZES)
    rows = []
    for N in sizes
        weights = Int[]
        for i in 1:N, j in i+1:N, k in j+1:N, l in k+1:N
            p = monomial((i, j, k, l))
            push!(weights, count_ones(p.x | p.z))
        end
        push!(rows, (N = N, qubits = div(N, 2), dim = 2^div(N, 2), parity_block = 2^(div(N, 2) - 1),
                     terms = binomial(N, 4), pauli_weight_mean = mean(weights), pauli_weight_max = maximum(weights)))
        @printf("  N=%2d: %2d qubits, dim %6d, C(N,4) = %6d terms, Pauli weight mean %.2f max %d\n",
                N, div(N, 2), 2^div(N, 2), binomial(N, 4), mean(weights), maximum(weights))
    end
    return rows
end

"""
Tr H^2 / (dim N) for `samples` disorder samples at each N, against the exact disorder average.

(chi_i chi_j chi_k chi_l)^2 = 1/16 and distinct quartic terms are trace-orthogonal, so Tr H^2 / dim =
sum J_ijkl^2 / 16, whose average is C(N,4) (3!/N^3) / 16 = N (N-1)(N-2)(N-3) / (64 N^3).  For N <= 14 the
last sample is also checked against the Pauli-string form of the full model.
"""
function second_moment_table(sizes=SECOND_MOMENT_SIZES, samples::Integer=SECOND_MOMENT_SAMPLES)
    rows = []
    for N in sizes
        vals = [sum(abs2, syk_couplings(N, second_moment_seed(N, s))) / 16 / N for s in 0:samples-1]
        if N <= 14
            model = syk(N; seed=second_moment_seed(N, samples - 1))
            @assert abs(second_moment(model) / N - vals[end]) < 1e-14
        end
        push!(rows, (N = N, mean = mean(vals), std = std(vals), exact = mean_second_moment_exact(N)))
    end
    return rows
end

function main_basics()
    println("worked examples (Jordan-Wigner, chi_{2k-1} = Z_<k X_k / sqrt2, chi_{2k} = Z_<k Y_k / sqrt2):")
    examples = worked_examples()
    println("Clifford algebra and parity:")
    clifford = clifford_checks(8)
    println("counting:")
    counts = counting()
    moments = second_moment_table()
    println("Tr H^2 / (dim N) over disorder:")
    for r in moments
        if r.N in (8, 16, 24, 32)
            @printf("  N=%2d: mean %.6f, sample s.d. %.6f;  exact average %.6f  (large N: 1/64 = %.6f)\n",
                    r.N, r.mean, r.std, r.exact, 1 / 64)
        end
    end
    path = save_result("syk_basics", (examples = examples, clifford = clifford, counting = counts, second_moment = moments))
    println("wrote ", path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_basics()
end
