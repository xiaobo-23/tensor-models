# ktlib.jl -- helpers for the Klebanov-Tarnopolsky (KT) scripts: term counting, U(1)-resolved exact
# diagonalisation with Casimir labels.  Julia version of code/ktlib.py.
#
# Conventions: {psi, psi} = delta, so psi^2 = 1/2, and
#     H = (g/4) sum_{all indices} psi^{a1 b1 c1} psi^{a1 b2 c2} psi^{a2 b1 c2} psi^{a2 b2 c1},
# made traceless by dropping its identity component  (g/16) N1 N2 N3 (N1 - N2 + N3).
#
# Symmetry trick used for every spectrum in this part: order the Majoranas so that psi^{1bc} and psi^{2bc}
# sit on the SAME qubit.  Then the O(N1) generator
#     Q^a_{12} = i sum_{bc} psi^{1bc} psi^{2bc} = -(1/2) sum_{k <= N2 N3} Z_k
# is diagonal, H is block diagonal in its eigenvalue q = popcount(s & mask) - N2 N3 / 2, and every block is
# small enough for dense diagonalisation.  The three quadratic Casimirs commute with Q^a_{12} as well.
#
# Labels start at 1: psi^{abc} with a, b, c = 1..N (Python: 0..N-1), so Q^a_{12} here is Q^a_{01} there.

isdefined(@__MODULE__, :TMCore) || include(joinpath(@__DIR__, "..", "..", "common", "julia", "TMCore.jl"))

module KTLib

using LinearAlgebra
using SparseArrays
using Printf
using Serialization
using ..TMCore

export KT_DATA, kt_data_path, kt_save_result, kt_load_result, kt_has_result, rounded,
       tetra_tuples, tetra_fields, klein_images, distinct_terms_formula, constant_formula, moment_ratio,
       cartan_order, SectorED, sectors, sector_indices, block, solve, spin_from_casimir, group_levels

# ----------------------------------------------------------------------------------- output
const PART = dirname(@__DIR__)                               # .../02_kt
const KT_DATA = Ref(get(ENV, "KT_DATA_DIR", joinpath(PART, "data_julia")))

kt_data_path(name::AbstractString) = joinpath(KT_DATA[], name)

"Save a result under `name`: `name.jls` (read back by later scripts) and `name.json` (for reading)."
function kt_save_result(name::AbstractString, obj)
    mkpath(KT_DATA[])
    serialize(kt_data_path(name * ".jls"), obj)
    write_json(kt_data_path(name * ".json"), obj)
    return kt_data_path(name * ".json")
end

kt_load_result(name::AbstractString) = deserialize(kt_data_path(name * ".jls"))
kt_has_result(name::AbstractString) = isfile(kt_data_path(name * ".jls"))

"Round to `digits` decimals; adding 0.0 turns -0.0 into 0.0, so rounded values can be dictionary keys."
rounded(x::Real, digits::Integer) = round(x; digits=digits) + 0.0

# ----------------------------------------------------------------------------------- counting
"All N1^2 N2^2 N3^2 index tuples (a1, a2, b1, b2, c1, c2) of the raw tetrahedral sum."
function tetra_tuples(ranks)
    N1, N2, N3 = kt_ranks(ranks)
    return [(a1, a2, b1, b2, c1, c2) for a1 in 1:N1 for a2 in 1:N1 for b1 in 1:N2 for b2 in 1:N2
            for c1 in 1:N3 for c2 in 1:N3]
end

"The four fields of one raw term: every pair shares exactly one index (tetrahedron)."
tetra_fields(t) = ((t[1], t[3], t[5]), (t[1], t[4], t[6]), (t[2], t[3], t[6]), (t[2], t[4], t[5]))

"Images of a tuple under the Klein four-group {e, s_ab, s_ac, s_bc}; s_xy swaps x1<->x2 and y1<->y2."
klein_images(t) = [t, (t[2], t[1], t[4], t[3], t[5], t[6]), (t[2], t[1], t[3], t[4], t[6], t[5]),
                   (t[1], t[2], t[4], t[3], t[6], t[5])]

"Distinct quartic monomials: tuples with at most one coincidence (a1=a2, b1=b2 or c1=c2), divided by 4."
function distinct_terms_formula(ranks)
    N1, N2, N3 = kt_ranks(ranks)
    m1, m2, m3 = N1 - 1, N2 - 1, N3 - 1
    return div(N1 * N2 * N3 * (m1 * m2 * m3 + m1 * m2 + m1 * m3 + m2 * m3), 4)
end

"Identity component Tr H_raw / dim = (g/16) N1 N2 N3 (N1 - N2 + N3)."
function constant_formula(ranks; g::Real=1.0)
    N1, N2, N3 = kt_ranks(ranks)
    return g * N1 * N2 * N3 * (N1 - N2 + N3) / 16.0
end

"""
[Tr H^2 / (dim N_maj)] / (J^2/64) with J^2 = g^2 N1 N2 N3: each distinct monomial has coefficient +-g and
square 1/16, so the ratio is 4 * (#distinct) / (N1 N2 N3)^2 -> 1 at large N.
"""
function moment_ratio(ranks)
    N1, N2, N3 = kt_ranks(ranks)
    return 4 * distinct_terms_formula(ranks) / (N1 * N2 * N3)^2
end

# ----------------------------------------------------------------------------------- U(1)-resolved ED
"""
    cartan_order(ranks)

Permutation old Majorana label -> new label that puts psi^{1bc} and psi^{2bc} on the same qubit
k = (b-1) N3 + c (labels 2k-1 and 2k); the Majoranas with a >= 3 follow.
"""
function cartan_order(ranks)
    N1, N2, N3 = kt_ranks(ranks)
    perm = zeros(Int, N1 * N2 * N3)
    last_used = 2 * N2 * N3
    for a in 1:N1, b in 1:N2, c in 1:N3
        old = kt_index(a, b, c, N2, N3)
        k = (b - 1) * N3 + c
        if a == 1
            perm[old] = 2 * k - 1
        elseif a == 2
            perm[old] = 2 * k
        else
            last_used += 1
            perm[old] = last_used
        end
    end
    return perm
end

"""
    SectorED(ranks; g=1.0, parity=0)

KT Hamiltonian (traceless) and the three quadratic Casimirs, block diagonal in Q^a_{12}.

The Hilbert space is one parity block of the Jordan-Wigner Fock space (one spectator Majorana is appended
when N1 N2 N3 is odd), i.e. for parity 0 the irreducible representation of dimension 2^floor(N_maj / 2).
`charge2[i]` is 2 q of basis state i (q may be half-integer); `casimirs` holds C_a, C_b, C_c (`nothing`
for a factor O(1)).
"""
struct SectorED
    ranks::NTuple{3,Int}
    g::Float64
    parity::Int
    model::Model
    perm::Vector{Int}
    nq::Int
    basis::Vector{Int}
    H::SparseMatrixCSC{ComplexF64,Int}
    casimirs::Vector{Union{Nothing,SparseMatrixCSC{ComplexF64,Int}}}
    charge2::Vector{Int}
end

function SectorED(ranks; g::Real=1.0, parity::Integer=0)
    r = kt_ranks(ranks)
    perm = cartan_order(r)
    model = kt(r; g=g, perm=perm)
    nq = model.n_qubits
    H = sparse_block(model.pauli, nq, parity)
    casimirs = Union{Nothing,SparseMatrixCSC{ComplexF64,Int}}[]
    for (grp, rank) in zip((:a, :b, :c), r)
        if rank >= 2
            terms = permute_terms(casimir_terms(r, grp), perm)
            push!(casimirs, sparse_block(pauli_sum(terms), nq, parity))      # the constant of C stays in
        else
            push!(casimirs, nothing)                                         # O(1): no generators, C = 0
        end
    end
    basis = basis_states(nq, parity)
    npair = r[2] * r[3]
    mask = (1 << npair) - 1
    charge2 = [2 * count_ones(s & mask) - npair for s in basis]
    return SectorED(r, Float64(g), Int(parity), model, perm, nq, basis, H, casimirs, charge2)
end

Base.size(s::SectorED) = (length(s.basis), length(s.basis))

"The values of 2 q that occur, ascending."
sectors(s::SectorED) = sort(unique(s.charge2))

"Positions of the basis states with charge 2 q = `two_q`."
sector_indices(s::SectorED, two_q::Integer) = findall(==(two_q), s.charge2)

"""
    block(s, op, two_q)

Dense block of the sparse operator `op` in the sector 2 q = `two_q`, after checking that `op` does not
connect this sector to any other.
"""
function block(s::SectorED, op::SparseMatrixCSC, two_q::Integer)
    idx = sector_indices(s, two_q)
    rows, _, vals = findnz(op[:, idx])
    for t in eachindex(vals)
        if abs(vals[t]) > 1e-12 && s.charge2[rows[t]] != two_q
            error("operator does not conserve Q^a_12")
        end
    end
    return Matrix(op[idx, idx])
end

"""
    solve(s; labels=true, eps=(0.0137, 0.0061, 0.0029))

Eigenvalues of H in every Q^a_{12} sector.  With `labels=true`, H + sum_x eps_x C_x is diagonalised
instead (all four operators commute), so that every eigenvector has definite Casimirs; then <H> and
<C_x> are read off.  Returns a matrix with one row (E, q, C_a, C_b, C_c) per state (NaN labels if
`labels=false`).
"""
function solve(s::SectorED; labels::Bool=true, eps=(0.0137, 0.0061, 0.0029))
    rows = NTuple{5,Float64}[]
    for two_q in sectors(s)
        Hb = block(s, s.H, two_q)
        if !labels
            for e in eigvals(Hermitian(Hb))
                push!(rows, (e, two_q / 2, NaN, NaN, NaN))
            end
            continue
        end
        Cb = [C === nothing ? nothing : block(s, C, two_q) for C in s.casimirs]
        A = copy(Hb)
        for (e_x, C) in zip(eps, Cb)
            if C !== nothing
                A .+= e_x .* C
            end
        end
        V = eigen(Hermitian(A)).vectors
        expectation(M) = vec(real.(sum(conj.(V) .* (M * V), dims=1)))      # <v_k| M |v_k> for every column k
        E = expectation(Hb)
        cas = [C === nothing ? zeros(length(E)) : expectation(C) for C in Cb]
        for k in eachindex(E)
            push!(rows, (E[k], two_q / 2, cas[1][k], cas[2][k], cas[3][k]))
        end
    end
    return [rows[i][j] for i in 1:length(rows), j in 1:5]
end

"j from C = j(j+1) (SO(3)/SU(2) normalisation of the KT generators)."
spin_from_casimir(C::Real) = 0.5 * (sqrt(1.0 + 4.0 * C) - 1.0)

"""
    group_levels(rows; tol=1e-7)

Collapse eigen-rows (E, q, Ca, Cb, Cc) into multiplets: a dictionary (E, Ca, Cb, Cc) => degeneracy, with
E rounded to multiples of `tol` and the Casimirs to 6 decimals.
"""
function group_levels(rows::AbstractMatrix; tol::Real=1e-7)
    counts = Dict{NTuple{4,Float64},Int}()
    for i in axes(rows, 1)
        key = (round(rows[i, 1] / tol) * tol + 0.0, rounded(rows[i, 3], 6), rounded(rows[i, 4], 6), rounded(rows[i, 5], 6))
        counts[key] = get(counts, key, 0) + 1
    end
    return counts
end

end # module
