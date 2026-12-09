"""
    FiniteN

Exact diagonalisation of the SYK, Klebanov-Tarnopolsky (KT) and Gurau-Witten (GW) Hamiltonians at
small size: thermal G(tau), energy and entropy, to compare with the large-N Schwinger-Dyson
solution.  Julia port of `finite_n.py`.

All three models are written with Majoranas {chi_a, chi_b} = delta_ab and normalised so that the
leading large-N self-energy is Sigma = J^2 G^3 with the same J:

    SYK   N Majoranas       H = sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l,   <J_ijkl^2> = 6 J^2 / N^3
    KT    N^3 Majoranas     H = (g/4) psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1},   g = J / N^(3/2)
    GW    4 n^3 Majoranas   H = g sum psi_0^{a01 a02 a03} psi_1^{a01 a12 a13} psi_2^{a02 a12 a23} psi_3^{a03 a13 a23},
                                                                                          g = J / n^(3/2)

(constant terms of the KT Hamiltonian, from index coincidences, are dropped: H is traceless).

Index conventions.  Majorana labels in `terms` run from 1.  For KT the label of psi^{abc} is
(a-1) N^2 + (b-1) N + c with a, b, c = 1..N.  For GW the label of psi_col^{ijk} is
col n^3 + (i-1) n^2 + (j-1) n + k with col = 0..3 and i, j, k = 1..n.  Jordan-Wigner slots and qubit
numbers are counted from 0, with qubit 0 the most significant bit of the basis-state number.

Symmetry is used to make the diagonalisation cheap.  The Majoranas are placed in the Jordan-Wigner
string so that some symmetry generators are diagonal in the occupation basis:

    SYK : fermion parity;
    KT  : the SO(2) rotation of the first index in its (1,2) plane becomes a particle number, and
          the rotations by pi of the second and third index become parities of qubit subsets;
    GW  : two SO(2) charges become particle numbers and four reflections become parities.

`diagonalize` checks that H is block diagonal in the resulting sectors before using them.
"""
module FiniteN

using LinearAlgebra
using SparseArrays
using Random

export Model, Block, perm_sign, syk_model, kt_terms, kt_model, gw_terms, gw_model,
       majorana_operators, hamiltonian, diagonalize, ground_energy, ed_thermodynamics, two_point

const SpMat = SparseMatrixCSC{ComplexF64,Int}

const PAULI_I = sparse([1, 2], [1, 2], ComplexF64[1, 1], 2, 2)
const PAULI_X = sparse([1, 2], [2, 1], ComplexF64[1, 1], 2, 2)
const PAULI_Y = sparse([1, 2], [2, 1], ComplexF64[-im, im], 2, 2)      # [0 -i; i 0]
const PAULI_Z = sparse([1, 2], [1, 2], ComplexF64[1, -1], 2, 2)

"""
A model: `H = sum_t coeffs[t] chi_i chi_j chi_k chi_l` with `(i, j, k, l) = terms[t]`, `i < j < k < l`.

`slot[m]` is the Jordan-Wigner position (from 0) of Majorana `m`.  `sectors` lists conserved
quantities that are diagonal in the occupation basis: `(:number, qubits)` or `(:parity, qubits)`,
with qubits counted from 0.  `dense` selects a dense or a sparse Hamiltonian matrix.
"""
struct Model
    name::String
    n_majorana::Int
    terms::Vector{NTuple{4,Int}}
    coeffs::Vector{Float64}
    slot::Vector{Int}
    sectors::Vector{Tuple{Symbol,Vector{Int}}}
    dense::Bool
end

"One symmetry sector: basis states `idx`, eigenvalues `E` (ascending) and eigenvectors `V` (columns)."
struct Block
    idx::Vector{Int}
    E::Vector{Float64}
    V::Matrix{ComplexF64}
end

"Sign of the permutation that sorts `seq` (the sign picked up by reordering fermions)."
function perm_sign(seq)
    s = 1
    for i in 1:length(seq), j in i+1:length(seq)
        if seq[i] > seq[j]
            s = -s
        end
    end
    return s
end

function sorted_tuple(ms::NTuple{4,Int})
    v = sort(collect(ms))
    return (v[1], v[2], v[3], v[4])
end


# ----------------------------------------------------------------------------- the three models
"""
    syk_model(N; J=1.0, seed=0)

One disorder realisation of SYK with N Majoranas (N even), Gaussian couplings of variance 6 J^2 / N^3.
"""
function syk_model(N::Integer; J::Real=1.0, seed::Integer=0)
    rng = MersenneTwister(seed)
    terms = NTuple{4,Int}[]
    for i in 1:N, j in i+1:N, k in j+1:N, l in k+1:N
        push!(terms, (i, j, k, l))
    end
    coeffs = sqrt(6.0 * J^2 / N^3) .* randn(rng, length(terms))
    sectors = Tuple{Symbol,Vector{Int}}[(:parity, collect(0:div(N, 2)-1))]
    return Model("SYK N=$(N)", N, terms, coeffs, collect(0:N-1), sectors, true)
end

"""
    kt_terms(N; g=1.0)

The distinct four-fermion terms of the Klebanov-Tarnopolsky Hamiltonian
`(g/4) sum psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1}`.

Returns `(terms, coeffs)`: sorted label quadruples and their coefficients, each +g or -g.  There
are `N^3 (N-1)^2 (N+2) / 4` of them.  Index choices in which a fermion repeats are constants and
are dropped.
"""
function kt_terms(N::Integer; g::Real=1.0)
    label(a, b, c) = (a - 1) * N^2 + (b - 1) * N + c                 # (a, b, c) -> 1 .. N^3
    acc = Dict{NTuple{4,Int},Int}()
    for a1 in 1:N, a2 in 1:N, b1 in 1:N, b2 in 1:N, c1 in 1:N, c2 in 1:N
        ms = (label(a1, b1, c1), label(a1, b2, c2), label(a2, b1, c2), label(a2, b2, c1))
        if length(unique(ms)) == 4                                   # a repeated fermion gives a constant
            key = sorted_tuple(ms)
            acc[key] = get(acc, key, 0) + perm_sign(ms)              # reorder, with the fermionic sign
        end
    end
    terms = sort([key for (key, mult) in acc if mult != 0])
    coeffs = [acc[key] * g / 4 for key in terms]
    return terms, coeffs
end

"""
    kt_model(N; J=1.0)

Klebanov-Tarnopolsky O(N)^3 model with `g = J / N^(3/2)`.
"""
function kt_model(N::Integer; J::Real=1.0)
    label(a, b, c) = (a - 1) * N^2 + (b - 1) * N + c
    terms, coeffs = kt_terms(N; g=J / N^1.5)
    # Jordan-Wigner order: pair (1,b,c) with (2,b,c); then the a >= 3 Majoranas, pairing (a,1,c),(a,2,c).
    order = Int[]
    for b in 1:N, c in 1:N, a in 1:2
        push!(order, label(a, b, c))
    end
    for a in 3:N, c in 1:N, b in 1:2
        push!(order, label(a, b, c))
    end
    for a in 3:N, b in 3:N, c in 1:N
        push!(order, label(a, b, c))
    end
    slot = zeros(Int, N^3)
    for (position, m) in enumerate(order)
        slot[m] = position - 1
    end
    qubit(a, b, c) = div(slot[label(a, b, c)], 2)
    sectors = Tuple{Symbol,Vector{Int}}[(:number, collect(0:N*N-1))]
    if N == 3        # rotations by pi in the (1,2) plane of the b index and of the c index
        qb = Int[]
        for a in 1:N, b in 1:2, c in 1:N
            push!(qb, qubit(a, b, c))
        end
        push!(sectors, (:parity, sort(unique(qb))))
        qc = Int[]
        for a in 1:N, b in 1:N, c in 1:2
            push!(qc, qubit(a, b, c))
        end
        push!(sectors, (:parity, sort(unique(qc))))
    end
    return Model("KT N=$(N)", N^3, terms, coeffs, slot, sectors, false)
end

"""
    gw_terms(n; g=1.0)

The terms of the Gurau-Witten Hamiltonian with 4 colours.  The index triples of the colours 0..3
are (a01,a02,a03), (a01,a12,a13), (a02,a12,a23), (a03,a13,a23): every pair of colours shares one index.
"""
function gw_terms(n::Integer; g::Real=1.0)
    label(col, i, j, k) = col * n^3 + (i - 1) * n^2 + (j - 1) * n + k
    terms = NTuple{4,Int}[]
    coeffs = Float64[]
    for a01 in 1:n, a02 in 1:n, a03 in 1:n, a12 in 1:n, a13 in 1:n, a23 in 1:n
        ms = (label(0, a01, a02, a03), label(1, a01, a12, a13), label(2, a02, a12, a23), label(3, a03, a13, a23))
        push!(terms, sorted_tuple(ms))
        push!(coeffs, g * perm_sign(ms))
    end
    return terms, coeffs
end

"""
    gw_model(n; J=1.0)

Gurau-Witten model with `g = J / n^(3/2)`.  Symmetry sectors are set up for n = 2.
"""
function gw_model(n::Integer; J::Real=1.0)
    label(col, i, j, k) = col * n^3 + (i - 1) * n^2 + (j - 1) * n + k
    terms, coeffs = gw_terms(n; g=J / n^1.5)
    slot = collect(0:4*n^3-1)
    qb(col, i, j, k) = div(slot[label(col, i, j, k)], 2)             # qubit (from 0) that hosts this Majorana
    sectors = Tuple{Symbol,Vector{Int}}[]
    if n == 2
        # pair colours 0,1 along a01 (their first index) and colours 2,3 along a23 (their third index)
        order = Int[]
        for col in 0:1, j in 1:2, k in 1:2, a in 1:2
            push!(order, label(col, a, j, k))
        end
        for col in 2:3, i in 1:2, j in 1:2, a in 1:2
            push!(order, label(col, i, j, a))
        end
        for (position, m) in enumerate(order)
            slot[m] = position - 1
        end
        push!(sectors, (:number, collect(0:7)))
        push!(sectors, (:number, collect(8:15)))
        push!(sectors, (:parity, [qb(0, 1, 2, 1), qb(0, 1, 2, 2), qb(2, 2, 1, 1), qb(2, 2, 2, 1)]))   # a02 = 2
        push!(sectors, (:parity, [qb(0, 1, 1, 2), qb(0, 1, 2, 2), qb(3, 2, 1, 1), qb(3, 2, 2, 1)]))   # a03 = 2
        push!(sectors, (:parity, [qb(1, 1, 2, 1), qb(1, 1, 2, 2), qb(2, 1, 2, 1), qb(2, 2, 2, 1)]))   # a12 = 2
        push!(sectors, (:parity, [qb(1, 1, 1, 2), qb(1, 1, 2, 2), qb(3, 1, 2, 1), qb(3, 2, 2, 1)]))   # a13 = 2
    end
    return Model("GW n=$(n)", 4 * n^3, terms, coeffs, slot, sectors, false)
end


# ----------------------------------------------------------------------------- Majorana operators
"""
    majorana_operators(n_majorana, slot=0:n_majorana-1)

Sparse `gamma_m` with `gamma_m^2 = 1` and `{gamma_m, gamma_m'} = 2 delta` (so `chi_m = gamma_m / sqrt 2`).
Returns `(gammas, n_qubits)`.

`slot[m]` is the position (from 0) of Majorana `m` in the Jordan-Wigner string: slots 2k and 2k+1
sit on qubit k (qubit 0 = most significant bit) as `Z..Z X_k` and `Z..Z Y_k`.  For an odd number of
Majoranas the last slot is represented by `Z..Z` on all qubits, which gives the irreducible
representation of dimension 2^((n-1)/2).
"""
function majorana_operators(n_majorana::Integer, slot=collect(0:n_majorana-1))
    sort(collect(slot)) == collect(0:n_majorana-1) || throw(ArgumentError("slot must be a permutation of 0:n-1"))
    nq = div(n_majorana, 2)
    by_slot = SpMat[]
    for s in 0:n_majorana-1
        k, y = divrem(s, 2)
        if k == nq                                                   # odd count: the extra Majorana
            push!(by_slot, reduce(kron, fill(PAULI_Z, nq)))
        else
            ops = vcat(fill(PAULI_Z, k), [y == 1 ? PAULI_Y : PAULI_X], fill(PAULI_I, nq - k - 1))
            push!(by_slot, reduce(kron, ops))
        end
    end
    return [by_slot[slot[m]+1] for m in 1:n_majorana], nq
end


# ----------------------------------------------------------------------------- Hamiltonian and its blocks
"""
    hamiltonian(model)

Returns `(H, chi, labels)`: `H` dense or sparse, `chi` the vector of sparse Majorana operators
(`chi^2 = 1/2`), and `labels[s]` the symmetry-sector label of basis state `s`.
"""
function hamiltonian(model::Model)
    gam, nq = majorana_operators(model.n_majorana, model.slot)
    dim = 2^nq
    if model.dense
        H = zeros(ComplexF64, dim, dim)
        pair = Dict{Tuple{Int,Int},SpMat}()
        for ((i, j, k, l), c) in zip(model.terms, model.coeffs)
            A = get!(() -> gam[i] * gam[j], pair, (i, j))
            B = get!(() -> gam[k] * gam[l], pair, (k, l))
            rows, cols, vals = findnz(A * B)
            for t in eachindex(vals)
                H[rows[t], cols[t]] += (c / 4) * vals[t]
            end
        end
    else
        H = spzeros(ComplexF64, dim, dim)
        for ((i, j, k, l), c) in zip(model.terms, model.coeffs)
            H = H + (c / 4) * (gam[i] * gam[j] * gam[k] * gam[l])
        end
        droptol!(H, 1e-13)
    end
    labels = zeros(Int, dim)
    for (kind, qubits) in model.sectors
        for s in 0:dim-1
            occupied = 0
            for k in qubits
                occupied += (s >> (nq - 1 - k)) & 1
            end
            labels[s+1] = labels[s+1] * (length(qubits) + 1) + (kind == :parity ? occupied % 2 : occupied)
        end
    end
    chi = [g / sqrt(2.0) for g in gam]
    return H, chi, labels
end

"""
    diagonalize(H, labels)

Diagonalise `H` sector by sector.  Returns a vector of `Block`.
"""
function diagonalize(H, labels::Vector{Int})
    if issparse(H)
        rows, cols, vals = findnz(H)
        for t in eachindex(vals)
            if abs(vals[t]) > 1e-12 && labels[rows[t]] != labels[cols[t]]
                error("H is not block diagonal in these sectors")
            end
        end
    else
        for j in axes(H, 2), i in axes(H, 1)
            if abs(H[i, j]) > 1e-12 && labels[i] != labels[j]
                error("H is not block diagonal in these sectors")
            end
        end
    end
    blocks = Block[]
    for lab in sort(unique(labels))
        idx = findall(==(lab), labels)
        F = eigen(Hermitian(Matrix(H[idx, idx])))
        push!(blocks, Block(idx, F.values, F.vectors))
    end
    return blocks
end

ground_energy(blocks::Vector{Block}) = minimum(b.E[1] for b in blocks)

"""
    ed_thermodynamics(blocks, n_majorana, temperatures)

`E/N`, `S/N` and `log Z / N` from the spectrum, as a named tuple of vectors `(T, E, S, logZ)`.
For an odd number of Majoranas the irreducible representation has dimension 2^((N-1)/2); log Z is
shifted by (1/2) log 2 so that the infinite-temperature entropy is (N/2) log 2, as for N free Majoranas.
"""
function ed_thermodynamics(blocks::Vector{Block}, n_majorana::Integer, temperatures)
    E_all = reduce(vcat, [b.E for b in blocks])
    E0 = minimum(E_all)
    Ts = collect(Float64, temperatures)
    energy = Float64[]
    entropy = Float64[]
    logZ = Float64[]
    for T in Ts
        w = exp.(-(E_all .- E0) ./ T)
        Z = sum(w)
        E = sum(w .* E_all) / Z
        lz = log(Z) - E0 / T + (isodd(n_majorana) ? 0.5 * log(2.0) : 0.0)
        push!(energy, E / n_majorana)
        push!(logZ, lz / n_majorana)
        push!(entropy, (lz + E / T) / n_majorana)
    end
    return (T = Ts, E = energy, S = entropy, logZ = logZ)
end

"""
    two_point(blocks, chi, betas, x)

`G(tau = x beta) = Tr[e^{-(beta - tau) H} chi e^{-tau H} chi] / Z` for one Majorana operator `chi`.
Returns a matrix of size `(length(betas), length(x))`.
"""
function two_point(blocks::Vector{Block}, chi::SparseMatrixCSC, betas, x)
    xs = collect(Float64, x)
    bs = collect(Float64, betas)
    E0 = ground_energy(blocks)
    G = zeros(length(bs), length(xs))
    block_of = zeros(Int, size(chi, 1))
    for (number, blk) in enumerate(blocks)
        block_of[blk.idx] .= number
    end
    for a in blocks
        rows = chi[a.idx, :]                                          # rows of chi that belong to sector a
        connected = sort(unique(block_of[findnz(rows)[2]]))           # sectors that chi connects to it
        for nb in connected
            b = blocks[nb]
            sub = Matrix(rows[:, b.idx])
            X2 = abs2.(a.V' * (sub * b.V))                            # |<a| chi |b>|^2
            for (n, beta) in enumerate(bs)
                Wa = exp.(-(1 .- xs) .* (beta .* (a.E .- E0))')       # (length(x), dim a)
                Wb = exp.(-xs .* (beta .* (b.E .- E0))')              # (length(x), dim b)
                G[n, :] .+= vec(sum((Wa * X2) .* Wb, dims=2))
            end
        end
    end
    Z = [sum(sum(exp.(-beta .* (blk.E .- E0))) for blk in blocks) for beta in bs]
    return G ./ Z
end

end # module
