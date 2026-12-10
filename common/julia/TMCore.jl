"""
    TMCore

Core routines for exact diagonalisation of Majorana models (SYK, Klebanov-Tarnopolsky), in Julia.

The Python scripts of this repository take these routines from the package `tmcore`
(`<tutorial>/common`), which is not part of the repository.  This file is an independent Julia
implementation of the parts the exact-diagonalisation scripts use.  It was written from the
conventions that the scripts and their tests state, and checked against the stored eigenvalues in
`01_syk/code/data/spectra.npz`.

Conventions

    {chi_i, chi_j} = delta_ij            Majoranas, chi_i^2 = 1/2,  i = 1 .. n_maj   (Python: 0 .. n_maj-1)
    chi_{2k-1} = Z_1 ... Z_{k-1} X_k / sqrt 2
    chi_{2k}   = Z_1 ... Z_{k-1} Y_k / sqrt 2          Jordan-Wigner on qubits k = 1 .. n_qubits
    basis state s = 0 .. 2^n_qubits - 1, qubit k is bit k-1 of s (qubit 1 = least significant bit)
    fermion parity of s = parity of the number of 1 bits

Every operator is stored as a sum of Pauli strings `c X^x Z^z` (bit masks x and z), where
`X^x Z^z |s> = (-1)^popcount(s & z) |s xor x>`.  A product of Majoranas is one such string, so a
Hamiltonian is a short list of strings and its matrix elements never need a matrix product.

Contents: Pauli strings and Majoranas; matrices in a fermion-parity block; the SYK and KT models
and the quadratic Casimirs of KT; spectra, degeneracies, thermodynamics, Lanczos; small CSV/JSON
helpers.
"""
module TMCore

using LinearAlgebra
using SparseArrays
using Printf
using Random

include(joinpath(@__DIR__, "NumpyRandom.jl"))
using .NumpyRandom: numpy_normal

export PauliString, PauliSum, gamma_string, monomial, pauli_sum, majorana_pauli,
       n_qubits, basis_states, dense_block, sparse_block, dense_full,
       Model, QuarticTerm, syk_couplings, syk, kt_index, kt_ranks, kt_terms, kt, casimir_terms,
       permute_terms, kt_distinct_quartic_terms, second_moment, trace_per_dim, irrep_dim, groups, matrix,
       spectrum, unique_levels, thermodynamics, lanczos_lowest, lowest,
       numpy_normal, write_json, write_csv, read_csv


# ============================================================================= Pauli strings
"A Pauli string `c X^x Z^z`.  Bit k-1 of the masks `x`, `z` refers to qubit k."
struct PauliString
    c::ComplexF64
    x::Int
    z::Int
end

"A sum of Pauli strings: `(x, z) => coefficient`."
const PauliSum = Dict{Tuple{Int,Int},ComplexF64}

"""
    gamma_string(i)

`gamma_i = sqrt(2) chi_i` as a Pauli string: `gamma_{2k-1} = Z_{<k} X_k`, `gamma_{2k} = Z_{<k} Y_k`
with `Y = i X Z`.
"""
function gamma_string(i::Integer)
    k = div(i + 1, 2)                                        # the qubit that hosts Majorana i
    bit = 1 << (k - 1)
    return isodd(i) ? PauliString(1.0, bit, bit - 1) : PauliString(1.0im, bit, 2 * bit - 1)
end

"Product of two strings: moving `Z^z1` through `X^x2` gives a sign for every shared qubit."
function Base.:*(a::PauliString, b::PauliString)
    sign = isodd(count_ones(a.z & b.x)) ? -1.0 : 1.0
    return PauliString(sign * a.c * b.c, xor(a.x, b.x), xor(a.z, b.z))
end

"""
    monomial(idx)

The product `chi_{i1} chi_{i2} ...` as one Pauli string.  Indices may repeat (`chi_i^2 = 1/2`
comes out of the string algebra).
"""
function monomial(idx)
    out = PauliString(2.0^(-length(idx) / 2), 0, 0)
    for i in idx
        out = out * gamma_string(i)
    end
    return out
end

"""
    pauli_sum(terms)

`sum_t c_t chi...chi` as a sum of Pauli strings.  `terms` is a list of `(coefficient, indices)`.
Equal strings are added up; the identity has the key `(0, 0)`.
"""
function pauli_sum(terms)
    ps = PauliSum()
    for (c, idx) in terms
        m = monomial(idx)
        key = (m.x, m.z)
        ps[key] = get(ps, key, 0.0im) + c * m.c
    end
    return filter!(p -> abs(p.second) > 1e-14, ps)
end

"The single Majorana `chi_i` as a (one-term) Pauli sum."
function majorana_pauli(i::Integer)
    m = monomial((i,))
    return PauliSum((m.x, m.z) => m.c)
end


# ============================================================================= matrices
"Number of qubits for `n_maj` Majoranas (an odd number is completed by one spectator Majorana)."
n_qubits(n_maj::Integer) = div(n_maj + 1, 2)

"The basis states with the given fermion parity (0 or 1), ascending."
basis_states(nq::Integer, parity::Integer) = [s for s in 0:(1<<nq)-1 if count_ones(s) % 2 == parity]

# pos[s + 1] = position of basis state s in `states`, or 0 if it is not in the list
function position_table(nq::Integer, states::Vector{Int})
    pos = zeros(Int, 1 << nq)
    for (i, s) in enumerate(states)
        pos[s+1] = i
    end
    return pos
end

"""
    dense_block(ps, nq, p_row, p_col=p_row)

Dense matrix of a Pauli sum with rows in parity sector `p_row` and columns in sector `p_col`.
A string maps the column state `s` to the row state `s xor x` with the sign `(-1)^popcount(s & z)`.
"""
function dense_block(ps::PauliSum, nq::Integer, p_row::Integer, p_col::Integer=p_row)
    rows = basis_states(nq, p_row)
    cols = basis_states(nq, p_col)
    pos = position_table(nq, rows)
    M = zeros(ComplexF64, length(rows), length(cols))
    for ((x, z), c) in ps
        for (j, s) in enumerate(cols)
            i = pos[xor(s, x)+1]
            if i != 0
                M[i, j] += isodd(count_ones(s & z)) ? -c : c
            end
        end
    end
    return M
end

"""
    sparse_block(ps, nq, p_row, p_col=p_row)

The same matrix as `dense_block`, in sparse (CSC) form.  It is built column by column: all strings
with the same `x` hit the same row, so their signed coefficients are added first.
"""
function sparse_block(ps::PauliSum, nq::Integer, p_row::Integer, p_col::Integer=p_row)
    rows = basis_states(nq, p_row)
    cols = basis_states(nq, p_col)
    pos = position_table(nq, rows)
    xs = sort(unique([key[1] for key in keys(ps)]))          # the distinct flip masks
    slot = Dict(x => k for (k, x) in enumerate(xs))
    ks = Int[]
    zs = Int[]
    cs = ComplexF64[]
    for ((x, z), c) in ps
        push!(ks, slot[x])
        push!(zs, z)
        push!(cs, c)
    end
    colptr = Vector{Int}(undef, length(cols) + 1)
    rowval = Int[]
    nzval = ComplexF64[]
    vals = zeros(ComplexF64, length(xs))
    for (j, s) in enumerate(cols)
        fill!(vals, 0)
        for t in eachindex(zs)
            vals[ks[t]] += isodd(count_ones(s & zs[t])) ? -cs[t] : cs[t]
        end
        colptr[j] = length(rowval) + 1
        first_entry = length(rowval) + 1
        for (k, x) in enumerate(xs)
            i = pos[xor(s, x)+1]
            if i != 0 && abs(vals[k]) > 1e-14
                push!(rowval, i)
                push!(nzval, vals[k])
            end
        end
        span = first_entry:length(rowval)                    # sort this column by row number
        order = sortperm(rowval[span])
        rowval[span] = rowval[span][order]
        nzval[span] = nzval[span][order]
    end
    colptr[end] = length(rowval) + 1
    return SparseMatrixCSC(length(rows), length(cols), colptr, rowval, nzval)
end

"Dense matrix of a Pauli sum on the full space of `nq` qubits (both parities)."
function dense_full(ps::PauliSum, nq::Integer)
    dim = 1 << nq
    M = zeros(ComplexF64, dim, dim)
    for ((x, z), c) in ps
        for s in 0:dim-1
            M[xor(s, x)+1, s+1] += isodd(count_ones(s & z)) ? -c : c
        end
    end
    return M
end


# ============================================================================= models
"One term of a Hamiltonian: `(coefficient, (i, j, k, l))` stands for `coefficient * chi_i chi_j chi_k chi_l`."
const QuarticTerm = Tuple{Float64,NTuple{4,Int}}

"""
A Majorana Hamiltonian.

- `terms`: the terms as written in the definition of the model (indices may repeat)
- `pauli`: the same operator as a sum of Pauli strings, with the identity removed (traceless H)
- `constant`: the removed identity coefficient, `Tr H_raw / dim`
- `ranks`, `coupling`: for KT the three ranks and g; `(0, 0, 0)` and J for SYK
"""
struct Model
    name::String
    n_maj::Int
    n_qubits::Int
    terms::Vector{QuarticTerm}
    pauli::PauliSum
    constant::Float64
    ranks::NTuple{3,Int}
    coupling::Float64
end

function Model(name::AbstractString, n_maj::Integer, terms::Vector{QuarticTerm};
               ranks::NTuple{3,Int}=(0, 0, 0), coupling::Real=NaN)
    ps = pauli_sum(terms)
    constant = real(pop!(ps, (0, 0), 0.0im))
    return Model(String(name), Int(n_maj), n_qubits(n_maj), terms, ps, constant, ranks, Float64(coupling))
end

"`Tr H^2 / dim` of the traceless Hamiltonian: Pauli strings are orthonormal under `Tr(A' B) / dim`."
second_moment(m::Model) = sum(abs2, values(m.pauli))

"`Tr H_raw / dim`, the constant that was removed."
trace_per_dim(m::Model) = m.constant

"Dimension of the irreducible representation: `2^floor(n_maj / 2)`."
irrep_dim(m::Model) = 1 << div(m.n_maj, 2)

"""
    matrix(model, parity; sparse=false)

The traceless Hamiltonian in one fermion-parity block (dimension `2^(n_qubits - 1)`).
"""
function matrix(m::Model, parity::Integer; sparse::Bool=false)
    return sparse ? sparse_block(m.pauli, m.n_qubits, parity) : dense_block(m.pauli, m.n_qubits, parity)
end

# ----------------------------------------------------------------------------- SYK
"""
    syk_couplings(N, seed; J=1.0)

The `binomial(N, 4)` couplings `J_ijkl` (`i < j < k < l`, lexicographic order), Gaussian with
variance `3! J^2 / N^3`.  They are the numbers `sqrt(6 / N^3) * J * default_rng(seed).normal(...)`
of the Python scripts.
"""
function syk_couplings(N::Integer, seed::Integer; J::Real=1.0)
    return (sqrt(6.0 / N^3) * J) .* numpy_normal(seed, binomial(N, 4))
end

"""
    syk(N; seed, J=1.0)

One disorder sample of `H = sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l`.
"""
function syk(N::Integer; seed::Integer, J::Real=1.0)
    c = syk_couplings(N, seed; J=J)
    terms = QuarticTerm[]
    t = 0
    for i in 1:N, j in i+1:N, k in j+1:N, l in k+1:N
        t += 1
        push!(terms, (c[t], (i, j, k, l)))
    end
    return Model("SYK N=$(N)", N, terms; coupling=J)
end

# ----------------------------------------------------------------------------- Klebanov-Tarnopolsky
"Label (from 1) of `psi^{abc}` with `a = 1..N1`, `b = 1..N2`, `c = 1..N3`."
kt_index(a::Integer, b::Integer, c::Integer, N2::Integer, N3::Integer) = ((a - 1) * N2 + (b - 1)) * N3 + c

kt_ranks(N::Integer) = (Int(N), Int(N), Int(N))
kt_ranks(r) = (Int(r[1]), Int(r[2]), Int(r[3]))

"""
    kt_terms(ranks, g)

The raw tetrahedral sum `(g/4) sum psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1}` over all
`N1^2 N2^2 N3^2` index choices, one term each.  Choices with repeated fermions are kept: they
reduce to a constant when the terms are turned into Pauli strings.
"""
function kt_terms(ranks, g::Real)
    N1, N2, N3 = kt_ranks(ranks)
    terms = QuarticTerm[]
    for a1 in 1:N1, a2 in 1:N1, b1 in 1:N2, b2 in 1:N2, c1 in 1:N3, c2 in 1:N3
        push!(terms, (0.25 * g, (kt_index(a1, b1, c1, N2, N3), kt_index(a1, b2, c2, N2, N3),
                                 kt_index(a2, b1, c2, N2, N3), kt_index(a2, b2, c1, N2, N3))))
    end
    return terms
end

"Relabel the Majoranas of every term: `perm[old label] = new label`."
permute_terms(terms, perm) = QuarticTerm[(c, (perm[idx[1]], perm[idx[2]], perm[idx[3]], perm[idx[4]])) for (c, idx) in terms]

"""
    kt(ranks; g=nothing, J=1.0, perm=nothing)

The O(N1) x O(N2) x O(N3) Klebanov-Tarnopolsky model; `ranks` is one integer N or three ranks.
Without `g` the coupling is `g = J / sqrt(N1 N2 N3)` (`J / N^(3/2)` for equal ranks).  `perm`
relabels the Majoranas, i.e. chooses their order in the Jordan-Wigner string.
"""
function kt(ranks; g=nothing, J::Real=1.0, perm=nothing)
    r = kt_ranks(ranks)
    n = prod(r)
    coupling = g === nothing ? J / sqrt(n) : Float64(g)
    terms = kt_terms(r, coupling)
    if perm !== nothing
        terms = permute_terms(terms, perm)
    end
    return Model("KT $(r)", n, terms; ranks=r, coupling=coupling)
end

"The index groups with rank >= 2 (an O(1) factor has no generators)."
groups(m::Model) = [x for (x, r) in zip((:a, :b, :c), m.ranks) if r >= 2]

"Number of distinct quartic terms of the O(N)^3 model: `N^3 (N-1)^2 (N+2) / 4`."
kt_distinct_quartic_terms(N::Integer) = div(N^3 * (N - 1)^2 * (N + 2), 4)

"""
    casimir_terms(ranks, grp)

The quadratic Casimir of one O(N) factor (`grp` = :a, :b or :c) as quartic terms:

    C_a = sum_{i<j} (Q^a_ij)^2,      Q^a_ij = i sum_{bc} psi^{ibc} psi^{jbc}

so `(Q^a_ij)^2 = - sum psi^{ibc} psi^{jbc} psi^{ib'c'} psi^{jb'c'}`.  With this normalisation the
generators of O(3) have spin eigenvalues and `C = j (j + 1)`.
"""
function casimir_terms(ranks, grp::Symbol)
    N1, N2, N3 = kt_ranks(ranks)
    label(u, r1, r2) = grp == :a ? kt_index(u, r1, r2, N2, N3) :
                       grp == :b ? kt_index(r1, u, r2, N2, N3) : kt_index(r1, r2, u, N2, N3)
    n_u = grp == :a ? N1 : grp == :b ? N2 : N3
    n_r1, n_r2 = grp == :a ? (N2, N3) : grp == :b ? (N1, N3) : (N1, N2)
    terms = QuarticTerm[]
    for i in 1:n_u, j in i+1:n_u
        for p1 in 1:n_r1, p2 in 1:n_r2, q1 in 1:n_r1, q2 in 1:n_r2
            push!(terms, (-1.0, (label(i, p1, p2), label(j, p1, p2), label(i, q1, q2), label(j, q1, q2))))
        end
    end
    return terms
end


# ============================================================================= exact diagonalisation
"""
    spectrum(model; parity=nothing)

Eigenvalues (ascending) of the traceless Hamiltonian.  With `parity` = 0 or 1: that block only.
Without: both blocks for an even number of Majoranas; for an odd number the parity-0 block, which
is the irreducible representation.
"""
function spectrum(m::Model; parity=nothing)
    if parity !== nothing
        return eigvals(Hermitian(matrix(m, parity)))
    elseif isodd(m.n_maj)
        return eigvals(Hermitian(matrix(m, 0)))
    end
    return sort(vcat(eigvals(Hermitian(matrix(m, 0))), eigvals(Hermitian(matrix(m, 1)))))
end

"""
    unique_levels(E; tol=1e-10)

Distinct levels and their degeneracies: sorted eigenvalues closer than `tol` are one level.
Returns `(levels, degeneracies)`.
"""
function unique_levels(E; tol::Real=1e-10)
    Es = sort(collect(Float64, E))
    levels = Float64[]
    degeneracies = Int[]
    start = 1
    for i in 2:length(Es)+1
        if i > length(Es) || Es[i] - Es[i-1] > tol
            push!(levels, sum(view(Es, start:i-1)) / (i - start))
            push!(degeneracies, i - start)
            start = i
        end
    end
    return levels, degeneracies
end

"""
    thermodynamics(E, betas, n_maj)

Canonical ensemble of the spectrum `E`, per Majorana, at each inverse temperature:

    Z = sum_n exp(-beta E_n),   E = <H> / n_maj,   S = (log Z + beta <H>) / n_maj,
    C = beta^2 (<H^2> - <H>^2) / n_maj.

Energies are shifted by the ground-state energy inside the exponentials, so large beta is safe.
Returns a named tuple `(beta, E, S, C)` of vectors.
"""
function thermodynamics(E, betas, n_maj::Integer)
    Ev = collect(Float64, E)
    E0 = minimum(Ev)
    bs = collect(Float64, betas)
    energy = zeros(length(bs))
    entropy = zeros(length(bs))
    heat = zeros(length(bs))
    for (k, b) in enumerate(bs)
        w = exp.(-b .* (Ev .- E0))
        Z = sum(w)
        e1 = sum(w .* Ev) / Z
        e2 = sum(w .* Ev .^ 2) / Z
        energy[k] = e1 / n_maj
        entropy[k] = (log(Z) + b * (e1 - E0)) / n_maj
        heat[k] = b^2 * (e2 - e1^2) / n_maj
    end
    return (beta = bs, E = energy, S = entropy, C = heat)
end

function orthogonalise!(w::Vector{ComplexF64}, vectors)
    for q in vectors
        w .-= dot(q, w) .* q
    end
    return w
end

"""
    lanczos_lowest(A; tol=1e-10, maxiter=1000, deflate=[], seed=1 + length(deflate))

Lowest eigenvalue and eigenvector of the Hermitian matrix `A` (anything with `A * vector`) by the
Lanczos method with full reorthogonalisation.  It stops when the residual `|A v - theta v|` is
below `tol * max(1, |theta|)`.  Returns `(theta, v, iterations)`.  For the highest eigenvalue apply
it to `-A`.

Vectors in `deflate` are projected out, which gives the lowest eigenpair orthogonal to them; this
collects the vectors of a degenerate level one by one.  A single run can find only one vector of a
degenerate level, namely the projection of its random start vector onto that level.  Every
deflation step therefore needs a new start vector, which the default `seed` provides.
"""
function lanczos_lowest(A; tol::Real=1e-10, maxiter::Integer=1000, deflate=Vector{ComplexF64}[],
                        seed::Integer=1 + length(deflate))
    n = size(A, 1)
    rng = MersenneTwister(seed)
    v = complex.(randn(rng, n), randn(rng, n))
    orthogonalise!(v, deflate)
    v ./= norm(v)
    Q = [v]                                                  # orthonormal Krylov vectors
    alpha = Float64[]                                        # diagonal of the tridiagonal matrix
    beta = Float64[]                                         # its off-diagonal
    for m in 1:maxiter
        w = A * Q[m]
        push!(alpha, real(dot(Q[m], w)))
        for pass in 1:2                                      # Gram-Schmidt against everything, twice
            orthogonalise!(w, deflate)
            orthogonalise!(w, Q)
        end
        b = norm(w)
        F = eigen(SymTridiagonal(alpha, beta))
        theta = F.values[1]
        s = F.vectors[:, 1]
        if b * abs(s[m]) < tol * max(1.0, abs(theta)) || m + length(deflate) >= n
            psi = zeros(ComplexF64, n)
            for k in 1:m
                psi .+= s[k] .* Q[k]
            end
            return theta, psi ./ norm(psi), m
        end
        push!(beta, b)
        push!(Q, w ./ b)
    end
    error("Lanczos did not converge in $(maxiter) iterations")
end

"""
    lowest(model; parity=0, tol=1e-10)

Lowest eigenvalue of one parity block from the sparse matrix, by Lanczos.
"""
function lowest(m::Model; parity::Integer=0, tol::Real=1e-10)
    theta, _, _ = lanczos_lowest(matrix(m, parity; sparse=true); tol=tol)
    return theta
end


# ============================================================================= small output helpers
json_string(x::Nothing) = "null"
json_string(x::Bool) = x ? "true" : "false"
json_string(x::Integer) = string(x)
json_string(x::AbstractFloat) = isfinite(x) ? @sprintf("%.17g", x) : "null"
json_string(x::AbstractString) = "\"" * escape_string(x) * "\""
json_string(x::Symbol) = json_string(String(x))
json_string(x::Union{AbstractVector,Tuple}) = "[" * join([json_string(v) for v in x], ", ") * "]"
json_string(x::AbstractMatrix) = json_string([x[i, :] for i in axes(x, 1)])
json_string(x::NamedTuple) = "{" * join([json_string(String(k)) * ": " * json_string(v) for (k, v) in pairs(x)], ", ") * "}"
function json_string(x::AbstractDict)
    ks = sort(collect(keys(x)); by=string)
    return "{" * join([json_string(string(k)) * ": " * json_string(x[k]) for k in ks], ", ") * "}"
end

"Write numbers, strings, vectors, named tuples and dictionaries as a JSON file."
function write_json(path::AbstractString, obj)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, json_string(obj))
    end
    return path
end

csv_field(x::Integer) = string(x)
csv_field(x::AbstractFloat) = isnan(x) ? "nan" : @sprintf("%.12g", x)

"Write a table as CSV.  `columns` is a vector of `name => values` pairs (12 significant digits)."
function write_csv(path::AbstractString, columns::Vector)
    mkpath(dirname(path))
    n = length(columns[1].second)
    open(path, "w") do io
        println(io, join([String(p.first) for p in columns], ","))
        for r in 1:n
            println(io, join([csv_field(p.second[r]) for p in columns], ","))
        end
    end
    return path
end

"Read a numeric CSV table with one header line.  Returns `(names, columns)` with `columns[name]` a vector."
function read_csv(path::AbstractString)
    lines = readlines(path)
    names = String.(split(strip(lines[1]), ","))
    columns = Dict(name => Float64[] for name in names)
    for line in lines[2:end]
        isempty(strip(line)) && continue
        fields = split(strip(line), ",")
        for (name, field) in zip(names, fields)
            push!(columns[name], parse(Float64, field))
        end
    end
    return names, columns
end

end # module
