"""
    SchwingerDyson

Schwinger-Dyson (SD) equations of the SYK model and of the melonic tensor models (Gurau-Witten,
Klebanov-Tarnopolsky) at leading order in 1/N.  Julia port of `syk_sd.py` and `syk_sd_real.py`.

Conventions (Maldacena and Stanford, arXiv:1604.07818)

    {chi_i, chi_j} = delta_ij                      Majorana fermions, chi^2 = 1/2
    G(tau) = (1/N) sum_i <T chi_i(tau) chi_i(0)>   G(0+) = 1/2,  G(tau) = G(beta - tau) on (0, beta)
    G(i w_n) = int_0^beta dtau e^{i w_n tau} G(tau),    w_n = (2n+1) pi / beta

    Dyson equation (exact):         1 / G(i w_n) = -i w_n - Sigma(i w_n)
    melonic closure (N -> infty):   Sigma(tau)   = J^2 G(tau)^(q-1)

This G is minus the usual condensed-matter Green's function.

The same pair of equations describes, with q = 4,

    SYK                    H = sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l,   <J_ijkl^2> = 3! J^2 / N^3
    Gurau-Witten           H = g sum psi_0 psi_1 psi_2 psi_3   (4 colours of rank-3 tensors),   J = g n^(3/2)
    Klebanov-Tarnopolsky   H = (g/4) psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1},        J = g N^(3/2)

so for SYK and for Klebanov-Tarnopolsky the call is the same, `solve(beta; J=J)`: the model enters
only through the value of J.

Discretisation.  tau_j = (j - 1/2) dtau for j = 1..M (midpoints) and the M fermionic frequencies
n = -M/2 .. M/2-1.  The transform pair `to_freq` / `to_time` is exactly invertible.  The free
propagator G_0(tau) = 1/2 transforms to i / w~_n with the lattice frequency
w~_n = (2/dtau) sin(w_n dtau / 2), so the Dyson equation is used with w~_n: the jump of G at tau = 0
is then exact and the remaining error is O(dtau^2).

Iteration.  G <- (1 - x) G + x / (-i w~ - Sigma[G]) with x = 1/2, and every iterate is projected
onto G(tau) = G(beta - tau), i.e. G(i w_n) purely imaginary.  See `iteration_kernel` for why x = 1
fails at low temperature and `solve_colored` for why the projection is needed.
"""
module SchwingerDyson

using FFTW
using LinearAlgebra
using SpecialFunctions: gamma, loggamma

export MatsubaraGrid, to_freq, to_time, Solution, solve, thermodynamics, sweep, richardson,
       conformal_b, conformal_G, zero_temperature_entropy, solve_colored, iteration_kernel,
       kernel_eigenvalue, operator_dimensions,
       RealSolution, solve_real, rho_conformal, G_tau_from_rho


# ----------------------------------------------------------------------------- grid and transforms
"""
    MatsubaraGrid(beta, M)

Midpoint imaginary-time grid `tau[j] = (j - 1/2) dtau`, `j = 1..M`, and the `M` fermionic Matsubara
frequencies `w[k] = (2 n[k] + 1) pi / beta` with `n = -M/2 .. M/2-1`.  `w_lat` are the lattice
frequencies used in the Dyson equation.
"""
struct MatsubaraGrid
    beta::Float64
    M::Int
    dtau::Float64
    tau::Vector{Float64}
    n::Vector{Int}
    w::Vector{Float64}
    w_lat::Vector{Float64}
    pre::Vector{ComplexF64}
    post::Vector{ComplexF64}
end

function MatsubaraGrid(beta::Real, M::Integer)
    iseven(M) || throw(ArgumentError("M must be even"))
    dtau = beta / M
    j = collect(0:M-1)
    tau = (j .+ 0.5) .* dtau
    n = collect(-div(M, 2):div(M, 2)-1)
    w = (2 .* n .+ 1) .* (pi / beta)
    w_lat = (2 / dtau) .* sin.(0.5 .* w .* dtau)
    pre = exp.((-im * pi * (M - 1) / M) .* (j .+ 0.5))
    post = exp.((im * pi / M) .* j)
    return MatsubaraGrid(Float64(beta), Int(M), dtau, tau, n, w, w_lat, pre, post)
end

"""
    to_freq(grid, f)

`F(i w_n) = dtau * sum_j exp(+i w_n tau_j) f(tau_j)`.  For a matrix, each column is transformed.
"""
to_freq(g::MatsubaraGrid, f::AbstractVector) = (g.dtau * g.M) .* g.post .* ifft(f .* g.pre)
to_freq(g::MatsubaraGrid, f::AbstractMatrix) = (g.dtau * g.M) .* g.post .* ifft(f .* g.pre, 1)

"""
    to_time(grid, F)

`f(tau_j) = (1/beta) * sum_n exp(-i w_n tau_j) F(i w_n)`, the exact inverse of `to_freq`.
"""
to_time(g::MatsubaraGrid, F::AbstractVector) = conj.(g.pre) .* fft(F .* conj.(g.post)) ./ g.beta
to_time(g::MatsubaraGrid, F::AbstractMatrix) = conj.(g.pre) .* fft(F .* conj.(g.post), 1) ./ g.beta


struct Solution
    beta::Float64
    J::Float64
    q::Int
    grid::MatsubaraGrid
    G_tau::Vector{Float64}          # G(tau_j), real
    G_w::Vector{ComplexF64}         # G(i w_n), purely imaginary and odd in w_n
    Sigma_tau::Vector{Float64}
    Sigma_w::Vector{ComplexF64}
    iterations::Int
    residual::Float64               # || 1/(-i w - Sigma[G]) - G || / || G ||
end


# ----------------------------------------------------------------------------- the solver
"""
    solve(beta; J=1.0, q=4, M=4096, G_init=nothing, mix=0.5, tol=1e-12, max_iter=50_000, history=nothing)

Solve `G = 1/(-i w - Sigma)`, `Sigma(tau) = J^2 G(tau)^(q-1)` by damped fixed-point iteration.

The update is `G <- (1-x) G + x / (-i w - Sigma[G])` with `x = mix`; `x` is halved whenever the
residual grows (Maldacena and Stanford).  For q = 4 the halving never triggers with x = 1/2; it is a
safeguard for larger q.  `G_init` is an optional starting `G(tau_j)` on the same grid, e.g. the
solution at a neighbouring temperature.  If `history` is a vector, the residual of every iteration
is pushed to it.
"""
function solve(beta::Real; J::Real=1.0, q::Integer=4, M::Integer=4096, G_init=nothing,
               mix::Real=0.5, tol::Real=1e-12, max_iter::Integer=50_000, history=nothing)
    grid = MatsubaraGrid(beta, M)
    G_tau = G_init === nothing ? fill(0.5, M) : collect(Float64, G_init)
    G_w = to_freq(grid, G_tau)
    x = Float64(mix)
    res = Inf
    res_prev = Inf
    iterations = 0
    converged = false
    for it in 1:max_iter
        Sigma_w = to_freq(grid, J^2 .* G_tau .^ (q - 1))                  # closure, local in tau
        G_new = 1.0 ./ (-im .* grid.w_lat .- Sigma_w)                     # Dyson equation, local in w_n
        G_new = im .* imag.(G_new)                                        # Majorana symmetry: purely imaginary
        res = norm(G_new .- G_w) / norm(G_w)
        history === nothing || push!(history, res)
        iterations = it
        if res < tol
            G_w = G_new
            converged = true
            break
        end
        if res > res_prev
            x *= 0.5
        end
        res_prev = res
        G_w = (1 - x) .* G_w .+ x .* G_new                                # damping
        G_tau = real.(to_time(grid, G_w))
    end
    converged || error("SD iteration did not converge: residual $(res) after $(max_iter) steps")
    G_tau = real.(to_time(grid, G_w))
    Sigma_tau = J^2 .* G_tau .^ (q - 1)
    return Solution(Float64(beta), Float64(J), Int(q), grid, G_tau, G_w, Sigma_tau,
                    to_freq(grid, Sigma_tau), iterations, res)
end


# ----------------------------------------------------------------------------- thermodynamics
"""
    thermodynamics(sol)

Free energy, energy and entropy per Majorana fermion from the on-shell G-Sigma action:

    log Z / N = (1/2) log 2 + (1/2) sum_n log(1 + Sigma(i w_n) / (i w_n))
                - (beta/2) int_0^beta dtau [ Sigma(tau) G(tau) - (J^2/q) G(tau)^q ]
    E / N     = -(J^2/q) int_0^beta dtau G(tau)^q
    S / N     = log Z / N + beta E / N

Returns a named tuple `(beta, T, logZ, F, E, S)`.
"""
function thermodynamics(sol::Solution)
    g, J, q, beta = sol.grid, sol.J, sol.q, sol.beta
    logdet = 0.5 * sum(log1p.(real.(sol.Sigma_w ./ (im .* g.w_lat))))
    bilocal = -0.5 * beta * g.dtau * sum(sol.Sigma_tau .* sol.G_tau .- (J^2 / q) .* sol.G_tau .^ q)
    logZ = 0.5 * log(2.0) + logdet + bilocal
    E = -(J^2 / q) * g.dtau * sum(sol.G_tau .^ q)
    return (beta = beta, T = 1 / beta, logZ = logZ, F = -logZ / beta, E = E, S = logZ + beta * E)
end

"""
    sweep(betas; J=1.0, q=4, M=4096, kwargs...)

Solve at a list of inverse temperatures, warm-started in the given order.  Returns the vector of
solutions and a named tuple of vectors `(beta, T, logZ, F, E, S)`.
"""
function sweep(betas; J::Real=1.0, q::Integer=4, M::Integer=4096, kwargs...)
    sols = Solution[]
    G_init = nothing
    for beta in betas
        sol = solve(beta; J=J, q=q, M=M, G_init=G_init, kwargs...)
        push!(sols, sol)
        G_init = sol.G_tau
    end
    th = [thermodynamics(s) for s in sols]
    table = (beta = [t.beta for t in th], T = [t.T for t in th], logZ = [t.logZ for t in th],
             F = [t.F for t in th], E = [t.E for t in th], S = [t.S for t in th])
    return sols, table
end

"""
    richardson(beta; J=1.0, q=4, M=4096, kwargs...)

Thermodynamics extrapolated to dtau -> 0 from grids `M` and `2M` (the error is O(dtau^2)).
"""
function richardson(beta::Real; J::Real=1.0, q::Integer=4, M::Integer=4096, kwargs...)
    a = thermodynamics(solve(beta; J=J, q=q, M=M, kwargs...))
    b = thermodynamics(solve(beta; J=J, q=q, M=2 * M, kwargs...))
    extrapolate(key) = (4 * b[key] - a[key]) / 3
    return (beta = Float64(beta), T = 1 / beta, logZ = extrapolate(:logZ), F = extrapolate(:F),
            E = extrapolate(:E), S = extrapolate(:S),
            dtau_error = (logZ = abs(b.logZ - a.logZ), E = abs(b.E - a.E), S = abs(b.S - a.S)))
end


# ----------------------------------------------------------------------------- conformal (infrared) solution
"""
    conformal_b(q=4, J=1.0)

Prefactor of `G_c(tau) = b sgn(tau) / |tau|^(2/q)`:  `J^2 b^q pi = (1/2 - 1/q) tan(pi/q)`.
"""
conformal_b(q::Integer=4, J::Real=1.0) = ((0.5 - 1 / q) * tan(pi / q) / (pi * J^2))^(1 / q)

"""
    conformal_G(tau, beta; J=1.0, q=4)

Finite-temperature conformal propagator `b [pi / (beta sin(pi tau / beta))]^(2/q)`, `0 < tau < beta`.
"""
conformal_G(tau, beta::Real; J::Real=1.0, q::Integer=4) =
    conformal_b(q, J) .* (pi ./ (beta .* sin.(pi .* tau ./ beta))) .^ (2 / q)

"Composite Simpson rule with `n` (even) intervals."
function simpson(f, a::Real, b::Real, n::Integer=2000)
    iseven(n) || throw(ArgumentError("n must be even"))
    h = (b - a) / n
    s = f(a) + f(b)
    for i in 1:n-1
        s += (isodd(i) ? 4 : 2) * f(a + i * h)
    end
    return s * h / 3
end

"""
    zero_temperature_entropy(q=4)

`S_0/N = (1/2) log 2 - int_0^(1/q) dx pi (1/2 - x) tan(pi x)` (Kitaev); 0.2324 for q = 4.
"""
function zero_temperature_entropy(q::Integer=4)
    integrand(x) = abs(x - 0.5) < 1e-12 ? 1.0 : pi * (0.5 - x) * tan(pi * x)
    return 0.5 * log(2.0) - simpson(integrand, 0.0, 1 / q)
end


# ----------------------------------------------------------------------------- coloured (Gurau-Witten) system
"""
    solve_colored(beta; J=1.0, n_colors=4, M=4096, G_init=nothing, mix=0.5, tol=1e-12,
                  max_iter=50_000, majorana=true, history=nothing)

SD equations of the Gurau-Witten model with D+1 = `n_colors` colours:

    1 / G_c(i w_n) = -i w_n - Sigma_c(i w_n),     Sigma_c(tau) = J^2 prod_{c' != c} G_c'(tau).

`G_init` is an `M x n_colors` matrix (one column per colour); by default the colours start from
different trial functions, so that convergence to the colour-symmetric (SYK) solution is a result
and not an input.  If `history` is a vector, `(residual, spread between the colours)` is pushed to
it every iteration.

`majorana=true` imposes `G_c(tau) = G_c(beta - tau)` on every iterate.  This is an exact property of
Majorana fermions, and it is needed: without it the colour-symmetric solution is an unstable fixed
point for beta J above about 21, and the equations have a second solution in which pairs of colours
carry opposite tau-odd parts.  That solution is not a Majorana propagator.

Returns `(grid, G_tau, iterations, residual)` with `G_tau[j, c]`.
"""
function solve_colored(beta::Real; J::Real=1.0, n_colors::Integer=4, M::Integer=4096, G_init=nothing,
                       mix::Real=0.5, tol::Real=1e-12, max_iter::Integer=50_000,
                       majorana::Bool=true, history=nothing)
    grid = MatsubaraGrid(beta, M)
    G_tau = zeros(M, n_colors)
    if G_init === nothing
        u = grid.tau ./ grid.beta
        for c in 1:n_colors
            G_tau[:, c] .= 0.5 .* exp.(-(1.0 + 2.0 * (c - 1)) .* u .* (1 .- u))
        end
    else
        G_tau .= G_init
    end
    G_w = to_freq(grid, G_tau)
    x = Float64(mix)
    res = Inf
    res_prev = Inf
    iterations = 0
    converged = false
    for it in 1:max_iter
        Sig_tau = fill(Float64(J)^2, M, n_colors)
        for c in 1:n_colors, cp in 1:n_colors
            if cp != c
                Sig_tau[:, c] .*= G_tau[:, cp]
            end
        end
        G_new = 1.0 ./ (-im .* grid.w_lat .- to_freq(grid, Sig_tau))
        if majorana
            G_new = im .* imag.(G_new)
        end
        res = norm(G_new .- G_w) / norm(G_w)
        if history !== nothing
            spread = maximum(maximum(G_tau, dims=2) .- minimum(G_tau, dims=2))
            push!(history, (res, spread))
        end
        iterations = it
        if res < tol
            G_w = G_new
            converged = true
            break
        end
        if res > res_prev
            x *= 0.5
        end
        res_prev = res
        G_w = (1 - x) .* G_w .+ x .* G_new
        G_tau = real.(to_time(grid, G_w))
    end
    converged || error("coloured SD iteration did not converge: residual $(res)")
    return grid, real.(to_time(grid, G_w)), iterations, res
end


# ----------------------------------------------------------------------------- stability of the iteration
"""
    iteration_kernel(sol; parity=1)

Eigenvalues (ascending) of the linearised SD map at a solution,

    dG(tau)  ->  FT^-1[ G(i w)^2  FT[ (q-1) J^2 G(tau)^(q-2) dG(tau) ] ],

for perturbations with `dG(beta - tau) = parity * dG(tau)`.  `parity = 1` is the physical sector.
The damped iteration with mixing x multiplies a mode of eigenvalue k by `1 - x (1 - k)`.  All
eigenvalues are negative; the lowest one passes -1 at beta J = 9.2 and drifts towards
k_c(1/2) = -3 pi / 4 for q = 4, so x = 1 fails at low temperature and x = 1/2 always converges.
In the Gurau-Witten equations colour-asymmetric perturbations see `-k/(q-1)` instead.
Dense linear algebra on M/2 x M/2 matrices: use M <= 4096.
"""
function iteration_kernel(sol::Solution; parity::Integer=1)
    g, M, q = sol.grid, sol.grid.M, sol.q
    R = real.(to_time(g, (sol.G_w .^ 2) .* to_freq(g, Matrix{Float64}(I, M, M))))   # convolution with G(iw)^2
    D = sqrt((q - 1) * sol.J^2) .* sol.G_tau .^ ((q - 2) / 2)
    A = D .* (0.5 .* (R .+ R')) .* D'                                 # similar to the kernel, and symmetric
    h = div(M, 2)                                                     # basis (e_j + parity e_{M+1-j}) / sqrt 2
    A_p = A[1:h, 1:h] .+ parity .* A[1:h, M:-1:h+1]
    return eigvals(Symmetric(0.5 .* (A_p .+ A_p')))
end


# ----------------------------------------------------------------------------- linearised SD equation (ladder kernel)
"""
    kernel_eigenvalue(h, q=4)

Eigenvalue k_c(h) of the conformal ladder kernel (Maldacena-Stanford Eq. 3.73).  Operators have
dimensions h with k_c(h) = 1; h = 2 is the Schwarzian mode.
"""
function kernel_eigenvalue(h::Real, q::Integer=4)
    D = 1 / q
    pref = -(q - 1) * gamma(1.5 - D) * gamma(1 - D) / (gamma(0.5 + D) * gamma(D))
    return pref * gamma(D + h / 2) * gamma(0.5 + D - h / 2) / (gamma(1.5 - D - h / 2) * gamma(1 - D + h / 2))
end

function kernel_eigenvalue_or_nan(h::Real, q::Integer)
    try
        return kernel_eigenvalue(h, q)
    catch err
        err isa DomainError || rethrow()
        return NaN
    end
end

function bisect(f, a::Real, b::Real; tol::Real=1e-13)
    fa = f(a)
    fb = f(b)
    fa * fb <= 0 || throw(ArgumentError("root is not bracketed"))
    for _ in 1:200
        m = 0.5 * (a + b)
        fm = f(m)
        if fa * fm <= 0
            b = m
            fb = fm
        else
            a = m
            fa = fm
        end
        b - a < tol && break
    end
    return 0.5 * (a + b)
end

"""
    operator_dimensions(q=4, count=5)

First `count` solutions h > 1 of k_c(h) = 1 (bracketed by a sign scan, refined by bisection).
"""
function operator_dimensions(q::Integer=4, count::Integer=5)
    hs = range(1.02, 2.0 * count + 4.0, length=20001)
    f(h) = kernel_eigenvalue_or_nan(h, q) - 1.0
    roots = Float64[]
    fa = f(hs[1])
    for i in 2:length(hs)
        fb = f(hs[i])
        if isfinite(fa) && isfinite(fb) && fa * fb < 0 && abs(fa) < 50 && abs(fb) < 50
            push!(roots, bisect(f, hs[i-1], hs[i]))
        end
        length(roots) == count && break
        fa = fb
    end
    return roots
end


# ============================================================================= real frequencies
#
#     G>(t)       = <chi(t) chi(0)>      = int dw rho(w) [1 - nF(w)] e^{-i w t}
#     Sigma>(t)   = J^2 [G>(t)]^(q-1)                      (the melon, continued from tau to i t)
#     Sigma^R(w)  = -i int_0^infty dt e^{i w t} [Sigma>(t) + Sigma>(-t)]
#     G^R(w)      = 1 / (w + i0 - Sigma^R(w)),             rho(w) = -(1/pi) Im G^R(w)
#
# G^R and Sigma^R are the usual condensed-matter retarded functions.  The loop is iterated to a
# fixed point with FFTs; no analytic continuation of numerical data is involved.

struct RealSolution
    beta::Float64
    J::Float64
    q::Int
    w::Vector{Float64}              # frequency grid
    rho::Vector{Float64}            # spectral function
    Sigma_R::Vector{ComplexF64}     # retarded self-energy
    G_R::Vector{ComplexF64}         # retarded Green's function
    t::Vector{Float64}              # time grid
    G_greater::Vector{ComplexF64}   # <chi(t) chi(0)>
    iterations::Int
    residual::Float64
end

# One pass rho -> G>(t) -> Sigma>(t) -> Sigma^R(w) -> G^R(w) -> rho.  `p` holds the grids.
function real_step(rho::Vector{Float64}, p)
    half = div(p.M, 2)
    shift(v) = circshift(v, half)                                     # swaps the two halves (M is even)
    g = p.dw .* shift(fft(shift(rho .* p.occ)))                       # G>(t)
    s = p.J^2 .* g .^ (p.q - 1)                                       # Sigma>(t)
    f = 2 .* real.(s)                                                 # Sigma>(t) + Sigma>(-t)
    Sigma_R = (-im * p.dt * p.M) .* shift(ifft(shift(p.theta .* p.damp .* f)))
    Sigma_R = Sigma_R .+ (p.dt^2 / 12) * f[half+1] .* (p.w .+ im * p.eta)   # Euler-Maclaurin term for the step at t = 0
    G_R = 1 ./ (p.w .+ im * p.eta .- Sigma_R)
    return -imag.(G_R) ./ pi, G_R, Sigma_R, g
end

"""
    solve_real(beta; J=1.0, q=4, w_max=16.0, M=nothing, eta=0.0, mix=0.5, tol=1e-10, max_iter=5000, rho_init=nothing)

Real-frequency SD equations at inverse temperature `beta`.

- `w_max`: half-width of the frequency window (must exceed the support of Sigma, about 3x the band)
- `M`: number of grid points (power of 2); the default resolves both the temperature and J
- `eta`: optional broadening of the retarded functions.  At finite temperature Sigma>(t) decays
  exponentially and Im Sigma^R < 0 everywhere, so the default `eta = 0` is safe (and exact)
"""
function solve_real(beta::Real; J::Real=1.0, q::Integer=4, w_max::Real=16.0, M=nothing, eta::Real=0.0,
                    mix::Real=0.5, tol::Real=1e-10, max_iter::Integer=5000, rho_init=nothing)
    Mg = M === nothing ? 2^ceil(Int, log2(2 * w_max / min(1 / (16 * beta), J / 256))) : Int(M)
    dw = 2 * w_max / Mg
    w = collect(((0:Mg-1) .- div(Mg, 2)) .* dw)
    dt = 2 * pi / (Mg * dw)
    t = collect(((0:Mg-1) .- div(Mg, 2)) .* dt)
    occ = 1 ./ (1 .+ exp.(-beta .* w))                                # 1 - nF(w)
    theta = (t .> 0) .+ 0.5 .* (t .== 0)                              # step function, trapezoid weight at t = 0
    damp = exp.(-eta .* abs.(t))
    p = (M = Mg, dw = dw, dt = dt, w = w, occ = occ, theta = theta, damp = damp,
         J = Float64(J), q = Int(q), eta = Float64(eta))
    rho = rho_init === nothing ? exp.(-0.5 .* (w ./ J) .^ 2) ./ (sqrt(2 * pi) * J) : collect(Float64, rho_init)
    res = Inf
    iterations = 0
    converged = false
    for it in 1:max_iter
        rho_new = real_step(rho, p)[1]
        res = maximum(abs.(rho_new .- rho)) * J
        rho = (1 - mix) .* rho .+ mix .* rho_new
        iterations = it
        if res < tol
            converged = true
            break
        end
    end
    converged || error("real-frequency SD iteration did not converge: residual $(res)")
    rho, G_R, Sigma_R, g = real_step(rho, p)
    return RealSolution(Float64(beta), Float64(J), Int(q), w, rho, Sigma_R, G_R, t, g, iterations, res)
end

"""
    rho_conformal(w, beta; J=1.0, q=4)

Spectral function of the conformal propagator `b [pi/(beta sin(pi tau/beta))]^(2/q)`:

    rho_c(w) = b (2 pi/beta)^(2D-1) cosh(beta w/2) |Gamma(D + i beta w / 2 pi)|^2 / (pi Gamma(2D)),  D = 1/q.

At T = 0 it reduces to `b |w|^(2D-1) / Gamma(2D)`; for q = 4 that is `0.2996 / sqrt(J |w|)`.
"""
function rho_conformal(w, beta::Real; J::Real=1.0, q::Integer=4)
    D = 1 / q
    x = beta .* w
    log_cosh = abs.(x) ./ 2 .+ log1p.(exp.(-abs.(x))) .- log(2.0)
    log_gamma2 = 2 .* real.(loggamma.(D .+ im .* x ./ (2 * pi)))
    return conformal_b(q, J) * (2 * pi / beta)^(2 * D - 1) .* exp.(log_cosh .+ log_gamma2) ./ (pi * gamma(2 * D))
end

"log(1 + exp(y)) without overflow."
log1pexp(y::Real) = y > 0 ? y + log1p(exp(-y)) : log1p(exp(y))

"""
    G_tau_from_rho(w, rho, beta, tau)

Imaginary-time `G(tau) = int dw rho(w) e^{-w tau} / (1 + e^{-beta w})` for `0 <= tau <= beta`
(trapezoid rule on the uniform grid `w`).  Returns a vector, one entry per element of `tau`.
"""
function G_tau_from_rho(w::AbstractVector, rho::AbstractVector, beta::Real, tau)
    dw = w[2] - w[1]
    out = Float64[]
    for t in tau
        k = exp.(-t .* w .- log1pexp.(-beta .* w)) .* rho
        push!(out, dw * (sum(k) - 0.5 * (k[1] + k[end])))
    end
    return out
end

end # module
