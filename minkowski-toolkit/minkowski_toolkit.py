"""minkowski_toolkit -- the discrete Minkowski problem for convex polyhedra, with Blaschke sum and mixed body.

Given unit normals u_i and areas a_i (a "surface area measure", or EGI), `solve_minkowski` returns the convex polyhedron whose facet i has
normal u_i and area a_i (unique up to translation). It uses a reduced damped Newton method on a scale-invariant energy with a sparse Hessian.

Main functions: solve_minkowski, load_egi / load_polyhedron / save_polyhedron, make_example / run_example / benchmark, plot_polyhedron,
blaschke_sum, minkowski_sum, mixed_body.  Command line: python minkowski_toolkit.py --help.  Requires numpy, scipy, matplotlib (pandas for `benchmark`).
Everything below is also printed, cell by cell and documented, in the notebook `minkowski_toolkit.ipynb`.
"""
import os, sys, json, time, itertools, warnings
from collections import defaultdict
from dataclasses import dataclass, field
import inspect
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree
from scipy.sparse.csgraph import connected_components
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Some Windows builds of numpy/BLAS raise a spurious "overflow encountered in dot" RuntimeWarning while matplotlib projects a 3D axes (the figure
# is correct). Silence exactly that message, coming from that module; every other warning stays visible.
warnings.filterwarnings('ignore', message='overflow encountered in dot', category=RuntimeWarning, module=r'mpl_toolkits\.mplot3d\.proj3d')


# ======================================================================================================
# Core: polyhedron from half-spaces, Hessian, reduced damped Newton solver (identifiers of the original code kept)
# ======================================================================================================
_RTOL = 'rtol' in inspect.signature(sla.cg).parameters


def cg_compat(A, b, rtol=1e-05, **kw):
    """scipy.sparse.linalg.cg with relative tolerance `rtol`, whatever the SciPy version (older versions call it `tol`)."""
    return sla.cg(A, b, **{'rtol': rtol} if _RTOL else {'tol': rtol}, **kw)


def compute_polytope_and_areas(normals, h, return_diagnostics=False):
    """Vertices, facet areas and facet polygons of P(h) = {x : <u_i, x> <= h_i}.

Qhull (half-space intersection) gives the vertices and the vertex -> facets incidence; each facet polygon is then ordered by angle in a local frame and its area computed by the shoelace formula. If the origin is not interior (h_i <= 1e-9 for some i) an interior point is obtained by a Chebyshev-centre linear programme. A facet with fewer than 3 vertices has area 0 (inactive constraint).
Returns (vertices, areas S, polygons); with return_diagnostics=True a fourth value gives mesh counts and the Euler characteristic."""
    halfspaces = np.column_stack([normals, -h])
    interior = np.zeros(3)
    if np.min(h) <= 1e-09:
        from scipy.optimize import linprog
        lp = linprog(c=[0, 0, 0, -1], A_ub=np.hstack([normals, np.ones((len(h), 1))]), b_ub=h, bounds=[(None, None)] * 3 + [(0, None)], method='highs')
        interior = lp.x[:3]
    hs = HalfspaceIntersection(halfspaces, interior)
    verts = hs.intersections
    N = len(h)
    facet_to_verts = defaultdict(list)
    for vert_idx, facet_list in enumerate(hs.dual_facets):
        for f in facet_list:
            facet_to_verts[f].append(vert_idx)

    def _cross_batch(a, b):
        return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)
    ref = np.where(np.abs(normals[:, [0]]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    U = _cross_batch(normals, ref)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    V = _cross_batch(normals, U)
    S = np.zeros(N)
    polygons = []
    for i in range(N):
        facet_v_idx = np.array(facet_to_verts.get(i, []), dtype=int)
        if len(facet_v_idx) < 3:
            S[i] = 0.0
            polygons.append([])
            continue
        facet_verts = verts[facet_v_idx]
        c = facet_verts.sum(axis=0) / len(facet_verts)
        centered = facet_verts - c
        x2d = centered @ U[i]
        y2d = centered @ V[i]
        angles = np.arctan2(y2d, x2d)
        order = np.argsort(angles)
        x_ord, y_ord = (x2d[order], y2d[order])
        S[i] = 0.5 * np.abs(np.dot(x_ord, np.concatenate((y_ord[-1:], y_ord[:-1]))) - np.dot(y_ord, np.concatenate((x_ord[-1:], x_ord[:-1]))))
        polygons.append(facet_v_idx[order])
    if return_diagnostics:
        facet_lengths = [len(p) for p in polygons]
        V_, F_ = (len(verts), sum((1 for p in polygons if len(p) >= 3)))
        deg_sum = sum(facet_lengths)
        E_ = deg_sum // 2
        chi = V_ - E_ + F_
        diag = {'V': V_, 'E': E_, 'F': F_, 'chi': chi, 'degree_sum_is_even': deg_sum % 2 == 0, 'is_valid_mesh': deg_sum % 2 == 0 and chi == 2}
        return (verts, S, polygons, diag)
    return (verts, S, polygons)


def canonicalize_h(normals, h):
    """Project h onto the canonical gauge (translations removed): h - N v with v = (N^T N)^{-1} N^T h. Two support vectors that differ by a translation have the same canonical form."""
    M = normals.T @ normals
    R = np.sum(h[:, None] * normals, axis=0)
    v = np.linalg.solve(M, R)
    return h - normals @ v


def residu(S, S_t):
    """Maximal relative residual per facet, max_i |S_i s - S_t,i| / S_t,i, after rescaling the areas S by s = sum(S_t)/sum(S)."""
    return float(np.max(np.abs(S * (S_t.sum() / S.sum()) - S_t) / S_t))


def aretes_hessien(normals, verts, polygons):
    """Dense Hessian H = (da_i/dh_j) of the facet areas (Proposition on the Hessian of the volume): H_ij = l_ij / sin(theta_ij) for adjacent facets (l_ij: edge length), H_ij = 0 otherwise, diagonal from H N = 0."""
    n = len(normals)
    inc = {}
    for i, p in enumerate(polygons):
        for v in p:
            inc.setdefault(int(v), set()).add(i)
    L = np.zeros((n, n))
    for i, p in enumerate(polygons):
        m = len(p)
        for k in range(m):
            a, b = (int(p[k]), int(p[(k + 1) % m]))
            common = (inc[a] & inc[b]) - {i}
            for j in common:
                L[i, j] = np.linalg.norm(verts[a] - verts[b])
    G = np.clip(normals @ normals.T, -1, 1)
    I_, J_ = np.nonzero(L > 0)
    sin = np.ones((n, n))
    sin[I_, J_] = np.maximum(np.linalg.norm(np.cross(normals[I_], normals[J_]), axis=1), 1e-300)
    H = np.where(L > 0, L / sin, 0.0)
    np.fill_diagonal(H, 0.0)
    np.fill_diagonal(H, -np.sum(H * G, axis=1))
    return H


def hessien_creux(N, verts, pol):
    """Same Hessian as `aretes_hessien`, returned as a sparse CSR matrix (the version used by the solver)."""
    m = len(N)
    inc = {}
    for i, p in enumerate(pol):
        for v in p:
            inc.setdefault(int(v), set()).add(i)
    R, C, L = ([], [], [])
    for i, p in enumerate(pol):
        q = len(p)
        for k in range(q):
            a, b = (int(p[k]), int(p[(k + 1) % q]))
            com = (inc[a] & inc[b]) - {i}
            if com:
                ln = float(np.linalg.norm(verts[a] - verts[b]))
            for j in com:
                R.append(i)
                C.append(j)
                L.append(ln)
    R, C, L = (np.array(R), np.array(C), np.array(L))
    cos = np.einsum('ij,ij->i', N[R], N[C])
    sin = np.maximum(np.linalg.norm(np.cross(N[R], N[C]), axis=1), 1e-300)
    v_ = L / sin
    H = sp.coo_matrix((v_, (R, C)), shape=(m, m)).tocsr()
    d = -np.bincount(R, weights=v_ * cos, minlength=m)
    return H + sp.diags(d)


def newton_creux_final(N, a, h0, relax=False, tmax=120, maxit=400, rtol=1e-06, mu0=1e-06, pas=None, c1=0.0001, acceptation='armijo', plancher=True, mu_regle='classique', cgrad=1.0, seuil_plancher=1e-13, tol_residu=1e-06):
    """Final solver (the retained variant): reduced damped Newton method on f(h) = -ln V(h) + 3 ln <a, h> with sparse Hessian.

N (m x 3): unit normals; a: positive prescribed areas (closed: N^T a = 0); h0: starting support numbers.
  * one phase, strict admissibility rule (all facet areas must stay > 0);
  * Armijo line search (c1 = 1e-4), steps 2^-k for k = 0..29, never truncated;
  * Levenberg-Marquardt damping mu: multiplied by 4 when no step is admissible (6 attempts), divided by 3 after each success;
  * stop when the residual max_i |a_i(h) - a_i| / a_i < rtol (default 1e-6) or when the decrease predicted by the quadratic model falls below the numerical floor 1e-13 max(1, |f|).
The Newton system, restricted to the subspace orthogonal to span(N, a), is solved by diagonally preconditioned conjugate gradients.
Other keyword arguments select variants of the algorithm (relax: V > 0 only; pas: step sequence; acceptation, plancher, mu_regle: acceptance, floor and damping rules).
Returns (h, time, area evaluations, iterations, initial projected-gradient norm, final norm)."""
    m = len(N)
    B = np.column_stack([N, a])
    Kb = np.linalg.inv(B.T @ B)
    P = lambda y: y - B @ (Kb @ (B.T @ y))
    t0 = time.time()
    ev = 0
    h = h0.copy()
    als = tuple(pas) if pas is not None else tuple((0.5 ** k for k in range(30)))

    def evalf(h):
        v, S, p = compute_polytope_and_areas(N, h)
        V = np.sum(S * h) / 3.0
        if V <= 1e-12 or (not relax and np.any(S <= 0)):
            return None
        return (-np.log(V) + 3 * np.log(a @ h), v, S, p, V)
    e = evalf(h)
    if e is None:
        v, S, p = compute_polytope_and_areas(N, h)
        V = np.sum(S * h) / 3.0
        e = (-np.log(V) + 3 * np.log(a @ h), v, S, p, V)
    ev += 1
    f, verts, S, pol, V = e
    gnf = gn0 = float(np.linalg.norm(P(-S / V + 3 * a / (a @ h))))
    mu = mu0
    it = 0
    nplancher = 0
    for it in range(maxit):
        if time.time() - t0 > tmax or residu(S, a) < tol_residu:
            break
        g = -S / V + 3 * a / (a @ h)
        Pg = P(g)
        gnf = float(np.linalg.norm(Pg))
        H = hessien_creux(N, verts, pol)
        dg = -H.diagonal() / V + (S / V) ** 2
        dgmax = max(np.max(np.abs(dg)), 1e-12)
        ok = False
        fini = False
        al = 1.0
        pas_plancher = False
        if mu_regle == 'gradient':
            mu = max(min(mu, cgrad * gnf / dgmax), 1e-14)
        for k in range(8 if relax else 6):
            sc = mu * dgmax

            def mv(y, sc=sc):
                z = P(y)
                return P(-(H @ z) / V + S * (S @ z) / V ** 2) + sc * z
            Aop = sla.LinearOperator((m, m), matvec=mv, dtype=float)
            Mi = sla.LinearOperator((m, m), matvec=lambda y, sc=sc: P(y / np.maximum(np.abs(dg) + sc, 1e-12)), dtype=float)
            y, info = cg_compat(Aop, -Pg, rtol=rtol, atol=0, maxiter=3000, M=Mi)
            gd = float(Pg @ y)
            if plancher and k == 0 and (-gd - 0.5 * float(y @ Aop.matvec(y) - sc * (y @ y)) <= seuil_plancher * max(1.0, abs(f))):
                yn = float(np.max(np.abs(y)) / max(np.max(np.abs(h)), 1e-12))
                if plancher != 'pas_accepte' or yn <= 1e-07 or nplancher >= 6:
                    fini = True
                    break
                hn = h + y
                hn = hn * (a @ h) / (a @ hn)
                try:
                    en = evalf(hn)
                    ev += 1
                except Exception:
                    en = None
                if en is None:
                    fini = True
                    break
                ok = True
                pas_plancher = True
                nplancher += 1
                break
            for al in als:
                hn = h + al * y
                hn = hn * (a @ h) / (a @ hn)
                try:
                    en = evalf(hn)
                    ev += 1
                except Exception:
                    en = None
                if en is not None and (en[0] <= f + c1 * al * gd - 1e-14 if acceptation == 'armijo' else en[0] < f - 1e-14):
                    ok = True
                    break
            if ok:
                break
            mu *= 4
        if fini or not ok:
            break
        stag = abs(en[0] - f) < seuil_plancher * max(abs(f), 1.0) and (not pas_plancher)
        f, verts, S, pol, V = en
        h = hn
        if not pas_plancher:
            nplancher = 0
        mu = max(mu / 3, 1e-10) if mu_regle == 'classique' or al >= 0.5 else min(mu * 8, 1000.0) if al <= 1 / 16 else mu
        if stag:
            break
    v, S, p = compute_polytope_and_areas(N, h)
    V = np.sum(S * h) / 3.0
    gnf = float(np.linalg.norm(P(-S / V + 3 * a / (a @ h)))) if V > 0 else gnf
    return (h, time.time() - t0, ev, it, gn0, gnf)


def gen(fam, m, seed):
    """Synthetic instance with known truth: returns (normals N, areas g with sum 1, canonical support numbers h*) of a polyhedron of family `fam` ('uniforme', 'aniso', 'tronque_a', 'tronque_b', 'hull', 'wulff') with target size `m`, drawn with `seed`. The solver only receives (N, g); h* is used to measure the error."""
    rg = np.random.default_rng(seed)

    def unif(n):
        X = rg.normal(size=(n, 3))
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    if fam == 'uniforme':
        N = unif(int(1.5 * m))
        h = 1 + 2.0 / m * rg.uniform(-1, 1, size=int(1.5 * m))
    elif fam == 'aniso':
        N = unif(m)
        ax = np.array([10.0, 2.0, 1.0])
        h = np.sqrt(np.sum((N * ax) ** 2, axis=1))
    elif fam in ('tronque_a', 'tronque_b'):
        ua = 1.5 if fam == 'tronque_a' else 4.0
        m0 = m // 2
        N0 = unif(m0)
        h0 = np.ones(m0)
        v0, S0, p0 = compute_polytope_and_areas(N0, h0)
        v0 = np.asarray(v0)
        idx = rg.choice(len(v0), size=min(m - m0, len(v0)), replace=False)
        U = v0[idx] / np.linalg.norm(v0[idx], axis=1, keepdims=True)
        dep = 0.7 / m0 * 10 ** (-rg.uniform(0, ua, size=len(idx)))
        hh = np.einsum('ij,ij->i', U, v0[idx]) - dep
        N = np.vstack([N0, U])
        h = np.concatenate([h0, hh])
    elif fam == 'hull':
        from scipy.spatial import ConvexHull
        P = unif(m // 2 + 2)
        H = ConvexHull(P)
        N = H.equations[:, :3].copy()
        h = -H.equations[:, 3].copy()
    elif fam == 'wulff':
        from math import gcd
        L = int(round(m))
        rng_e = np.random.default_rng(seed + 1000)
        vs = []
        for a in range(-L, L + 1):
            for b in range(-L, L + 1):
                for c in range(-L, L + 1):
                    if (a, b, c) != (0, 0, 0) and gcd(gcd(abs(a), abs(b)), abs(c)) == 1:
                        vs.append((a, b, c))
        V = np.array(vs, float)
        N = V / np.linalg.norm(V, axis=1, keepdims=True)
        keys = [tuple(sorted((abs(int(x)) for x in v))) for v in vs]
        uk = sorted(set(keys))
        en = {k: 1 + 0.04 * rng_e.uniform(0, 1) for k in uk}
        h = np.array([en[k] for k in keys])
    v, S, p = compute_polytope_and_areas(N, h)
    act = S > 0
    N, h = (N[act], h[act])
    v, S, p = compute_polytope_and_areas(N, h)
    act = S > 0
    if not act.all():
        N, h = (N[act], h[act])
        v, S, p = compute_polytope_and_areas(N, h)
    s = 1.0 / np.sqrt(S.sum())
    return (N, S / S.sum(), canonicalize_h(N, h * s))


def erreur(N, g, h, hv):
    """Relative support error  max|h_c - h*| / max|h*|  after rescaling the reconstructed h to total area sum(g) and moving it to the canonical gauge."""
    v, S, p = compute_polytope_and_areas(N, h)
    s = np.sqrt(g.sum() / S.sum())
    hc = canonicalize_h(N, h * s)
    return float(np.max(np.abs(hc - hv)) / np.max(np.abs(hv)))


# ======================================================================================================
# Public interface: input checking, solver call, result object
# ======================================================================================================
STOP_MESSAGES = {
    'residual': 'max relative facet-area residual below the tolerance',
    'floor': 'numerical floor reached (predicted decrease below round-off); l1 residual below tol_l1',
    'time': 'time limit reached',
    'failure': 'no admissible descent step: stopped without meeting a stopping test (check the conditioning of the data: slivers, nearly equal normals; see merge_tol)',
}


def clean_egi(normals, areas, merge_tol=1e-9):
    """Normalise and merge a list of (normal, area) pairs so that it satisfies the input contract of the solver.

    * normals are rescaled to unit length (zero vectors are rejected);
    * normals closer than `merge_tol` are merged: their areas are added (this is the Blaschke addition of the
      corresponding point masses) and the merged normal is the renormalised mean;
    * entries with a non-positive area are dropped (a facet of zero area is not a facet).
    Returns (normals, areas, info) where `info` counts what was done.
    """
    N = np.asarray(normals, float).reshape(-1, 3)
    a = np.asarray(areas, float).reshape(-1)
    if len(N) != len(a):
        raise ValueError(f"{len(N)} normals but {len(a)} areas")
    nrm = np.linalg.norm(N, axis=1)
    if (nrm == 0).any():
        raise ValueError("a normal vector is zero")
    N = N / nrm[:, None]
    keep = a > 0
    n_dropped = int((~keep).sum())
    N, a = N[keep], a[keep]
    pairs = np.array(sorted(cKDTree(N).query_pairs(merge_tol)))
    n = len(N)
    if len(pairs):
        lab = connected_components(sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]
    else:
        lab = np.arange(n)
    k = lab.max() + 1 if n else 0
    a2 = np.bincount(lab, weights=a, minlength=k)
    N2 = np.column_stack([np.bincount(lab, weights=N[:, j], minlength=k) for j in range(3)])
    N2 /= np.linalg.norm(N2, axis=1, keepdims=True)
    return N2, a2, dict(dropped_nonpositive=n_dropped, merged=int(n - k), kept=int(k))


def project_closure(normals, areas):
    """Weighted projection of the areas onto the closure constraint N^T a = 0:  a_i -> a_i (1 - <u_i, M^{-1} c>),
    c = sum_j a_j u_j, M = sum_j a_j u_j u_j^T (M is invertible iff the normals span R^3).
    It is the projection for the metric weighted by 1/a_i, so facets are changed in proportion to their size: the relative change of
    facet i is |<u_i, M^{-1} c>|, of the order of 3 x the closure defect for well-spread normals."""
    N = np.asarray(normals, float)
    a = np.asarray(areas, float)
    return a * (1 - N @ np.linalg.solve(N.T @ (a[:, None] * N), N.T @ a))


def check_egi(normals, areas, closure_tol=1e-8, merge_tol=1e-9):
    """Diagnose an (normals, areas) pair WITHOUT modifying it and without raising: returns a dict of numbers and booleans,
    with a list `messages` of the problems found and what the toolkit does about each.

    rank / spans_R3     the normals must span R^3 (rank 3); otherwise the measure is carried by a great circle and no bounded polyhedron has it;
    positively_spanning the origin is interior to the convex hull of the normals (the normals are not in a closed half-space);
    closure_defect      |sum_i a_i u_i| / sum_i a_i  (Minkowski's necessary condition; 0 for a polyhedron); `closed` = defect <= closure_tol;
    projection_max_change   largest relative change of an area if the weighted projection onto the closure were applied;
    coincident          number of facets whose normal coincides (within merge_tol) with the normal of an earlier one: they will be merged (areas added);
    nonpositive_areas   number of areas <= 0.
    """
    N = np.asarray(normals, float).reshape(-1, 3)
    a = np.asarray(areas, float).reshape(-1)
    out = dict(m=len(N))
    msgs = []
    nrm = np.linalg.norm(N, axis=1)
    out['zero_normals'] = int((nrm == 0).sum())
    if out['zero_normals']:
        msgs.append(f"{out['zero_normals']} normal vector(s) are zero: error")
        return dict(out, messages=msgs)
    N = N / nrm[:, None]
    out['unit_normals'] = bool(np.abs(nrm - 1).max() < 1e-9)
    if not out['unit_normals']:
        msgs.append("normals are not of unit length: they will be normalised")
    out['nonpositive_areas'] = int((a <= 0).sum())
    if out['nonpositive_areas']:
        msgs.append(f"{out['nonpositive_areas']} area(s) <= 0 (a facet of zero area is dropped; a negative area is an error)")
    pairs = cKDTree(N).query_pairs(merge_tol)
    out['coincident'] = len(set(j for i, j in pairs))
    if out['coincident']:
        msgs.append(f"{out['coincident']} facet(s) have the same normal as another one: they will be merged (areas added)")
    sv = np.linalg.svd(N, compute_uv=False)
    out['rank'] = int((sv > 1e-9 * sv[0]).sum())
    out['spans_R3'] = out['rank'] == 3
    if not out['spans_R3']:
        msgs.append(f"the normals span only a space of dimension {out['rank']}: they must span R^3 (the measure would live on a great circle); error")
    try:
        out['positively_spanning'] = bool((ConvexHull(N).equations[:, 3] < -1e-9).all()) if out['spans_R3'] else False
    except Exception:
        out['positively_spanning'] = False
    if out['spans_R3'] and not out['positively_spanning']:
        msgs.append("the normals lie in a closed half-space (0 is not interior to their convex hull): no bounded polyhedron; error")
    ok = a > 0
    out['area_ratio'] = float(a[ok].max() / a[ok].min()) if ok.any() else float('inf')
    aa = np.where(ok, a, 0.0)
    out['closure_defect'] = float(np.linalg.norm(N.T @ aa) / aa.sum()) if aa.sum() > 0 else float('inf')
    out['closed'] = out['closure_defect'] <= closure_tol
    out['projection_max_change'] = float('nan')
    if not out['closed']:
        if out['spans_R3'] and ok.all():
            out['projection_max_change'] = float(np.max(np.abs(project_closure(N, a) - a) / a))
            msgs.append(f"closure violated: |sum a_i u_i| / sum a_i = {out['closure_defect']:.2e} (tolerance {closure_tol:.0e}); the weighted projection would change the areas by at most "
                        f"{out['projection_max_change']:.1%}; solve_minkowski applies it automatically when this is below `max_change`")
        else:
            msgs.append(f"closure violated: |sum a_i u_i| / sum a_i = {out['closure_defect']:.2e}")
    out['messages'] = msgs
    return out


def prepare_egi(normals, areas, merge_tol=1e-9, project='auto', closure_tol=1e-8, max_change=0.1, warn=True):
    """Make (normals, areas) satisfy the input contract of the solver, reporting every modification. Returns (N, a, info).

    1. normals are rescaled to unit length; zero vectors are an error;
    2. areas equal to 0 are dropped (not a facet), negative areas are an error;
    3. facets whose normals coincide (within `merge_tol`) are MERGED: areas added (Blaschke addition of the point masses);
    4. the normals must span R^3 and not lie in a closed half-space: otherwise error;
    5. closure sum a_i u_i = 0 (relative tolerance `closure_tol`): if violated,
         project='auto'  warn and apply the weighted projection `project_closure` when it changes no area by more than `max_change`
                         (relative; default 10%), otherwise raise (the data are probably not a closed measure: missing facet, inward normals);
         project=True    always project (it still raises if an area would become non-positive);
         project=False   raise.
    `info` records what was done (m_in, m_out, normalised, dropped_zero, merged, closure_defect, projected, projection_max_change).
    With warn=True each modification issues a UserWarning.
    """
    def _warn(msg):
        if warn:
            warnings.warn(msg, UserWarning, stacklevel=4)
    N = np.asarray(normals, float)
    a = np.asarray(areas, float)
    if N.ndim != 2 or N.shape[1] != 3 or a.shape != (len(N),):
        raise ValueError("`normals` must have shape (m, 3) and `areas` shape (m,)")
    if not (np.isfinite(N).all() and np.isfinite(a).all()):
        raise ValueError("the data contain NaN or infinite values")
    info = dict(m_in=len(N), normalised=False, dropped_zero=0, merged=0, closure_defect=0.0, projected=False, projection_max_change=0.0)
    nrm = np.linalg.norm(N, axis=1)
    if (nrm == 0).any():
        raise ValueError("a normal vector is zero")
    if np.abs(nrm - 1).max() > 1e-9:
        info['normalised'] = True
        _warn("normals were not of unit length: normalised")
    N = N / nrm[:, None]
    if (a < 0).any():
        raise ValueError(f"{int((a < 0).sum())} negative area(s): areas are non-negative measures. Measured data with noisy small facets: drop or repair them first")
    z = a == 0
    if z.any():
        info['dropped_zero'] = int(z.sum())
        _warn(f"{int(z.sum())} facet(s) of zero area dropped")
        N, a = N[~z], a[~z]
    N, a, ci = clean_egi(N, a, merge_tol)
    if ci['merged']:
        info['merged'] = ci['merged']
        _warn(f"{ci['merged']} facet(s) with the same normal (within {merge_tol:g}) merged into their neighbour: areas added")
    if len(N) < 4:
        raise ValueError("a polyhedron has at least 4 facets")
    sv = np.linalg.svd(N, compute_uv=False)
    if (sv > 1e-9 * sv[0]).sum() < 3:
        raise ValueError("the normals do not span R^3 (they are coplanar): the measure lives on a great circle and no bounded polyhedron has it")
    if not (ConvexHull(N).equations[:, 3] < -1e-9).all():
        raise ValueError("the normals lie in a closed half-space (0 is not interior to their convex hull): no bounded polyhedron has these normals")
    defect = float(np.linalg.norm(N.T @ a) / a.sum())
    info['closure_defect'] = defect
    if defect > closure_tol:
        if project is False:
            raise ValueError(f"closure violated: |sum a_i u_i| / sum a_i = {defect:.2e} > {closure_tol:.0e}. A closed polyhedron has sum a_i u_i = 0; "
                             "use project='auto' (or True) to apply the weighted projection onto the closure constraint")
        ap = project_closure(N, a)
        if not (ap > 0).all():
            raise ValueError(f"closure violated ({defect:.2e}) and the projection would make an area non-positive: the data are too far from a closed measure")
        change = float(np.max(np.abs(ap - a) / a))
        if project == 'auto' and change > max_change:
            raise ValueError(f"closure violated: |sum a_i u_i| / sum a_i = {defect:.2e}; the weighted projection would change an area by {change:.1%} (> max_change = {max_change:.0%}). "
                             "The data are probably not a closed measure (missing facet? inward normals?). If you really want the projection, pass project=True")
        _warn(f"closure condition sum a_i u_i = 0 not satisfied (relative defect {defect:.2e}): weighted projection applied; largest relative change of an area {change:.2e}")
        info.update(projected=True, projection_max_change=change)
        a = ap
    info['m_out'] = len(N)
    return N, a, info


@dataclass
class MinkowskiSolution:
    """Result of `solve_minkowski`.

    h              support numbers (P = {x : <u_i, x> <= h_i}), canonical gauge (translation removed), scale of the prescribed areas
    vertices, areas, polygons   the polyhedron P(h): vertices, facet areas, facets as lists of vertex indices
    normals, target_areas       the data (after the optional projection onto the closure)
    success        True iff l1_residual < tol_l1 (an empirical flag, see the notebook, not a guarantee)
    stop_reason    'residual' | 'floor' | 'time' | 'failure'  (STOP_MESSAGES gives the sentence)
    max_rel_residual  max_i |a_i(h) - a_i| / a_i;   l1_residual  sum_i |a_i(h) - a_i| / sum_i a_i
    grad_ratio     final / initial norm of the projected gradient
    iterations, evaluations (one evaluation = one half-space intersection), time_s
    prep           what was done to the data before solving: merged facets, dropped zero-area facets, closure defect and the weighted projection (see prepare_egi)
    """
    h: np.ndarray
    vertices: np.ndarray
    areas: np.ndarray
    polygons: list
    normals: np.ndarray
    target_areas: np.ndarray
    success: bool
    stop_reason: str
    max_rel_residual: float
    l1_residual: float
    grad_ratio: float
    iterations: int
    evaluations: int
    time_s: float
    prep: dict = field(default_factory=dict)      # what prepare_egi did to the data (merges, projection, ...)

    @property
    def volume(self):
        return float(np.sum(self.areas * self.h) / 3.0)

    def polyhedron(self):
        """The solution as a `Polyhedron` (for plotting, export, Blaschke sums, ...)."""
        return Polyhedron(self.normals, self.h, self.vertices, self.areas, self.polygons, solution=self)

    def summary(self):
        p = self.prep
        notes = []
        if p.get('merged'):
            notes.append(f"{p['merged']} coincident facet(s) merged")
        if p.get('dropped_zero'):
            notes.append(f"{p['dropped_zero']} zero-area facet(s) dropped")
        if p.get('projected'):
            notes.append(f"closure defect {p['closure_defect']:.1e} -> weighted projection (largest area change {p['projection_max_change']:.1e})")
        prep = ("  data: " + "; ".join(notes) + "\n") if notes else ""
        return (f"{'SUCCESS' if self.success else 'NOT CONVERGED'}: m = {len(self.h)} facets, {len(self.vertices)} vertices, volume {self.volume:.6g}\n" + prep +
                f"  stop: {self.stop_reason} -- {STOP_MESSAGES[self.stop_reason]}\n"
                f"  residuals: max relative per facet {self.max_rel_residual:.2e}, l1 {self.l1_residual:.2e}; gradient reduced by {1 / max(self.grad_ratio, 1e-300):.1e}\n"
                f"  effort: {self.iterations} iterations, {self.evaluations} polyhedron evaluations, {self.time_s:.2f} s")

    def __repr__(self):
        return "MinkowskiSolution(\n" + self.summary() + "\n)"


def solve_minkowski(normals, areas, h0=None, tol=1e-6, tmax=120.0, project='auto', merge_tol=1e-9, tol_l1=1e-5, max_change=0.1, closure_tol=1e-8, verbose=False):
    """Solve the discrete Minkowski problem: find the convex polyhedron whose facet i has outer unit normal u_i and area a_i.

    Parameters
    ----------
    normals : (m, 3) outer normals. They must span R^3 and not lie in a closed half-space (else ValueError). They are normalised, and facets with
              coincident normals (within `merge_tol`) are merged, their areas being added -- with a warning.
    areas   : (m,) non-negative areas (a facet of zero area is dropped). They should be CLOSED: sum_i a_i u_i = 0 (relative tolerance `closure_tol`).
              If they are not (measured data), `project='auto'` (default) warns and applies the WEIGHTED PROJECTION onto the closure constraint
              provided no area changes by more than `max_change` (10 %); beyond that the data are refused as not being a closed measure.
              `project=True` projects whatever the change; `project=False` refuses any closure defect.
    h0      : optional ADMISSIBLE starting support numbers (all m facets of P(h0) must have positive area; m must be the number of facets after merging).
              Default: the constant 0.5 (always admissible; the problem is scale-invariant so the constant is irrelevant).
    tol     : stopping test on max_i |a_i(h) - a_i| / a_i (default 1e-6). The iteration also stops at the numerical floor, and at `tmax` seconds.
    tmax    : wall-clock limit of the iteration, in seconds.
    tol_l1  : success threshold on the l1 residual (default 1e-5, calibrated empirically).

    The polyhedron is unique up to translation (Minkowski's theorem); the result is returned in the canonical gauge, at the scale of the areas.
    `solution.normals` and `solution.target_areas` are the data actually solved (after merging / projection); `solution.prep` says what was done.
    """
    N, a, prep = prepare_egi(normals, areas, merge_tol=merge_tol, project=project, closure_tol=closure_tol, max_change=max_change)
    g = a / a.sum()
    if h0 is None:
        h0 = 0.5 * np.ones(len(N))
    else:
        h0 = np.asarray(h0, float)
        if h0.shape != (len(N),):
            raise ValueError(f"h0 has {h0.size} entries but the problem has {len(N)} facets (after merging coincident normals)")
    try:
        v0, S0, p0 = compute_polytope_and_areas(N, h0)
    except Exception:
        raise ValueError("h0 is not admissible: the polyhedron P(h0) is empty or degenerate")
    if not (S0 > 0).all():
        raise ValueError("h0 is not admissible: at least one facet of P(h0) has zero area (use h0=None)")
    h, t, ev, it, g0, gf = newton_creux_final(N, g, h0, tmax=tmax, tol_residu=tol)
    v, S, p = compute_polytope_and_areas(N, h)
    s = np.sqrt(g.sum() / S.sum())
    S = S * s * s
    res = float(np.max(np.abs(S - g) / g))
    rl1 = float(np.abs(S - g).sum() / g.sum())
    h = canonicalize_h(N, h * s) * np.sqrt(a.sum())
    v, S, p = compute_polytope_and_areas(N, h)
    stop = 'residual' if res < tol else ('floor' if rl1 < tol_l1 else ('time' if t >= tmax else 'failure'))
    sol = MinkowskiSolution(h=h, vertices=v, areas=S, polygons=p, normals=N, target_areas=a, success=bool(rl1 < tol_l1), stop_reason=stop,
                            max_rel_residual=res, l1_residual=rl1, grad_ratio=float(gf / g0) if g0 > 0 else 0.0, iterations=int(it), evaluations=int(ev), time_s=float(t), prep=prep)
    if verbose:
        print(sol.summary())
    return sol


# ======================================================================================================
# Polyhedron container, reading and writing of files
# ======================================================================================================
def _group_planes(N, h, tol):
    """Union-find on the planes (u_i, h_i) closer than `tol` (normals) -- used to merge coplanar triangles of a hull."""
    pts = np.column_stack([N, h])
    pairs = np.array(sorted(cKDTree(pts).query_pairs(tol)))
    n = len(pts)
    if len(pairs) == 0:
        return np.arange(n)
    return connected_components(sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]


class Polyhedron:
    """A convex polyhedron P = {x : <u_i, x> <= h_i} with its vertices, facet areas and facet polygons.

    Build it with `Polyhedron.from_points(P)` (convex hull, coplanar triangles merged), `Polyhedron.from_halfspaces(N, h)`
    or `Polyhedron.from_egi(N, a)` (solves the Minkowski problem). Attributes: normals (m,3), h (m,), vertices (n,3),
    areas (m,), polygons (list of m lists of vertex indices, in cyclic order).
    """

    def __init__(self, normals, h, vertices=None, areas=None, polygons=None, solution=None):
        self.normals = np.asarray(normals, float)
        self.h = np.asarray(h, float)
        if vertices is None:
            vertices, areas, polygons = compute_polytope_and_areas(self.normals, self.h)
        self.vertices, self.areas, self.polygons = np.asarray(vertices, float), np.asarray(areas, float), polygons
        self.solution = solution                       # the MinkowskiSolution if the polyhedron was built by solving
        self._merge_duplicate_vertices()

    # -- construction -------------------------------------------------------------------------------
    @classmethod
    def from_halfspaces(cls, normals, h):
        N = np.asarray(normals, float)
        N = N / np.linalg.norm(N, axis=1, keepdims=True)
        h = np.asarray(h, float)
        v, S, p = compute_polytope_and_areas(N, h)
        act = S > 0                                    # drop redundant half-spaces
        if not act.all():
            N, h = N[act], h[act]
            v, S, p = compute_polytope_and_areas(N, h)
        return cls(N, h, v, S, p)

    @classmethod
    def from_points(cls, points, merge_tol=1e-7):
        """Convex hull of a point cloud; triangles whose planes agree within `merge_tol` (relative to the size) are merged into one facet."""
        P = np.asarray(points, float).reshape(-1, 3)
        c = (P.max(0) + P.min(0)) / 2
        scale = float((P.max(0) - P.min(0)).max())
        if scale == 0:
            raise ValueError("all points coincide")
        Q = (P - c) / scale
        H = ConvexHull(Q)
        N, d = H.equations[:, :3].copy(), -H.equations[:, 3].copy()
        lab = _group_planes(N, d, merge_tol)
        k = lab.max() + 1
        cnt = np.bincount(lab, minlength=k)
        Nm = np.column_stack([np.bincount(lab, weights=N[:, j], minlength=k) for j in range(3)])
        dm = np.bincount(lab, weights=d, minlength=k) / cnt
        nn = np.linalg.norm(Nm, axis=1)
        Nm, dm = Nm / nn[:, None], dm / (nn / cnt)
        poly = cls.from_halfspaces(Nm, dm)
        poly.vertices = poly.vertices * scale + c      # back to the original frame
        poly.h = poly.h * scale + poly.normals @ c
        poly.areas = poly.areas * scale ** 2
        return poly

    @classmethod
    def from_egi(cls, normals, areas, **kwargs):
        """Solve the Minkowski problem for (normals, areas); kwargs are those of `solve_minkowski`. The solution is kept in `.solution`."""
        sol = solve_minkowski(normals, areas, **kwargs)
        return cls(sol.normals, sol.h, sol.vertices, sol.areas, sol.polygons, solution=sol)

    # -- bookkeeping ---------------------------------------------------------------------------------
    def _merge_duplicate_vertices(self, tol_rel=1e-9):
        """Qhull duplicates the vertices of non-simple polyhedra (several facets meeting in one point): merge them and clean the polygons."""
        v = self.vertices
        scale = float((v.max(0) - v.min(0)).max()) or 1.0
        pairs = np.array(sorted(cKDTree(v).query_pairs(tol_rel * scale)))
        n = len(v)
        if len(pairs) == 0:
            return
        lab = connected_components(sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]
        k = lab.max() + 1
        newv = np.column_stack([np.bincount(lab, weights=v[:, j], minlength=k) / np.bincount(lab, minlength=k) for j in range(3)])
        polys = []
        for q in self.polygons:
            if len(q) < 3:
                polys.append([])
                continue
            seq = [int(lab[i]) for i in q]
            clean = [seq[0]] + [x for j, x in enumerate(seq[1:], 1) if x != seq[j - 1]]
            if len(clean) > 1 and clean[0] == clean[-1]:
                clean = clean[:-1]
            polys.append(clean if len(set(clean)) >= 3 else [])
        self.vertices, self.polygons = newv, polys

    @property
    def n_faces(self):
        return int(sum(len(q) >= 3 for q in self.polygons))

    @property
    def n_vertices(self):
        return len(self.vertices)

    @property
    def volume(self):
        return float(np.sum(self.areas * self.h) / 3.0)

    @property
    def surface_area(self):
        return float(self.areas.sum())

    def edges(self):
        """Set of edges as sorted vertex-index pairs."""
        E = set()
        for q in self.polygons:
            for j in range(len(q)):
                a, b = q[j], q[(j + 1) % len(q)]
                if a != b:
                    E.add((min(a, b), max(a, b)))
        return sorted(E)

    def egi(self):
        """The surface area measure: (unit normals, facet areas)."""
        return self.normals.copy(), self.areas.copy()

    def centered(self):
        """A translate whose centroid of vertices is the origin."""
        c = self.vertices.mean(0)
        return Polyhedron(self.normals, self.h - self.normals @ c, self.vertices - c, self.areas, self.polygons)

    def __repr__(self):
        return f"Polyhedron({self.n_faces} faces, {self.n_vertices} vertices, volume {self.volume:.6g}, surface {self.surface_area:.6g})"


# ------------------------------------------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------------------------------------------
def _read_table(path):
    """Numeric table from a text file: delimiter (comma, semicolon, tab, blanks) and header line detected automatically."""
    rows = []
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in '#%':
                continue
            for d in (',', ';', '\t'):
                if d in s:
                    parts = [x.strip() for x in s.split(d)]
                    break
            else:
                parts = s.split()
            try:
                rows.append([float(x) for x in parts if x != ''])
            except ValueError:
                if rows:
                    raise ValueError(f"{path}: non-numeric line after the data began: {s[:60]!r}")
                continue                               # header line
    if not rows:
        raise ValueError(f"{path}: no numeric data found")
    return np.array(rows, float)


def _read_mesh(path):
    """Vertices (n,3) and triangles/polygons (list of index lists) of an OBJ, OFF or STL (ASCII or binary) file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.obj':
        V, F = [], []
        for line in open(path, encoding='utf-8', errors='replace'):
            t = line.split()
            if not t:
                continue
            if t[0] == 'v':
                V.append([float(x) for x in t[1:4]])
            elif t[0] == 'f':
                F.append([int(x.split('/')[0]) - 1 if int(x.split('/')[0]) > 0 else len(V) + int(x.split('/')[0]) for x in t[1:]])
        return np.array(V), F
    if ext == '.off':
        tok = open(path, encoding='utf-8', errors='replace').read().split()
        if tok[0].upper() != 'OFF':
            raise ValueError("not an OFF file")
        nv, nf = int(tok[1]), int(tok[2])
        V = np.array(tok[4:4 + 3 * nv], float).reshape(nv, 3)
        F, p = [], 4 + 3 * nv
        for _ in range(nf):
            k = int(tok[p])
            F.append([int(x) for x in tok[p + 1:p + 1 + k]])
            p += 1 + k
        return V, F
    if ext == '.stl':
        raw = open(path, 'rb').read()
        if raw[:5].lower() == b'solid' and b'facet' in raw[:2000]:
            pts = [[float(x) for x in l.split()[1:4]] for l in raw.decode('utf-8', 'replace').splitlines() if l.strip().startswith('vertex')]
            P = np.array(pts).reshape(-1, 3)
        else:
            nt = int(np.frombuffer(raw[80:84], dtype='<u4')[0])
            rec = np.frombuffer(raw[84:84 + 50 * nt], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
            P = rec['v'].reshape(-1, 3).astype(float)
        V, inv = np.unique(np.round(P, 9), axis=0, return_inverse=True)
        return V, [list(t) for t in inv.reshape(-1, 3)]
    raise ValueError(f"unsupported mesh format {ext!r} (use .obj, .off or .stl)")


MESH_EXT = ('.obj', '.off', '.stl')


def load_egi(path, merge_tol=1e-6, check=True):
    """Read a surface area measure (normals, areas) from a file and DIAGNOSE it.

    * .csv / .txt / .dat : 4 columns  nx, ny, nz, area  (header, comments and any common delimiter allowed);
                           3 columns  = area-weighted normals (the vector a_i u_i), area = |row|;
    * .npz               : arrays `normals` and `areas`;   .npy : array (m, 4);
    * .json              : {"normals": [[...]], "areas": [...]};
    * .obj / .off / .stl : the mesh of a CONVEX polyhedron; face normals and areas are computed and the triangles of one planar face
                           (normals within `merge_tol`) are merged -- the area measure of the mesh. For a mesh written with few digits use a
                           larger value (about 1e-5 for 6-digit text, 1e-4 for binary STL) so that the triangles of one face are recognised as such.
    The data are returned as read (tables are not modified). With `check=True` a UserWarning is issued for each problem found: closure condition
    sum a_i u_i = 0 not satisfied, normals not spanning R^3 or lying in a half-space, coincident normals, non-unit normals, non-positive areas.
    `solve_minkowski` then repairs what can be repaired (merging, normalising, weighted projection onto the closure) and says so.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in MESH_EXT:
        V, F = _read_mesh(path)
        ctr = V.mean(0)
        N, A = [], []
        for f in F:
            f = list(f)
            for j in range(1, len(f) - 1):             # fan triangulation of a polygonal face
                c = np.cross(V[f[j]] - V[f[0]], V[f[j + 1]] - V[f[0]])
                nc = np.linalg.norm(c)
                if nc > 0:
                    cen = (V[f[0]] + V[f[j]] + V[f[j + 1]]) / 3
                    sg = 1.0 if np.dot(c, cen - ctr) >= 0 else -1.0     # orient outward (convex mesh)
                    N.append(sg * c / nc)
                    A.append(0.5 * nc)
        N, A = np.array(N), np.array(A)
    elif ext == '.npz':
        z = np.load(path)
        key = lambda *ks: next(k for k in ks if k in z.files)
        N, A = z[key('normals', 'N')], z[key('areas', 'a', 'A')]
    elif ext == '.npy':
        T = np.load(path)
        N, A = T[:, :3], T[:, 3]
    elif ext == '.json':
        d = json.load(open(path))
        N, A = np.array(d['normals'], float), np.array(d['areas'], float)
    else:
        T = _read_table(path)
        if T.shape[1] == 4:
            N, A = T[:, :3], T[:, 3]
        elif T.shape[1] == 3:
            A = np.linalg.norm(T, axis=1)
            N = T / np.where(A > 0, A, 1)[:, None]
        else:
            raise ValueError(f"{path}: expected 4 columns (nx ny nz area) or 3 (area-weighted normals), found {T.shape[1]}")
    if ext in MESH_EXT:
        N, A, info = clean_egi(N, A, merge_tol)
    if check:
        for msg in check_egi(N, A)['messages']:
            warnings.warn(f"{os.path.basename(path)}: {msg}", UserWarning, stacklevel=2)
    return N, A


def load_points(path):
    """Vertices (or any points) of a polyhedron: a mesh file (.obj/.off/.stl) or a table of 3 columns x, y, z."""
    ext = os.path.splitext(path)[1].lower()
    if ext in MESH_EXT:
        return _read_mesh(path)[0]
    if ext == '.npy':
        return np.load(path)[:, :3]
    T = _read_table(path)
    if T.shape[1] != 3:
        raise ValueError(f"{path}: expected 3 columns x y z")
    return T


def load_polyhedron(path, merge_tol=1e-7, **solver_kwargs):
    """Read a polyhedron from a file, whatever it contains.

    * mesh (.obj/.off/.stl) or table of points (3 columns x, y, z) : convex hull of the points; coplanar triangles are merged when their planes
      agree within `merge_tol` (relative to the size of the polyhedron). Meshes stored with few digits need a larger value: about 1e-5 for
      6-digit text files, 1e-4 for binary STL (single precision);
    * surface area measure (4-column table, .npz, .json) : the Minkowski problem is solved (`solver_kwargs` are those of `solve_minkowski`).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in MESH_EXT:
        return Polyhedron.from_points(_read_mesh(path)[0], merge_tol=merge_tol)
    if ext in ('.npz', '.json'):
        N, A = load_egi(path, merge_tol=merge_tol)
        return Polyhedron.from_egi(N, A, **solver_kwargs)
    if ext == '.npy':
        T = np.load(path)
    else:
        T = _read_table(path)
    if T.shape[1] == 3:
        return Polyhedron.from_points(T, merge_tol=merge_tol)
    if T.shape[1] == 4:
        N, A = T[:, :3], T[:, 3]
        for msg in check_egi(N, A)['messages']:
            warnings.warn(f"{os.path.basename(path)}: {msg}", UserWarning, stacklevel=2)
        return Polyhedron.from_egi(N, A, **solver_kwargs)
    raise ValueError(f"{path}: expected 3 (points) or 4 (normals and areas) columns")


# ------------------------------------------------------------------------------------------------------
# Writing
# ------------------------------------------------------------------------------------------------------
def save_egi(path, normals, areas):
    """Write a surface area measure as CSV with header `nx,ny,nz,area` (or .npz / .json according to the extension)."""
    N, a = np.asarray(normals, float), np.asarray(areas, float)
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npz':
        np.savez(path, normals=N, areas=a)
    elif ext == '.json':
        json.dump(dict(normals=N.tolist(), areas=a.tolist()), open(path, 'w'))
    else:
        np.savetxt(path, np.column_stack([N, a]), delimiter=',', header='nx,ny,nz,area', comments='', fmt='%.17g')


def _outward_polygons(poly):
    """Facets as vertex index lists, oriented counter-clockwise seen from outside (OBJ/OFF convention)."""
    out = []
    for n, q in zip(poly.normals, poly.polygons):
        if len(q) < 3:
            continue
        P = poly.vertices[q]
        # Newell's vector (twice the area vector of the whole polygon) is robust; the cross product of the first three vertices is not,
        # since those can be almost collinear and then give the wrong sign (the face would be written inside out, and drawn black)
        if np.sum(np.cross(P, np.roll(P, -1, axis=0)), axis=0) @ n < 0:
            q = q[::-1]
        if len(q) > 3:
            # viewers triangulate a polygon as a fan from its first vertex: start where the worst fan triangle is best conditioned
            # (a sliver triangle, from three almost collinear vertices, is shaded unpredictably and may be drawn black)
            def worst(s):
                R = P[[(s + i) % len(q) for i in range(len(q))]]            # P = coordinates of the polygon, in the order of q
                T = np.cross(R[1:-1] - R[0], R[2:] - R[0]) @ n
                return T.min()
            q = list(q)
            s = max(range(len(q)), key=worst)
            q = q[s:] + q[:s]
        out.append(list(q))
    return out


def save_polyhedron(poly, path):
    """Write a polyhedron: .obj or .off (polygonal faces, outward orientation; open in MeshLab, Blender, ...),
    .npz (normals, h, vertices, areas) or .csv (the area measure `nx,ny,nz,area`)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.obj':
        with open(path, 'w') as f:
            f.write(f"# convex polyhedron: {poly.n_faces} faces, {poly.n_vertices} vertices\n")
            for v in poly.vertices:
                f.write("v %.17g %.17g %.17g\n" % tuple(v))
            for q in _outward_polygons(poly):
                f.write("f " + " ".join(str(i + 1) for i in q) + "\n")
    elif ext == '.off':
        F = _outward_polygons(poly)
        with open(path, 'w') as f:
            f.write(f"OFF\n{len(poly.vertices)} {len(F)} 0\n")
            for v in poly.vertices:
                f.write("%.17g %.17g %.17g\n" % tuple(v))
            for q in F:
                f.write(f"{len(q)} " + " ".join(map(str, q)) + "\n")
    elif ext == '.npz':
        np.savez(path, normals=poly.normals, h=poly.h, vertices=poly.vertices, areas=poly.areas)
    elif ext in ('.csv', '.txt'):
        save_egi(path, poly.normals, poly.areas)
    else:
        raise ValueError("use .obj, .off, .npz or .csv")


# ======================================================================================================
# Test examples: generators of polyhedra with a prescribed number of faces (several families)
# ======================================================================================================
def zonotope_egi(generators):
    """Area measure of the zonotope  Z = sum_k [-g_k/2, g_k/2]  (Minkowski sum of segments).

    A zonotope with k generators in general position has k(k-1) parallelogram facets: for each pair (i, j) the two facets
    with normals +-g_i x g_j / |g_i x g_j| and area |g_i x g_j| (facets with the same normal, which occur when three generators are coplanar, are merged: areas added). Returns (normals, areas, support numbers h_i = (1/2) sum_k |<g_k, u_i>|).
    """
    G = np.asarray(generators, float)
    I, J = np.triu_indices(len(G), 1)
    C = np.cross(G[I], G[J])
    A = np.linalg.norm(C, axis=1)
    keep = A > 1e-12 * max(A.max(), 1e-300)
    C, A = C[keep], A[keep]
    u = C / A[:, None]
    N, a, _ = clean_egi(np.vstack([u, -u]), np.concatenate([A, A]), merge_tol=1e-9)    # generators in special position give parallel facets: merged
    h = 0.5 * np.abs(N @ G.T).sum(axis=1)
    return N, a, h


def _sphere(rg, n):
    X = rg.normal(size=(n, 3))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _hull_instance(P):
    H = ConvexHull(P)
    return H.equations[:, :3].copy(), -H.equations[:, 3].copy()


def _large_family(fam, m, seed):
    """Families for large instances (cluster, zonotope, anisotropic zonotope)."""
    rg = np.random.default_rng(seed)
    n = int(m) // 2 + 2
    if fam == 'cluster':
        c = _sphere(rg, 6)
        sig = np.array([0.03, 0.05, 0.08, 0.12, 0.2, 0.3])
        k = rg.integers(0, 6, size=int(0.7 * n))
        P1 = c[k] + sig[k, None] * rg.normal(size=(len(k), 3))
        P = np.vstack([P1, _sphere(rg, n - len(k))])
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        N, h = _hull_instance(P)
    elif fam in ('zonotope', 'zonotope_aniso'):
        k = int(np.ceil((1 + np.sqrt(1 + 4 * m)) / 2))
        G = rg.normal(size=(k, 3))
        if fam == 'zonotope_aniso':
            G = G * np.array([1.0, 0.6, 0.15]) * np.exp(0.5 * rg.normal(size=(k, 1)))
        else:
            G = G / np.linalg.norm(G, axis=1, keepdims=True)
        N, a, h = zonotope_egi(G)
        s_ = 1.0 / np.sqrt(a.sum())
        return N, a / a.sum(), canonicalize_h(N, h * s_)
    else:
        raise ValueError(fam)
    v, S, p = compute_polytope_and_areas(N, h)
    act = S > 0
    N, h = N[act], h[act]
    v, S, p = compute_polytope_and_areas(N, h)
    s = 1.0 / np.sqrt(S.sum())
    return N, S / S.sum(), canonicalize_h(N, h * s)


# name -> (internal name, description). `size` is the target number of faces for every family.
EXAMPLE_FAMILIES = {
    'uniform':        ('uniforme',   'random directions, support numbers 1 + small random perturbation: facets of comparable size'),
    'aniso':          ('aniso',      'planes tangent to a strongly anisotropic ellipsoid (axes 10 : 2 : 1)'),
    'truncated_a':    ('tronque_a',  'a simple polyhedron whose vertices are truncated by tiny facets (areas spread over 1.5 decades)'),
    'truncated_b':    ('tronque_b',  'same with a stronger truncation (areas spread over 4 decades): ill-conditioned'),
    'hull':           ('hull',       'convex hull of random points on the sphere: simplicial, facets of very unequal sizes'),
    'wulff':          ('wulff',      'Wulff shape with Miller indices up to L = sqrt(size / 7.9) and random surface energies (crystal-like)'),
    'zonotope':       ('zonotope',   'Minkowski sum of k = ceil((1 + sqrt(1 + 4 size)) / 2) unit segments in random directions: k(k-1) parallelogram facets'),
    'zonotope_aniso': ('zonotope_aniso', 'zonotope with log-normal lengths of generators concentrated near a plane (std. 1 : 0.6 : 0.15)'),
    'cluster':        ('cluster',    'hull of points of very unequal density (six dense caps + background): facet areas over several decades'),
}


@dataclass
class Example:
    """A synthetic instance with known solution: unit-total-area measure (normals, areas) of a polyhedron whose
    canonical support numbers `h_true` are known, so that the reconstruction error can be measured."""
    family: str
    size: int
    seed: int
    normals: np.ndarray
    areas: np.ndarray
    h_true: np.ndarray

    @property
    def m(self):
        return len(self.areas)

    @property
    def area_ratio(self):
        return float(self.areas.max() / self.areas.min())

    def __repr__(self):
        return f"Example({self.family!r}, target {self.size}, seed {self.seed}: m = {self.m} faces, max/min area = {self.area_ratio:.3g})"


def make_example(family, size, seed=1):
    """Generate a polyhedron of the given family with about `size` faces (the actual number is `Example.m`).

    The available families are listed in EXAMPLE_FAMILIES. The instance is deterministic in (family, size, seed); the total area is 1
    (the solver is scale-invariant: multiply the areas by any constant to get the same polyhedron up to scaling).
    """
    if family not in EXAMPLE_FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose among {sorted(EXAMPLE_FAMILIES)}")
    internal = EXAMPLE_FAMILIES[family][0]
    if internal in ('cluster', 'zonotope', 'zonotope_aniso'):
        N, g, hv = _large_family(internal, int(size), seed)
    elif internal == 'wulff':
        N, g, hv = gen('wulff', max(2, int(round(np.sqrt(size / 7.9)))), seed)
    else:
        N, g, hv = gen(internal, int(size), seed)
    return Example(family, int(size), seed, N, g, hv)


def run_example(family, size, seed=1, tmax=120.0, tol=1e-6, verbose=True):
    """Generate an example, solve it and report: faces, area ratio, time, evaluations, stopping test, errors.
    Returns (row, example, solution) where `row` is a dict (one line of the benchmark table)."""
    ex = make_example(family, size, seed)
    sol = solve_minkowski(ex.normals, ex.areas, tmax=tmax, tol=tol)
    row = dict(family=family, target_faces=int(size), faces=ex.m, seed=seed, area_ratio=ex.area_ratio, time_s=sol.time_s, iterations=sol.iterations,
               evaluations=sol.evaluations, stop=sol.stop_reason, max_rel_residual=sol.max_rel_residual,
               support_error=float(erreur(ex.normals, ex.areas, sol.h, ex.h_true)), success=sol.success)
    if verbose:
        print(ex)
        print(sol.summary())
        print(f"  error on the support numbers against the known polyhedron: {row['support_error']:.2e}")
    return row, ex, sol


def benchmark(cases, seed=1, tmax=120.0, tol=1e-6, verbose=True):
    """Run `run_example` on a list of (family, size) and return a pandas DataFrame, one row per case."""
    import pandas as pd
    rows = []
    for fam, size in cases:
        row, ex, sol = run_example(fam, size, seed, tmax=tmax, tol=tol, verbose=False)
        rows.append(row)
        if verbose:
            print(f"{fam:>15s} {size:>7d}: m = {row['faces']:>6d}  {row['time_s']:8.2f} s  {row['evaluations']:>4d} evals  stop = {row['stop']:<8s}  support error {row['support_error']:.1e}", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------
# Small named polyhedra used by the demonstrations
# ------------------------------------------------------------------------------------------------------
def tangent_polyhedron(n_faces, axes=(1.0, 1.0, 1.0), seed=0):
    """Polyhedron with exactly `n_faces` facets circumscribed about the ellipsoid of semi-axes `axes` (random tangent planes)."""
    rg = np.random.default_rng(seed)
    N = _sphere(rg, n_faces)
    return Polyhedron.from_halfspaces(N, np.sqrt(np.sum((N * np.array(axes)) ** 2, axis=1)))


def _fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    ph = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)])


def bevelled_cube(d110=1.20, d111=1.45, d210=0.955):
    """Cube of half-side 1 whose edges ({110} planes), corners ({111}) and then the remaining sharp edges ({210}) are bevelled: 6 + 12 + 8 + 24 = 50 faces."""
    N100 = np.array([[(s if i == j else 0) for j in range(3)] for i in range(3) for s in (1, -1)], float)
    N110 = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if sum(abs(x) for x in v) == 2], float) / np.sqrt(2)
    N111 = np.array(list(itertools.product((-1, 1), repeat=3)), float) / np.sqrt(3)
    N210 = []
    for p in itertools.permutations((2, 1, 0)):
        for s in itertools.product((-1, 1), repeat=3):
            v = np.array(p) * np.array(s)
            if not any((v == w).all() for w in N210):
                N210.append(v)
    N210 = np.array(N210, float) / np.sqrt(5)
    n0 = np.vstack([N100, N110, N111])
    h0 = np.r_[np.ones(6), d110 * np.ones(12), d111 * np.ones(8)]
    v0, S0, p0 = compute_polytope_and_areas(n0, h0)
    h210 = d210 * np.array([np.max(v0 @ n) for n in N210])
    return Polyhedron.from_halfspaces(np.vstack([n0, N210]), np.r_[h0, h210])


def standing_ellipsoid(n_faces=40, axes=(0.9, 0.9, 1.7)):
    """Planes tangent to an ellipsoid of revolution about the z axis: the six normals +-e_i (shared with the cube) and n_faces - 6 Fibonacci directions."""
    base = np.array([[(s if i == j else 0) for j in range(3)] for i in range(3) for s in (1, -1)], float)
    F = _fibonacci_sphere(70)
    F = F[[np.min(np.linalg.norm(base - f, axis=1)) > 0.30 for f in F]]
    F = F[np.round(np.linspace(0, len(F) - 1, n_faces - 6)).astype(int)]
    n = np.vstack([base, F])
    return Polyhedron.from_halfspaces(n, np.sqrt(np.sum((n * np.array(axes)) ** 2, axis=1)))


# ======================================================================================================
# Visualisation
# ======================================================================================================
ORIGIN_COLORS = {0: '#1f77b4', 1: '#ff7f0e', 2: '#2ca02c', 3: '#d62728'}      # first / second / both / mixed (edge-edge)


def _facet_colors(poly, color, cmap, face_colors):
    """Per-facet RGBA array. color: 'log_area' | 'area' | 'none' | any matplotlib colour; face_colors overrides (array (m,4) or list of colours)."""
    m = len(poly.polygons)
    if face_colors is not None:
        return matplotlib.colors.to_rgba_array(face_colors), None
    if color in ('log_area', 'area'):
        x = np.log10(np.maximum(poly.areas, 1e-300)) if color == 'log_area' else poly.areas
        lo, hi = float(x.min()), float(x.max())
        norm = matplotlib.colors.Normalize(lo, hi if hi > lo else lo + 1)
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        return sm.to_rgba(x), sm
    return np.tile(matplotlib.colors.to_rgba(color), (m, 1)), None


def plot_polyhedron(poly, ax=None, color='log_area', cmap='viridis', face_colors=None, title=None, view=(22, 35), edges='auto',
                    alpha=1.0, colorbar=False, title_size=10, figsize=(6, 6)):
    """Draw a polyhedron (3D, matplotlib).

    color        'log_area' (default: facets coloured by log10 of their area), 'area', or one matplotlib colour;
    face_colors  one colour per facet (overrides `color`), e.g. to show the origin of the facets of a sum;
    edges        'auto' (facet outlines unless there are more than 4000 facets), True or False;
    view         (elevation, azimuth) in degrees.
    Returns the axes.  Polyhedra of 50 000 facets are drawn in about a minute.
    """
    own = ax is None
    if own:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
    idx = [i for i, q in enumerate(poly.polygons) if len(q) >= 3]
    cols, sm = _facet_colors(poly, color, cmap, face_colors)
    show_edges = (len(idx) <= 4000) if edges == 'auto' else bool(edges)
    ax.add_collection3d(Poly3DCollection([poly.vertices[poly.polygons[i]] for i in idx], facecolors=cols[idx], edgecolors='k' if show_edges else 'none',
                                         linewidths=0.35 if show_edges else 0, alpha=alpha), autolim=False)
    v = poly.vertices
    c = (v.max(0) + v.min(0)) / 2
    r = (v.max(0) - v.min(0)).max() / 2 * 1.02
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(*view)
    if title is not None:
        ax.set_title(title, fontsize=title_size)
    if colorbar and sm is not None:
        plt.colorbar(sm, ax=ax, shrink=0.55, pad=0.02, label='log$_{10}$ facet area' if color == 'log_area' else 'facet area')
    return ax


def plot_gallery(panels, legend=None, ncols=None, figsize=None, view=(22, 35), title_size=10):
    """Several polyhedra side by side. `panels`: list of dicts {poly, title, face_colors (optional), color (optional)}.
    `legend`: list of (label, colour) shown under the panels. Returns the figure."""
    n = len(panels)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=figsize or (4.2 * ncols, 4.4 * nrows + (0.5 if legend else 0)))
    for k, p in enumerate(panels):
        ax = fig.add_subplot(nrows, ncols, k + 1, projection='3d')
        plot_polyhedron(p['poly'], ax=ax, color=p.get('color', 'log_area'), face_colors=p.get('face_colors'), title=p.get('title'), view=p.get('view', view), title_size=title_size)
    if legend:
        for j, (lab, col) in enumerate(legend):
            fig.text(0.04 + j * (0.92 / len(legend)), 0.02, '■ ' + lab, color=col, fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.07 if legend else 0.02, wspace=0.0)
    return fig


# ======================================================================================================
# Blaschke sum, Minkowski sum, mixed body
# ======================================================================================================
def _as_egi(x):
    """Accept a Polyhedron, a MinkowskiSolution or a (normals, areas) pair."""
    if isinstance(x, Polyhedron):
        return x.normals, x.areas
    if isinstance(x, MinkowskiSolution):
        return x.normals, x.areas
    N, a = x
    return np.asarray(N, float), np.asarray(a, float)


@dataclass
class BlaschkeResult:
    """Blaschke combination  sum_i w_i . P_i : its area measure and the polyhedron realising it.
    origin[j] is a bit mask: bit i is set when the facet normal j occurs in P_i (for two summands: 1 = first only, 2 = second only, 3 = both)."""
    polyhedron: Polyhedron
    normals: np.ndarray
    areas: np.ndarray
    origin: np.ndarray
    solution: MinkowskiSolution

    def face_colors(self, colors=None):
        """Colours of the facets by origin (two summands): blue = first only, orange = second only, green = common normal."""
        c = colors or {1: ORIGIN_COLORS[0], 2: ORIGIN_COLORS[1], 3: ORIGIN_COLORS[2]}
        return [c.get(int(o), '#999999') for o in self.origin]


def blaschke_sum(parts, weights=None, merge_tol=1e-8, **solver_kwargs):
    """Blaschke combination of polyhedra (or of area measures) given as Polyhedron / (normals, areas).

    The Blaschke sum  P_1 # ... # P_k  with weights w_i  is the polyhedron, unique up to translation, whose surface area measure is
    sum_i w_i S(P_i; .): areas of equal normals are ADDED (Minkowski addition adds support functions, Blaschke addition adds area measures).
    It exists whenever the summands are polyhedra (the sum of closed measures is closed). It is computed by solving a Minkowski problem.
    A weight w scales the areas by w, i.e. the lengths by sqrt(w).
    """
    egis = [_as_egi(p) for p in parts]
    w = np.ones(len(egis)) if weights is None else np.asarray(weights, float)
    N = np.vstack([e[0] for e in egis])
    a = np.concatenate([wi * e[1] for wi, e in zip(w, egis)])
    bit = np.concatenate([np.full(len(e[1]), 1 << i, dtype=np.int64) for i, e in enumerate(egis)])
    n = len(N)
    pairs = np.array(sorted(cKDTree(N).query_pairs(merge_tol)))
    lab = connected_components(sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1] if len(pairs) else np.arange(n)
    k = lab.max() + 1
    A = np.bincount(lab, weights=a, minlength=k)
    Nm = np.column_stack([np.bincount(lab, weights=N[:, j], minlength=k) for j in range(3)])
    Nm /= np.linalg.norm(Nm, axis=1, keepdims=True)
    org = np.zeros(k, dtype=np.int64)
    np.bitwise_or.at(org, lab, bit)
    poly = Polyhedron.from_egi(Nm, A, **solver_kwargs)
    return BlaschkeResult(poly, Nm, A, org, poly.solution)


def minkowski_sum(P, Q, merge_tol=1e-7, max_points=6_000_000):
    """Minkowski sum P + Q = {p + q}: convex hull of the pairwise sums of the vertices (support functions add)."""
    if len(P.vertices) * len(Q.vertices) > max_points:
        raise ValueError(f"{len(P.vertices)} x {len(Q.vertices)} vertex pairs exceed max_points={max_points}; raise it if memory allows")
    pts = (P.vertices[:, None, :] + Q.vertices[None, :, :]).reshape(-1, 3)
    return Polyhedron.from_points(pts, merge_tol=merge_tol)


def normal_origin(normals, NP, NQ, tol=1e-6):
    """For each normal: 0 = facet normal of P only, 1 = of Q only, 2 = of both, 3 = of neither (an edge-edge facet of the Minkowski sum)."""
    inP = cKDTree(NP).query(normals)[0] < tol
    inQ = cKDTree(NQ).query(normals)[0] < tol
    return np.where(inP & inQ, 2, np.where(inP, 0, np.where(inQ, 1, 3)))


def _edge_data(P):
    """Edges of P with their two adjacent facet normals: (direction vectors, adjacent normals f1, f2 oriented so that (f1 x f2).t > 0)."""
    face_of = defaultdict(list)
    for i, q in enumerate(P.polygons):
        if len(q) < 3:
            continue
        for j in range(len(q)):
            a, b = q[j], q[(j + 1) % len(q)]
            if a != b:
                face_of[(min(a, b), max(a, b))].append(i)
    E, F1, F2 = [], [], []
    for (a, b), fs in face_of.items():
        if len(fs) != 2:
            continue
        E.append(P.vertices[b] - P.vertices[a])
        F1.append(P.normals[fs[0]])
        F2.append(P.normals[fs[1]])
    E, F1, F2 = np.array(E), np.array(F1), np.array(F2)
    t = E / np.linalg.norm(E, axis=1, keepdims=True)
    flip = np.einsum('ij,ij->i', np.cross(F1, F2), t) < 0
    F1[flip], F2[flip] = F2[flip].copy(), F1[flip].copy()
    return E, F1, F2


def _in_arc(n, t, F1, F2):
    """n (rows) lies on the arc from F1 to F2 of the normal cone of an edge of direction t (all broadcastable (..., 3))."""
    s1 = np.einsum('...j,...j->...', t, np.cross(F1, n))
    s2 = np.einsum('...j,...j->...', t, np.cross(n, F2))
    return (s1 >= 0) & (s2 >= 0) & (np.einsum('...j,...j->...', n, F1 + F2) > 0)


def _mixed_area_2d(K, L, n):
    """Mixed area V(K, L) = (A(K+L) - A(K) - A(L)) / 2 of two convex polygons lying in planes orthogonal to n (3D points, any order)."""
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0])
    u = np.cross(n, t)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    pr = lambda X: np.column_stack([X @ u, X @ v])
    K2, L2 = pr(K), pr(L)
    S = (K2[:, None, :] + L2[None, :, :]).reshape(-1, 2)
    return 0.5 * (ConvexHull(S).volume - ConvexHull(K2).volume - ConvexHull(L2).volume)


def _face_with_support(F, n, VQ, NQ, polyQ, kdQ, tol):
    """V(F, support set of Q at n) for a facet polygon F (3D points) of P with outer normal n: 0 for a vertex, l*w/2 for an edge, a 2D mixed area for a facet."""
    d, j = kdQ.query(n)
    if d < 1e-7:
        return _mixed_area_2d(F, VQ[polyQ[j]], n)
    h = VQ @ n
    S = VQ[h >= h.max() - tol]
    if len(S) < 2:
        return 0.0
    c = S - S.mean(0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    t = vt[0]
    ell = np.ptp(S @ t)
    if ell <= tol:
        return 0.0
    perp = np.cross(n, t)
    w = np.ptp(F @ perp)
    return 0.5 * ell * w


def mixed_area_measure(P, Q, tol_rel=1e-7, max_pairs=3e8, chunk=1_000_000):
    """Surface area measure S(P, Q; .) of the mixed body M(P, Q), computed DIRECTLY from the faces and edges (no Minkowski sum).

    P + Q = P # Q # 2 M(P, Q): the area of the facet of P + Q with normal u is  A_P(u) + A_Q(u) + 2 M(u), where M(u) is the mixed area V(F_P(u), F_Q(u))
    of the supporting faces of P and Q in direction u. Only three kinds of directions carry mass:
      * edge-edge: e_1 in P, e_2 in Q non-parallel, u = +-(e_1 x e_2)/|e_1 x e_2| lying in both normal-cone arcs:  M(u) = |e_1 x e_2| / 2;
      * facet of P (normal u) against an edge or a facet of Q (and symmetrically): a mixed area of polygons, l w / 2 for polygon and segment;
      * the facets that P and Q have in common are the facet-facet case of the previous item.
    Cost O(E_P E_Q) (E = number of edges) vectorised; the `indirect` route of `mixed_body` scales better for several thousand faces.
    Returns (normals, M) with M > 0.
    """
    VP, VQ = P.vertices, Q.vertices
    scale = max(np.ptp(VP, axis=0).max(), np.ptp(VQ, axis=0).max())
    tol = tol_rel * scale
    idP = [i for i, q in enumerate(P.polygons) if len(q) >= 3]
    idQ = [i for i, q in enumerate(Q.polygons) if len(q) >= 3]
    NP, NQ = P.normals[idP], Q.normals[idQ]
    polyP, polyQ = [P.polygons[i] for i in idP], [Q.polygons[i] for i in idQ]
    kdP, kdQ = cKDTree(NP), cKDTree(NQ)
    dirs, vals = [], []
    # 1. edge-edge ---------------------------------------------------------------------------------------
    EP, P1, P2 = _edge_data(P)
    EQ, Q1, Q2 = _edge_data(Q)
    if len(EP) * len(EQ) > max_pairs:
        raise ValueError(f"{len(EP)} x {len(EQ)} edge pairs exceed max_pairs; use mixed_body(..., method='indirect') for large polyhedra")
    lP, lQ = np.linalg.norm(EP, axis=1), np.linalg.norm(EQ, axis=1)
    tP, tQ = EP / lP[:, None], EQ / lQ[:, None]
    step = max(1, int(chunk // max(len(EQ), 1)))
    for s in range(0, len(EP), step):
        sl = slice(s, s + step)
        C = np.cross(EP[sl, None, :], EQ[None, :, :])
        nc = np.linalg.norm(C, axis=2)
        ii, jj = np.where(nc > 1e-7 * lP[sl, None] * lQ[None, :])
        if len(ii) == 0:
            continue
        i_abs = ii + s
        for sg in (1.0, -1.0):
            n = sg * C[ii, jj] / nc[ii, jj, None]
            ok = _in_arc(n, tP[i_abs], P1[i_abs], P2[i_abs]) & _in_arc(n, tQ[jj], Q1[jj], Q2[jj])
            if not ok.any():
                continue
            n_ok = n[ok]
            far = (kdP.query(n_ok)[0] > 1e-7) & (kdQ.query(n_ok)[0] > 1e-7)      # facet normals are handled below
            dirs.append(n_ok[far])
            vals.append(0.5 * nc[ii, jj][ok][far])
    # 2. facets of P against Q, 3. facets of Q against P (normals common to both counted once, in 2) ------------
    for k, n in enumerate(NP):
        v = _face_with_support(VP[polyP[k]], n, VQ, NQ, polyQ, kdQ, tol)
        if v > 0:
            dirs.append(n[None, :])
            vals.append(np.array([v]))
    for k, n in enumerate(NQ):
        if kdP.query(n)[0] < 1e-7:
            continue
        v = _face_with_support(VQ[polyQ[k]], n, VP, NP, polyP, kdP, tol)
        if v > 0:
            dirs.append(n[None, :])
            vals.append(np.array([v]))
    if not dirs or sum(len(d) for d in dirs) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    D, V = np.vstack(dirs), np.concatenate(vals)
    keep = V > 1e-12 * V.max()
    D, V = D[keep], V[keep]
    Dm, Vm, info = clean_egi(D, V, merge_tol=1e-9)
    return Dm, Vm


def mixed_area_measure_indirect(P, Q, PQ=None, tol=1e-6):
    """The same measure obtained from the Minkowski sum:  M(u) = (A_{P+Q}(u) - A_P(u) - A_Q(u)) / 2  on the facet normals of P + Q.
    Returns (normals, M, P+Q); entries below 1e-9 of the maximum are dropped."""
    PQ = minkowski_sum(P, Q) if PQ is None else PQ
    def on(poly, u):
        d, j = cKDTree(poly.normals).query(u)
        return np.where(d < tol, poly.areas[j], 0.0)
    M = 0.5 * (PQ.areas - on(P, PQ.normals) - on(Q, PQ.normals))
    keep = M > 1e-9 * M.max()
    return PQ.normals[keep], M[keep], PQ


@dataclass
class MixedBodyResult:
    """Everything shown in the figure of the mixed body: P, Q, P + Q, the measure of M(P, Q), the body M(P, Q), and the checks."""
    P: Polyhedron
    Q: Polyhedron
    sum: Polyhedron
    normals: np.ndarray
    measure: np.ndarray
    body: Polyhedron
    solution: MinkowskiSolution
    identity_error: float          # max_u |A_{P+Q}(u) - A_P(u) - A_Q(u) - 2 M(u)| / (total area of P + Q)
    stray_mass: float              # mass of M on normals that are not facet normals of P + Q (must be 0)

    def origin_of_sum(self):
        return normal_origin(self.sum.normals, self.P.normals, self.Q.normals)

    def origin_of_body(self):
        return normal_origin(self.body.normals, self.P.normals, self.Q.normals)

    def face_colors(self, which):
        o = self.origin_of_sum() if which == 'sum' else self.origin_of_body()
        return [ORIGIN_COLORS[int(k)] for k in o]


def mixed_body(P, Q, method='direct', **solver_kwargs):
    """Mixed body M(P, Q) of two convex polyhedra, the body whose area measure is S(P, Q; .), with P + Q = P # Q # 2 M(P, Q).

    method='direct'   : combinatorial construction from faces and edges (`mixed_area_measure`);
    method='indirect' : by subtraction on the Minkowski sum (`mixed_area_measure_indirect`).
    In both cases the Minkowski sum is also computed (it is part of the illustration) and the identity
    A_{P+Q} = A_P + A_Q + 2 M is verified on every facet of P + Q. M(P, Q) is then realised by the solver.
    The body is defined up to translation; P and Q are used with their own scale (areas in squared length units).
    """
    PQ = minkowski_sum(P, Q)
    if method == 'direct':
        N, M = mixed_area_measure(P, Q)
    elif method == 'indirect':
        N, M, _ = mixed_area_measure_indirect(P, Q, PQ)
    else:
        raise ValueError("method must be 'direct' or 'indirect'")
    # check the identity on the facets of P + Q
    kd = cKDTree(N)
    d, j = kd.query(PQ.normals)
    Mu = np.where(d < 1e-6, M[np.minimum(j, len(M) - 1)], 0.0)
    def on(poly):
        dd, jj = cKDTree(poly.normals).query(PQ.normals)
        return np.where(dd < 1e-6, poly.areas[jj], 0.0)
    err = float(np.max(np.abs(PQ.areas - on(P) - on(Q) - 2 * Mu)) / PQ.areas.sum())
    dd2 = cKDTree(PQ.normals).query(N)[0]
    stray = float(M[dd2 > 1e-6].sum() / M.sum())
    body = Polyhedron.from_egi(N, M, **solver_kwargs)
    return MixedBodyResult(P, Q, PQ, N, M, body, body.solution, err, stray)


def plot_blaschke(res, A, B, names=('A', 'B'), view=(22, 35)):
    """Figure: A, B and A # B, the facets of the sum coloured by the origin of their normal."""
    P = [dict(poly=A, color=ORIGIN_COLORS[0], title=f"{names[0]} ({A.n_faces} faces; area {A.surface_area:.4g})"),
         dict(poly=B, color=ORIGIN_COLORS[1], title=f"{names[1]} ({B.n_faces} faces; area {B.surface_area:.4g})"),
         dict(poly=res.polyhedron, face_colors=res.face_colors(), title=f"{names[0]} # {names[1]} ({res.polyhedron.n_faces} faces; area {res.polyhedron.surface_area:.4g})")]
    return plot_gallery(P, legend=[(f"normal of {names[0]} only", ORIGIN_COLORS[0]), (f"normal of {names[1]} only", ORIGIN_COLORS[1]), ("common normal", ORIGIN_COLORS[2])], view=view)


def plot_mixed_body(res, names=('P', 'Q'), view=(22, 35)):
    """Figure: P, Q, P + Q (facets coloured by origin) and M(P, Q)."""
    oS, oB = res.origin_of_sum(), res.origin_of_body()
    cnt = lambda o: [int((o == k).sum()) for k in range(4)]
    cS, cB = cnt(oS), cnt(oB)
    panels = [dict(poly=res.P, color=ORIGIN_COLORS[0], title=f"{names[0]} ({res.P.n_faces} faces)"),
              dict(poly=res.Q, color=ORIGIN_COLORS[1], title=f"{names[1]} ({res.Q.n_faces} faces)"),
              dict(poly=res.sum, face_colors=res.face_colors('sum'), title=f"{names[0]} + {names[1]} ({res.sum.n_faces} faces)\n{cS[0]} + {cS[1]} + {cS[2]} + {cS[3]}"),
              dict(poly=res.body, face_colors=res.face_colors('body'), title=f"M({names[0]},{names[1]}) ({res.body.n_faces} faces)\n" + " + ".join(str(x) for x in cB if x))]
    leg = [(f"normal of {names[0]} only", ORIGIN_COLORS[0]), (f"normal of {names[1]} only", ORIGIN_COLORS[1]), ("normal common to both", ORIGIN_COLORS[2]), ("mixed edge-edge facet", ORIGIN_COLORS[3])]
    return plot_gallery(panels, legend=leg, view=view)


# ======================================================================================================
# Command line:  python minkowski_toolkit.py {solve,example,blaschke,mixed} ...
# ======================================================================================================
def _report_and_save(poly, out, png, title):
    if out:
        save_polyhedron(poly, out)
        print(f"polyhedron written to {out}")
    if png:
        matplotlib.use('Agg')
        ax = plot_polyhedron(poly, title=title, colorbar=True)
        ax.figure.savefig(png, dpi=150, bbox_inches='tight')
        print(f"figure written to {png}")


def main(argv=None):
    """Command-line entry point; data errors are reported on one line (exit code 2) instead of a traceback."""
    try:
        return _main(argv)
    except ValueError as e:
        print('error:', e, file=sys.stderr)
        return 2


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='minkowski_toolkit', description="Minkowski problem for convex polyhedra: solver, Blaschke sum, mixed body.")
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('solve', help="polyhedron from a file of normals and areas")
    s.add_argument('input', help="CSV (nx,ny,nz,area), .npz, .json, or a convex mesh .obj/.off/.stl")
    s.add_argument('-o', '--output', help=".obj, .off, .npz or .csv")
    s.add_argument('--png', help="save a picture")
    s.add_argument('--tol', type=float, default=1e-6)
    s.add_argument('--tmax', type=float, default=120.0)
    s.add_argument('--closure', choices=['auto', 'project', 'strict'], default='auto', help="areas not closed (sum a_i u_i != 0): 'auto' = weighted projection if it changes no area by more than 10%% (default), 'project' = always, 'strict' = refuse")
    s.add_argument('--merge-tol', type=float, default=1e-6, help="merge normals closer than this (meshes with few digits: 1e-5)")
    e = sub.add_parser('example', help="generate and solve a test example")
    e.add_argument('family', choices=sorted(EXAMPLE_FAMILIES))
    e.add_argument('size', type=int, help="target number of faces")
    e.add_argument('--seed', type=int, default=1)
    e.add_argument('--tmax', type=float, default=120.0)
    e.add_argument('-o', '--output')
    e.add_argument('--png')
    b = sub.add_parser('blaschke', help="Blaschke sum of two polyhedra given by files")
    b.add_argument('A')
    b.add_argument('B')
    b.add_argument('--weights', type=float, nargs=2, default=[1.0, 1.0])
    b.add_argument('--merge-tol', type=float, default=1e-7, help="coplanar-triangle tolerance when a polyhedron is read from a mesh (rounded meshes: 1e-5)")
    b.add_argument('-o', '--output')
    b.add_argument('--png')
    m = sub.add_parser('mixed', help="mixed body M(P, Q) of two polyhedra given by files")
    m.add_argument('P')
    m.add_argument('Q')
    m.add_argument('--method', choices=['direct', 'indirect'], default='direct')
    m.add_argument('--merge-tol', type=float, default=1e-7, help="coplanar-triangle tolerance when a polyhedron is read from a mesh (rounded meshes: 1e-5)")
    m.add_argument('-o', '--output')
    m.add_argument('--png')
    a = ap.parse_args(argv)
    if a.cmd == 'solve':
        N, A = load_egi(a.input, merge_tol=a.merge_tol)
        sol = solve_minkowski(N, A, tol=a.tol, tmax=a.tmax, project={'auto': 'auto', 'project': True, 'strict': False}[a.closure])
        print(sol.summary())
        _report_and_save(sol.polyhedron(), a.output, a.png, os.path.basename(a.input))
        return 0 if sol.success else 1
    if a.cmd == 'example':
        row, ex, sol = run_example(a.family, a.size, a.seed, tmax=a.tmax)
        _report_and_save(sol.polyhedron(), a.output, a.png, f"{a.family}, {ex.m} faces")
        return 0 if sol.success else 1
    if a.cmd == 'blaschke':
        A, B = load_polyhedron(a.A, merge_tol=a.merge_tol), load_polyhedron(a.B, merge_tol=a.merge_tol)
        r = blaschke_sum([A, B], weights=a.weights)
        print(r.solution.summary())
        _report_and_save(r.polyhedron, a.output, a.png, "Blaschke sum")
        return 0 if r.solution.success else 1
    if a.cmd == 'mixed':
        P, Q = load_polyhedron(a.P, merge_tol=a.merge_tol), load_polyhedron(a.Q, merge_tol=a.merge_tol)
        r = mixed_body(P, Q, method=a.method)
        print(f"identity A(P+Q) = A(P) + A(Q) + 2M: max error {r.identity_error:.2e} (relative to the area of P+Q)")
        print(r.solution.summary())
        _report_and_save(r.body, a.output, a.png, "mixed body")
        return 0 if r.solution.success else 1


if __name__ == '__main__':
    sys.exit(main())
