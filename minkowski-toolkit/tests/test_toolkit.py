"""Smoke and regression tests of minkowski_toolkit (run: pytest -q)."""
import os, sys, json, struct, tempfile
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import minkowski_toolkit as mt
from scipy.spatial import cKDTree


def test_zonotope_instance_size_and_solution():
    ex = mt.make_example('zonotope', 2000, seed=1)
    assert ex.m == 2070                                      # k = 46 generators, k(k-1) facets
    sol = mt.solve_minkowski(ex.normals, ex.areas)
    assert sol.success and sol.stop_reason == 'residual'
    assert mt.erreur(ex.normals, ex.areas, sol.h, ex.h_true) < 1e-9


@pytest.mark.parametrize('family', sorted(mt.EXAMPLE_FAMILIES))
def test_every_family_is_solved(family):
    row, ex, sol = mt.run_example(family, 250, seed=1, tmax=60, verbose=False)
    assert sol.success, (family, sol.stop_reason, sol.l1_residual)
    assert row['support_error'] < 1e-3


def test_scale_invariance_and_output_scale():
    ex = mt.make_example('hull', 200, seed=2)
    s1 = mt.solve_minkowski(ex.normals, ex.areas)
    s2 = mt.solve_minkowski(ex.normals, 7.0 * ex.areas)
    assert np.allclose(s2.h, np.sqrt(7.0) * s1.h, rtol=1e-6, atol=1e-9)
    assert abs(s2.areas.sum() - 7.0 * ex.areas.sum()) < 1e-6


def test_input_contract_errors():
    P = mt.bevelled_cube()
    N, a = P.egi()
    with pytest.raises(ValueError, match='negative'):
        mt.solve_minkowski(N, -a)
    with pytest.raises(ValueError, match='admissible'):
        mt.solve_minkowski(N, a, h0=np.linspace(0.1, 5, len(a)))
    th = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    with pytest.raises(ValueError, match='span R\\^3'):                                  # coplanar normals
        mt.solve_minkowski(np.c_[np.cos(th), np.sin(th), 0 * th], np.ones(8))
    up = N[N[:, 2] > 0]
    with pytest.raises(ValueError, match='half-space'):                                  # normals in a half-space
        mt.solve_minkowski(up, np.ones(len(up)))
    with pytest.raises(ValueError, match='NaN'):
        mt.solve_minkowski(N, np.r_[a[:-1], np.nan])


def test_closure_is_checked_reported_and_projected():
    P = mt.bevelled_cube()
    N, a = P.egi()
    noisy = a * (1 + 0.01 * np.random.default_rng(0).normal(size=len(a)))
    rep = mt.check_egi(N, noisy)
    assert not rep['closed'] and rep['spans_R3'] and rep['positively_spanning'] and any('closure' in m for m in rep['messages'])
    with pytest.raises(ValueError, match='closure violated'):
        mt.solve_minkowski(N, noisy, project=False)                                     # strict
    with pytest.warns(UserWarning, match='weighted projection applied'):
        sol = mt.solve_minkowski(N, noisy)                                              # default 'auto'
    assert sol.success and sol.prep['projected'] and sol.prep['closure_defect'] > 1e-5
    assert np.linalg.norm(sol.normals.T @ sol.target_areas) / sol.target_areas.sum() < 1e-12   # the data actually solved are closed
    assert 'weighted projection' in sol.summary()
    # data far from a closed measure are refused in 'auto' mode, projected on request
    bad = a * np.random.default_rng(1).uniform(0.3, 3.0, size=len(a))
    with pytest.raises(ValueError, match='max_change'):
        mt.solve_minkowski(N, bad)
    with pytest.warns(UserWarning):
        mt.solve_minkowski(N, bad, project=True)


def test_coincident_facets_unit_normals_and_zero_areas():
    P = mt.bevelled_cube()
    N, a = P.egi()
    N2 = np.vstack([N, 2.0 * N[:3]])                                 # three facets split in two parts with the same (non-unit) normal
    a2 = np.r_[a, 0.3 * a[:3]]
    a2[:3] *= 0.7
    a2 = np.r_[a2, 0.0]
    N2 = np.vstack([N2, [0.0, 0.0, 1.0]])                            # and one facet of zero area
    with pytest.warns(UserWarning) as rec:
        sol = mt.solve_minkowski(N2, a2)
    text = ' '.join(str(r.message) for r in rec)
    assert 'merged' in text and 'unit length' in text and 'zero area' in text
    assert sol.success and sol.prep['merged'] == 3 and sol.prep['dropped_zero'] == 1 and len(sol.h) == 50
    assert abs(sol.volume - P.volume) < 1e-4 * P.volume


def test_load_egi_warns_about_the_data(tmp_path):
    P = mt.bevelled_cube()
    N, a = P.egi()
    f = str(tmp_path / 'noisy.csv')
    mt.save_egi(f, N, a * (1 + 0.01 * np.random.default_rng(0).normal(size=len(a))))
    with pytest.warns(UserWarning, match='closure violated'):
        mt.load_egi(f)


def test_file_round_trips(tmp_path):
    P = mt.bevelled_cube()
    N0, a0 = P.egi()
    for ext in ('.obj', '.off', '.npz', '.csv', '.json'):
        f = str(tmp_path / ('p' + ext))
        if ext == '.json':
            mt.save_egi(f, N0, a0)
        else:
            mt.save_polyhedron(P, f)
        N, a = mt.load_egi(f)
        assert len(a) == 50 and abs(a.sum() - a0.sum()) < 1e-9
        Q = mt.load_polyhedron(f)
        assert Q.n_faces == 50 and abs(Q.volume - P.volume) < 1e-5 * P.volume
    # area-weighted normals
    f = str(tmp_path / 'w.txt')
    np.savetxt(f, N0 * a0[:, None])
    N, a = mt.load_egi(f)
    assert np.allclose(np.sort(a), np.sort(a0))
    # STL, ASCII and binary (coplanar triangles recognised with a looser tolerance for single precision)
    T = [(P.vertices[q[0]], P.vertices[q[j]], P.vertices[q[j + 1]]) for q in mt._outward_polygons(P) for j in range(1, len(q) - 1)]
    fb = str(tmp_path / 'b.stl')
    with open(fb, 'wb') as g:
        g.write(b'\0' * 80 + struct.pack('<I', len(T)))
        for t in T:
            g.write(struct.pack('<12fH', 0, 0, 0, *t[0], *t[1], *t[2], 0))
    assert mt.load_polyhedron(fb, merge_tol=1e-4).n_faces == 50


def test_blaschke_sum():
    A, B = mt.bevelled_cube(), mt.standing_ellipsoid(40)
    r = mt.blaschke_sum([A, B], weights=(1.0, 2.0))
    assert r.solution.success
    S = r.polyhedron
    def on(poly, u):
        d, j = cKDTree(poly.normals).query(u)
        return np.where(d < 1e-6, poly.areas[j], 0.0)
    target = on(A, S.normals) + 2 * on(B, S.normals)
    assert np.max(np.abs(S.areas - target) / target) < 1e-4
    assert S.volume ** (2 / 3) >= A.volume ** (2 / 3) + 2 * B.volume ** (2 / 3)          # Kneser-Suss
    r3 = mt.blaschke_sum([A, A], weights=(1.0, 3.0))
    assert abs(r3.polyhedron.volume ** (2 / 3) / (4 * A.volume ** (2 / 3)) - 1) < 1e-6


def _box(a, b, c):
    return mt.Polyhedron.from_points(np.array([[x, y, z] for x in (0, a) for y in (0, b) for z in (0, c)], float))


def test_mixed_body_bevelled_cube_and_ellipsoid():
    P, Q = mt.bevelled_cube(), mt.standing_ellipsoid(40)
    r = mt.mixed_body(P, Q, 'direct')
    assert (P.n_faces, Q.n_faces, r.sum.n_faces, r.body.n_faces) == (50, 40, 352, 274)
    assert [int((r.origin_of_sum() == k).sum()) for k in range(4)] == [44, 34, 6, 268]
    assert r.identity_error < 1e-10 and r.stray_mass < 1e-12 and r.solution.success
    r2 = mt.mixed_body(P, Q, 'indirect')
    d, j = cKDTree(r2.normals).query(r.normals)
    assert d.max() < 1e-8 and np.abs(r.measure - r2.measure[j]).max() < 1e-8 * r.measure.max()


def test_mixed_body_degenerate_configurations():
    rg = np.random.default_rng(3)
    R = np.linalg.qr(rg.normal(size=(3, 3)))[0]
    prism = mt.Polyhedron.from_points(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1], [2, 0, 1], [0, 2, 1]], float))
    tetra = mt.Polyhedron.from_points(np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.3, 1.0]], float))
    cases = [(_box(1, 2, 3), _box(2, 1, 1)),                                   # every normal common (facet-facet)
             (_box(1, 2, 3), mt.Polyhedron.from_points(_box(2, 1, 1).vertices @ R.T)),
             (prism, tetra),                                                   # facets against edges
             (mt.tangent_polyhedron(60, (1, 2, 3), 1), mt.tangent_polyhedron(80, (3, 1, 1), 2))]
    for P, Q in cases:
        r = mt.mixed_body(P, Q, 'direct')
        r2 = mt.mixed_body(P, Q, 'indirect')
        assert r.identity_error < 1e-10 and r.stray_mass < 1e-10
        d, j = cKDTree(r2.normals).query(r.normals)
        assert len(r.normals) == len(r2.normals) and d.max() < 1e-8
        assert np.abs(r.measure - r2.measure[j]).max() < 1e-8 * r.measure.max()


def test_mixed_body_of_a_body_with_itself():
    P = mt.bevelled_cube()
    r = mt.mixed_body(P, P)
    assert r.body.n_faces == P.n_faces
    assert np.allclose(np.sort(mt.canonicalize_h(P.normals, P.h)), np.sort(mt.canonicalize_h(r.body.normals, r.body.h)), atol=1e-5 * np.abs(P.h).max())


def test_command_line(tmp_path):
    out = str(tmp_path / 'z.obj')
    assert mt.main(['example', 'hull', '200', '-o', out]) == 0 and os.path.getsize(out) > 0
    f = str(tmp_path / 'e.csv')
    ex = mt.make_example('uniform', 100, 1)
    mt.save_egi(f, ex.normals, ex.areas)
    assert mt.main(['solve', f, '-o', str(tmp_path / 's.off')]) == 0


def test_notebook_library_is_the_module():
    """Every library cell of the notebook is a verbatim part of the module (they are generated together)."""
    nbp = os.path.join(os.path.dirname(__file__), '..', 'minkowski_toolkit.ipynb')
    if not os.path.exists(nbp):
        pytest.skip('notebook not present')
    mod = open(os.path.join(os.path.dirname(__file__), '..', 'minkowski_toolkit.py'), encoding='utf-8').read()
    nb = json.load(open(nbp, encoding='utf-8'))
    for c in nb['cells']:
        if c['cell_type'] == 'code' and 'library' in c['metadata'].get('tags', []):
            assert ''.join(c['source']).strip() in mod


def test_exported_faces_are_outward_and_well_conditioned():
    """Every face is written counter-clockwise seen from outside, the mesh is a closed oriented manifold, and no fan triangle is inside out
    (an inside-out face is drawn black by viewers). The `cluster` family has almost collinear vertices on some faces."""
    import collections
    for fam, m in (('cluster', 300), ('hull', 400)):
        ex = mt.make_example(fam, m, seed=1)
        P = mt.solve_minkowski(ex.normals, ex.areas).polyhedron()
        F = mt._outward_polygons(P)
        ns = [n for n, q in zip(P.normals, P.polygons) if len(q) >= 3]
        edges = collections.Counter((a, b) for q in F for a, b in zip(q, q[1:] + q[:1]))
        assert all(c == 1 and (b, a) in edges for (a, b), c in edges.items())
        for q, n in zip(F, ns):
            R = P.vertices[q]
            assert np.cross(R[1:-1] - R[0], R[2:] - R[0]).dot(n).min() >= 0


def test_blaschke_from_area_measures_in_files(tmp_path):
    cube = mt.Polyhedron.from_points(np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float))
    octa = mt.Polyhedron.from_points(np.vstack([np.eye(3), -np.eye(3)]) * 1.6)
    for name, b in (('c', cube), ('o', octa)):
        N, A = b.egi()
        mt.save_egi(str(tmp_path / (name + '.csv')), N, A)
    r = mt.blaschke_sum([mt.load_polyhedron(str(tmp_path / 'c.csv')), mt.load_polyhedron(str(tmp_path / 'o.csv'))])
    assert r.solution.success and abs(r.polyhedron.surface_area - (cube.surface_area + octa.surface_area)) < 1e-6 * r.polyhedron.surface_area


def test_only_the_spurious_projection_warning_is_silenced():
    """The toolkit silences the spurious 'overflow encountered in dot' of matplotlib's 3D projection (some Windows BLAS builds), nothing else.
    Checked in a fresh interpreter, since pytest resets the warning filters for every test."""
    import subprocess, sys, os, textwrap
    code = textwrap.dedent("""
        import warnings, sys
        sys.path.insert(0, %r)
        import minkowski_toolkit
        def emit(message, module):
            g = {'__name__': module, 'warnings': warnings}
            exec("def f():\\n    warnings.warn(%%r, RuntimeWarning)" %% message, g)
            with warnings.catch_warnings(record=True) as rec:
                g['f']()
            return len(rec)
        print(emit('overflow encountered in dot', 'mpl_toolkits.mplot3d.proj3d'),
              emit('overflow encountered in dot', 'mymodule'),
              emit('divide by zero encountered in divide', 'mpl_toolkits.mplot3d.proj3d'))
    """) % os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ['0', '1', '1']
