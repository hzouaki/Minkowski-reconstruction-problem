# minkowski-toolkit

**Build a convex polyhedron from the normals and areas of its facets** (the discrete Minkowski problem), and compute **Blaschke sums** and **mixed bodies** of polyhedra.

```python
import minkowski_toolkit as mt

normals, areas = mt.load_egi('examples/demo_egi.csv')      # unit normals (m, 3) and areas (m,), closed: sum a_i u_i = 0
sol = mt.solve_minkowski(normals, areas)                    # polyhedron with these facet normals and areas
print(sol.summary())
poly = sol.polyhedron()                                     # vertices, facets, volume, ...
mt.plot_polyhedron(poly, colorbar=True)
mt.save_polyhedron(poly, 'result.obj')                      # open in MeshLab, Blender, ...
```

The polyhedron exists and is unique up to translation as soon as the normals are not contained in a half-space and the areas are positive and closed (Minkowski's theorem). It handles polyhedra of tens of thousands of facets and area ratios of ten decades; e.g. a zonotope with 50 400 facets is solved in about two minutes on one core (0.3 GB).

## What is in this repository

| file | content |
|---|---|
| `minkowski_toolkit.ipynb` | **the notebook**: documented, ready-to-run demonstrations (your own file, generated examples with timings and stopping tests, visualisation, Blaschke sum, mixed body versus Minkowski sum). Self-contained: it contains the whole library. |
| `minkowski_toolkit.py` | the same library as a single module, with a command line |
| `examples/` | small input files: `demo_egi.csv` (area measure, 400 facets), `zonotope_egi.csv` (1 000-facet zonotope), `bevelled_cube.obj`, `standing_ellipsoid.obj` (the two polyhedra of the mixed-body figure) |
| `tests/` | `pytest -q` (a few seconds) |
| `requirements.txt` | numpy, scipy, matplotlib (pandas for the tables) |

## Installation

```
pip install -r requirements.txt            # numpy, scipy, matplotlib, pandas;  add: pip install jupyter pytest
jupyter notebook minkowski_toolkit.ipynb   # then Run All
```
Python ≥ 3.9. No compiler, no GPU. The notebook runs on Colab and Kaggle as is. The library is pure Python (Qhull through SciPy).

## Input files

| format | content |
|---|---|
| `.csv` `.txt` `.dat` | 4 columns `nx, ny, nz, area` (header, `#` comments, any usual delimiter); with 3 columns: area-weighted normals |
| `.npz`, `.json` | `normals`, `areas` |
| `.obj` `.off` `.stl` | mesh of a convex polyhedron (area measure computed; coplanar triangles merged — `merge_tol=1e-5` for rounded meshes, `1e-4` for binary STL) |

When the data are read and again before solving, the toolkit **checks the hypotheses of Minkowski's theorem and reports what it finds**: the normals must span R³ and not lie in a half-space (otherwise: error); the areas must be non-negative and **closed** (`sum a_i u_i = 0`, relative tolerance 1e-8). What can be repaired is repaired, with a warning: normals are normalised, facets with coincident normals are **merged** (areas added), zero-area facets dropped, and a **closure defect is removed by the weighted projection** of the areas onto the closure constraint (`project='auto'`, the default; it is refused when it would change an area by more than `max_change` = 10 %, which signals data that are not a closed measure; `project=True` forces it, `project=False` is strict). `mt.check_egi(normals, areas)` gives the diagnosis without modifying anything. The output has the scale of the areas. Every refusal comes with an explicit message (see §7 of the notebook).

## Command line

```
python minkowski_toolkit.py solve examples/demo_egi.csv -o result.obj --png result.png     # --closure auto|project|strict
python minkowski_toolkit.py example zonotope 5000 -o zono.obj
python minkowski_toolkit.py blaschke examples/bevelled_cube.obj examples/standing_ellipsoid.obj -o sum.obj
python minkowski_toolkit.py mixed examples/bevelled_cube.obj examples/standing_ellipsoid.obj -o mixed.obj
```

## Main functions

| | |
|---|---|
| `solve_minkowski(normals, areas, tol=1e-6, tmax=120, project='auto', merge_tol=1e-9)` | the solver; returns a `MinkowskiSolution` (support numbers `h`, vertices, facets, residuals, stopping test, iterations, evaluations, time) |
| `make_example(family, size, seed)`, `run_example`, `benchmark` | test polyhedra with a chosen number of faces: `uniform`, `aniso`, `truncated_a`, `truncated_b`, `hull`, `wulff`, `zonotope`, `zonotope_aniso`, `cluster`, with known solution and timings |
| `zonotope_egi(generators)` | area measure of the zonotope with your generators |
| `blaschke_sum([P, Q], weights)` | Blaschke sum (adds area measures); computed by one solve |
| `minkowski_sum(P, Q)`, `mixed_body(P, Q, method='direct'\|'indirect')` | Minkowski sum; mixed body `M(P,Q)` with `P+Q = P # Q # 2M(P,Q)`, from the faces and edges (direct) or by subtraction on `P+Q` (indirect), with the identity checked on every facet |
| `plot_polyhedron`, `plot_gallery`, `plot_blaschke`, `plot_mixed_body` | pictures |
| `load_egi`, `load_polyhedron`, `save_polyhedron`, `save_egi` | files |

## Citation and licence

Please cite this repository (URL and release to be filled in at publication); the reference of the accompanying article will be added once available.
**Licence: to be chosen by the author before publication** (add a `LICENSE` file).

## References
Minkowski (1897); Alexandrov, *Convex Polyhedra* (2005); Schneider, *Convex Bodies: The Brunn–Minkowski Theory*, 2nd ed. (2014); Firey (1967); Little (1985); Lemordant–Pham Dinh Tao–Zouaki, RAIRO M2AN 27(3) (1993); Zouaki, Pattern Recognition 36 (2003) and Pattern Recognition Letters 24 (2003); Lamberg–Kaasalainen (2001); Barber–Dobkin–Huhdanpaa (1996) for Qhull. Full list in §8 of the notebook.
