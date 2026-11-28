# minkowski-toolkit

**Build a convex polyhedron from the normals and areas of its facets** (the discrete Minkowski problem), and compute **Blaschke sums** and **mixed bodies** of polyhedra.

Author:  Hamid Zouaki

          University  Chouaib Doukkali
          Laboratoire Informatique Mathématiques et Leurs Applications
          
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

If you use this software, please cite it as:

> Zouaki, H. (2026). *minkowski-toolkit: the discrete Minkowski problem for convex polyhedra, with Blaschke sum and mixed body* (version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24633314

The DOI https://doi.org/10.5281/zenodo.24633313 stands for all versions and always resolves to the latest one.

The code and archived results that reproduce the experiments of the accompanying article are archived separately:

> Zouaki, H. (2026). *Code and data for "The Minkowski Problem for Convex Polyhedra: A Robust Solver, Stability and Conditioning Analysis"* (version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24606478

The accompanying article is:

> Zouaki, H. *The Minkowski Problem for Convex Polyhedra: A Robust Solver, Stability and Conditioning Analysis.* Manuscript submitted for publication, 2026.

**Licence:** GNU General Public License, version 3 or later (GPL-3.0-or-later). See the file [`LICENSE`](../LICENSE).

