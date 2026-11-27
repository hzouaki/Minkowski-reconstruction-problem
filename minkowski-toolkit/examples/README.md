# Examples

All files are produced by the toolkit itself (`build_repo.sh` in the development tree); every command below is run from the repository root.

## Solve a Minkowski problem

| File | Content |
|---|---|
| `demo_egi.csv` | area measure (`nx,ny,nz,area`) of a random polyhedron with 400 faces |
| `zonotope_egi.csv` | area measure of a zonotope with about 1000 faces |

```
python minkowski_toolkit.py solve examples/demo_egi.csv -o result.obj --png result.png
python minkowski_toolkit.py example zonotope 5000 -o zono.obj
```

## Blaschke sum

The Blaschke sum `P # Q` is the polyhedron whose area measure is `S(P) + S(Q)`: areas of equal normals are added (it is not the Minkowski sum, which adds support functions). The two summands may be given as meshes (`.obj`, `.off`, `.stl`: convex polyhedra) **or** as area measures (`.csv`), in any combination.

| Inputs | Result |
|---|---|
| `bevelled_cube.obj`, `standing_ellipsoid.obj` | `blaschke_sum_cube_ellipsoid.obj` (+ figure `.png`: facets coloured by the origin of their normal) |
| same, weights 1 and 4 (the ellipsoid gets lengths x2) | `blaschke_sum_weights_1_4.obj` |
| `cube_egi.csv`, `octahedron_egi.csv` (area measures only) | `blaschke_sum_cube_octahedron.obj` (+ `.png`) |

```
python minkowski_toolkit.py blaschke examples/bevelled_cube.obj examples/standing_ellipsoid.obj -o sum.obj --png sum.png
python minkowski_toolkit.py blaschke examples/bevelled_cube.obj examples/standing_ellipsoid.obj --weights 1 4 -o sum_1_4.obj
python minkowski_toolkit.py blaschke examples/cube_egi.csv examples/octahedron_egi.csv -o cube_octa.obj
```

## Minkowski sum and mixed body

`P + Q = P # Q # 2 M(P, Q)`: the mixed body `M(P, Q)` is built by the direct method (from the faces and edges of `P` and `Q`) and the identity is checked on every facet of `P + Q`.

| Inputs | Result |
|---|---|
| `bevelled_cube.obj`, `standing_ellipsoid.obj` | `minkowski_sum_cube_ellipsoid.obj`, `mixed_body_cube_ellipsoid.obj` (+ figure `.png`: P, Q, P + Q coloured by origin, M(P, Q)) |

```
python minkowski_toolkit.py mixed examples/bevelled_cube.obj examples/standing_ellipsoid.obj -o mixed.obj --png mixed.png
```

In the notebook, the same two sections (§4 Blaschke sum, §5 mixed body) read your own files through `P_FILE` and `Q_FILE`; set them to e.g. `'examples/cube_egi.csv'` and `'examples/octahedron_egi.csv'`.

## Python

```python
import minkowski_toolkit as mt
P = mt.load_polyhedron('examples/cube_egi.csv')          # area measure -> polyhedron (one solve)
Q = mt.load_polyhedron('examples/octahedron_egi.csv')
res = mt.blaschke_sum([P, Q], weights=[1, 2])
mt.plot_blaschke(res, P, Q, names=('cube', 'octahedron'))
mt.save_polyhedron(res.polyhedron, 'sum.obj')
```
