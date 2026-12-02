"""Point in polygon on padded vertex arrays.

Mirror of the test that BlueSky uses (``areafilter.checkInside`` calls
matplotlib ``Path.contains_points``, which is the crossings test of
``point_in_path_impl`` in matplotlib ``src/_path.h``). The comparison
operators are the same, so points on an edge or a vertex get the same answer.
"""

import jax.numpy as jnp


def point_in_polygon(px, py, vertices, n_vertices):
    """Tell if the point (px, py) is inside one polygon.

    px, py: arrays of any (equal) shape. BlueSky uses px = latitude, py = longitude.
    vertices: array [V, 2], open ring. Rows from ``n_vertices`` on are padding
        (any finite value).
    n_vertices: number of valid rows.

    Returns a bool array with the shape of ``px``.
    """
    vertices = jnp.asarray(vertices)    # a NumPy array cannot take a traced index
    v = vertices.shape[0]
    k = jnp.arange(v)
    nxt = jnp.where(k + 1 < n_vertices, k + 1, 0)
    valid = k < n_vertices
    x0, y0 = vertices[:, 0], vertices[:, 1]
    x1, y1 = vertices[nxt, 0], vertices[nxt, 1]
    tx = jnp.asarray(px)[..., None]
    ty = jnp.asarray(py)[..., None]
    yflag0 = y0 >= ty
    yflag1 = y1 >= ty
    hit = ((y1 - ty) * (x0 - x1) >= (x1 - tx) * (y0 - y1)) == yflag1
    cross = valid & (yflag0 != yflag1) & hit
    return jnp.sum(cross, axis=-1) % 2 == 1
