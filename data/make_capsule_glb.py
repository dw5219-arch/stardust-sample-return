"""capsule mesh for the editor, from the aero paper's geometry

    uv run --with trimesh python -m data.make_capsule_glb

Aero paper p. 2: 60 deg sphere-cone forebody, nose radius 0.2286 m, diameter 0.8128 m, then a
30 deg cone back to a flat stern of radius 0.2116 m. The 0.019 m shoulder fillet is left out.
Origin at the cg, body +x out the nose. A red stripe on the backshell marks body +y so the spin shows.
"""

from pathlib import Path

import numpy as np
import trimesh

from stardust_sim import vehicle as V

OUT = Path(__file__).resolve().parents[1] / "assets" / "capsule.glb"

R_NOSE = V.NOSE_RADIUS_M
R_MAX = V.DIAMETER_M / 2
R_STERN = 0.2116
CONE = np.radians(60.0)
AFT = np.radians(30.0)
STRIPE_DEG = 20.0  # stripe width
N_AROUND = 72  # 5 deg steps

HEAT_SHIELD = (55, 45, 40)  # charred PICA
BACKSHELL = (200, 195, 185)
STRIPE = (210, 50, 40)


def profile():
    """(x back from the nose, radius) points: forebody, then afterbody"""
    phi = np.linspace(0.0, np.pi / 2 - CONE, 8)
    cap = np.column_stack([R_NOSE * (1 - np.cos(phi)), R_NOSE * np.sin(phi)])
    x_t, r_t = cap[-1]
    x_shoulder = x_t + (R_MAX - r_t) / np.tan(CONE)
    fore = np.vstack([cap, [x_shoulder, R_MAX]])
    x_stern = x_shoulder + (R_MAX - R_STERN) / np.tan(AFT)
    aft = np.array([[x_shoulder, R_MAX], [x_stern, R_STERN], [x_stern, 0.0]])
    return fore, aft


def revolve(pts, theta):
    """spin a profile about the axis; returns verts and faces (open seam closed)"""
    n, m = len(pts), len(theta)
    xb = V.CG_FROM_NOSE_M - pts[:, 0]  # body x, cg at the origin
    r = pts[:, 1]
    yb = r[:, None] * np.cos(theta)[None, :]
    zb = r[:, None] * np.sin(theta)[None, :]
    xb = np.repeat(xb[:, None], m, axis=1)
    # glTF is y-up: body (x, y, z) -> mesh (x, z, -y), which the editor maps back
    verts = np.stack([xb, zb, -yb], axis=-1).reshape(-1, 3)
    faces = []
    for i in range(n - 1):
        for j in range(m - 1):
            a, b, c, d = i * m + j, i * m + j + 1, (i + 1) * m + j, (i + 1) * m + j + 1
            faces += [[a, c, b], [b, c, d]]
    return verts, np.array(faces)


def part(pts, lo_deg, hi_deg, color, middle):
    """one colored piece of the shell between two angles"""
    steps = max(2, int(round((hi_deg - lo_deg) / (360.0 / N_AROUND))) + 1)
    verts, faces = revolve(pts, np.radians(np.linspace(lo_deg, hi_deg, steps)))
    mesh = trimesh.Trimesh(verts, faces, process=True)
    # the shell is convex, so outward = away from a point inside it
    out = mesh.triangles_center - [middle, 0.0, 0.0]
    flip = np.einsum("ij,ij->i", mesh.face_normals, out) < 0
    mesh.faces[flip] = mesh.faces[flip][:, ::-1]
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*color, 255], metallicFactor=0.0, roughnessFactor=0.8))
    return mesh


def main():
    fore, aft = profile()
    half = STRIPE_DEG / 2
    mid = V.CG_FROM_NOSE_M - aft[-1, 0] / 2  # halfway along, in body x
    scene = trimesh.Scene()
    scene.add_geometry(part(fore, 0.0, 360.0, HEAT_SHIELD, mid), geom_name="heat_shield")
    scene.add_geometry(part(aft[:2], half, 360.0 - half, BACKSHELL, mid), geom_name="backshell")
    scene.add_geometry(part(aft[:2], -half, half, STRIPE, mid), geom_name="stripe")
    scene.add_geometry(part(aft[1:], 0.0, 360.0, BACKSHELL, mid), geom_name="stern")
    OUT.parent.mkdir(exist_ok=True)
    scene.export(OUT)
    length = aft[-1, 0]
    print("saved", OUT.name, "length %.3f m, diameter %.4f m, nose %.4f m ahead of the cg"
          % (length, 2 * R_MAX, V.CG_FROM_NOSE_M))


if __name__ == "__main__":
    main()
