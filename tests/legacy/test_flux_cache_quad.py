#!/usr/bin/env python3
"""Prototype: shared B_phi cache + triangle Gauss quadrature for toroidal flux."""
import sys, time
import numpy as np
from scipy.interpolate import RectBivariateSpline
sys.path.insert(0, 'python')
from ripplepy import initialize_mgrid_field, set_extcur
from ripplepy.ripple import (trace_fieldline, calculate_toroidal_flux,
                             get_bfield_matrix)
from ripplepy.radial_scan import _axis_ref

_Q7 = np.array([
    [1/3, 1/3, 1/3, 0.225],
    [0.0597158717, 0.4701420641, 0.4701420641, 0.1323941527],
    [0.4701420641, 0.0597158717, 0.4701420641, 0.1323941527],
    [0.4701420641, 0.4701420641, 0.0597158717, 0.1323941527],
    [0.7974269853, 0.1012865073, 0.1012865073, 0.1259391805],
    [0.1012865073, 0.7974269853, 0.1012865073, 0.1259391805],
    [0.1012865073, 0.1012865073, 0.7974269853, 0.1259391805],
])

def contour(fld, nturn, nphi, j, axis_rz):
    ph = np.mod(fld[:, 2], 2*np.pi); target = 2*np.pi*j/nphi
    idx = np.flatnonzero(np.abs(np.angle(np.exp(1j*(ph-target)))) < 2*np.pi/nphi*0.51)
    if idx.size < max(8, nturn//4):
        idx = np.argsort(np.abs(np.angle(np.exp(1j*(ph-target)))))[:nturn]
    R = fld[idx, 0]; Z = fld[idx, 1]
    th = np.arctan2(Z-axis_rz[1], R-axis_rz[0]); o = np.argsort(th)
    return R[o], Z[o]

def triangle_points(R, Z, center):
    """Return quadrature points and weights for a fan triangulation."""
    px, py, w = [], [], []
    for i in range(len(R)):
        j = (i + 1) % len(R)
        x = np.array([center[0], R[i], R[j]])
        y = np.array([center[1], Z[i], Z[j]])
        area = 0.5*abs((x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]))
        if area <= 0: continue
        qx = _Q7[:,0]*x[0] + _Q7[:,1]*x[1] + _Q7[:,2]*x[2]
        qy = _Q7[:,0]*y[0] + _Q7[:,1]*y[1] + _Q7[:,2]*y[2]
        px.extend(qx); py.extend(qy); w.extend(area*_Q7[:,3])
    return np.asarray(px), np.asarray(py), np.asarray(w)

initialize_mgrid_field('tests/test_file/mgrid_h1_design.nc', 3)
cur = np.array([50., 3.2396, .3352, -64.2712, -75.5939])*1e3
set_extcur(cur); axrz = np.array([1.14091027, 0.0]); ax = _axis_ref(axrz, 360)
nturn, nphi = 100, 360
drs = [0.04, 0.06, 0.08, 0.10]
t0 = time.perf_counter(); flds = []
for dr in drs:
    fld, ist = trace_fieldline(initial_rz=np.array([axrz[0]+dr, axrz[1]]),
                               nturn=nturn, nphi=nphi, extcur=cur, verbose=False)
    flds.append(fld)
print('trace 4 faces', round(time.perf_counter()-t0, 3), 's')
contours = [contour(f, nturn, nphi, 0, axrz) for f in flds]
# reference: current grid=90 implementation
ref = []
t0 = time.perf_counter()
for f in flds:
    flux, _ = calculate_toroidal_flux(f, ax.axis_data(), nturn, nphi, cur,
                                      phi_deg=0, grid=180, return_status=True)
    ref.append(flux)
print('reference grid180 4 faces', round(time.perf_counter()-t0, 3), 's', ref)
r0 = min(c[0].min() for c in contours)-0.03; r1 = max(c[0].max() for c in contours)+0.03
z0 = min(c[1].min() for c in contours)-0.03; z1 = max(c[1].max() for c in contours)+0.03
for ng in [96]:
    t0 = time.perf_counter()
    rr = np.linspace(r0, r1, ng); zz = np.linspace(z0, z1, ng)
    RR, ZZ = np.meshgrid(rr, zz, indexing='ij')
    b = get_bfield_matrix(cur, RR.ravel(), ZZ.ravel(), np.full(RR.size, 0.0))
    Bg = b[:, 2].reshape(RR.shape)
    spl = RectBivariateSpline(rr, zz, Bg, kx=3, ky=3)
    t_build = time.perf_counter()-t0
    t0 = time.perf_counter()
    got = []
    for (R, Z) in contours:
        px, py, w = triangle_points(R, Z, axrz)
        got.append(float(np.sum(w*spl.ev(px, py))))
    t_quad = time.perf_counter()-t0
    t0 = time.perf_counter()
    direct = []
    for (R, Z) in contours:
        px, py, w = triangle_points(R, Z, axrz)
        bb = get_bfield_matrix(cur, px, py, np.full(len(px), 0.0))[:, 2]
        direct.append(float(np.sum(w*bb)))
    t_direct = time.perf_counter()-t0
    print(f'ng={ng}: build {t_build:.3f}s, shared quad {t_quad:.3f}s, direct quad {t_direct:.3f}s')
    print('  cache relerr', [f'{abs(g-r)/abs(r):.2e}' for g,r in zip(got,ref)])
    print('  direct relerr', [f'{abs(g-r)/abs(r):.2e}' for g,r in zip(direct,ref)])
