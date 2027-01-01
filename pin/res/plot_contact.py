"""Contact pressure vs angle for the strip and the pin (NAFEMS R0094 benchmark 4).

Run:  salome shell -- python3 plot_contact.py /full/path/case_t0004.vtu
or set VTU_FILE below and use File > Load Script in the Salome GUI.
Writes contact_pressure.png and contact_pressure.csv next to the VTU file.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import vtk
from vtk.util.numpy_support import vtk_to_numpy

VTU_FILE = "res2/case_t0004.vtu"   # edit to the full path if using the GUI
RADIUS = 50.0                      # contact radius, mm (hole centred on Z axis)
TOL = 0.05                         # node selection tolerance on radius, mm

# Reference values read by eye from the guide's graphs (approximate)
STRIP_A = np.arange(0, 181, 5)
STRIP_P = [0]*18 + [30, 133, 171, 198, 203, 209, 207, 207, 198, 199,
                    187, 187, 178, 174, 171, 165, 162, 162, 158]
PIN_A = list(np.arange(0, 88, 2.5)) + [
    90, 92, 95, 97, 99, 101, 103, 106, 108, 110, 112, 115, 117, 119, 121, 123,
    126, 128, 130, 133, 135, 137, 139, 142, 144, 146, 148, 150, 153, 155, 157,
    160, 162, 164, 166, 168, 171, 173, 175, 177, 180]
PIN_P = [0]*36 + [
    70, 131, 133, 158, 183, 191, 194, 198, 200, 204, 211, 216, 213, 208, 207, 205,
    207, 211, 209, 198, 188, 194, 199, 195, 185, 181, 181, 181, 182, 181, 170,
    161, 162, 169, 169, 166, 164, 159, 158, 159, 164]


def read(path):
    if not os.path.isfile(path):
        raise SystemExit("VTU file not found: " + os.path.abspath(path))
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    return reader.GetOutput()


def field(grid, name):
    arr = grid.GetPointData().GetArray(name)
    if arr is None:
        pd = grid.GetPointData()
        names = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
        raise SystemExit("No field '%s'. Available: %s" % (name, names))
    return vtk_to_numpy(arr).astype(float)


def main():
    args = [a for a in sys.argv[1:] if a.lower().endswith(".vtu")]
    path = args[0] if args else VTU_FILE
    grid = read(path)
    xyz = vtk_to_numpy(grid.GetPoints().GetData()).astype(float)

    # The file may hold deformed coordinates: use whichever set lies on R
    candidates = [xyz]
    if grid.GetPointData().GetArray("displacement") is not None:
        candidates.append(xyz - field(grid, "displacement"))
    xyz = max(candidates, key=lambda c: np.sum(
        np.abs(np.hypot(c[:, 0], c[:, 1]) - RADIUS) < TOL))
    x, y = xyz[:, 0], xyz[:, 1]
    r = np.hypot(x, y)

    # Separate pin and strip using the solid elements' centroid radius
    nodes = {"Strip": set(), "Pin": set()}
    for i in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(i)
        if cell.GetCellDimension() != 3:
            continue
        ids = [cell.GetPointId(k) for k in range(cell.GetNumberOfPoints())]
        cx, cy = x[ids].mean(), y[ids].mean()
        nodes["Pin" if np.hypot(cx, cy) < RADIUS else "Strip"].update(ids)

    # Force the contact solver itself applies (independent of the stresses).
    # Its nodal values sit on the slave (pin) nodes, along the hole normal.
    if grid.GetPointData().GetArray("displacement contact force") is not None:
        fn = field(grid, "displacement contact force")
        m = r > 1e-6
        print("Contact solver force in X: %.1f kN"
              % (np.sum(fn[m]*x[m]/r[m])/1000))

    sxx = field(grid, "stress_xx")
    syy = field(grid, "stress_yy")
    sxy = field(grid, "stress_xy")

    # The pin sticks out beyond the strip: compare only where they overlap.
    # The pin nodes on the strip's outer face are excluded too, because their
    # stress is averaged with the unloaded elements beyond it.
    zstrip = xyz[list(nodes["Strip"]), 2]
    thickness = zstrip.max() - zstrip.min()
    nodes["Pin"] = {i for i in nodes["Pin"] if xyz[i, 2] < zstrip.max() - 1e-3}

    fig = Figure(figsize=(9, 10))
    rows = ["surface,theta_deg,pressure_MPa"]
    refs = {"Strip": (STRIP_A, STRIP_P), "Pin": (PIN_A, PIN_P)}
    for k, name in enumerate(("Strip", "Pin")):
        ids = np.array(sorted(i for i in nodes[name]
                              if abs(r[i] - RADIUS) < TOL), dtype=int)
        if len(ids) == 0:
            raise SystemExit("No %s nodes found at radius %g" % (name, RADIUS))
        nx, ny = x[ids]/r[ids], y[ids]/r[ids]
        p = -(sxx[ids]*nx**2 + syy[ids]*ny**2 + 2*sxy[ids]*nx*ny)
        theta = np.degrees(np.arccos(np.clip(-nx, -1, 1)))

        # average the nodes through the thickness (same angle, different z)
        key = np.round(theta, 2)
        ang = np.unique(key)
        avg = np.array([p[key == a].mean() for a in ang])
        # net X force implied by this curve, to compare with the applied load
        f_x = -avg*np.cos(np.radians(ang))
        force = np.sum((f_x[1:] + f_x[:-1])/2*np.diff(np.radians(ang)))
        print("%s: pressure integrates to %.1f kN in X"
              % (name, force*RADIUS*thickness/1000))
        rows += ["%s,%.2f,%.3f" % (name, a, v) for a, v in zip(ang, avg)]
        print("%s: %d nodes, peak %.1f MPa at %.1f deg"
              % (name, len(ids), avg.max(), ang[avg.argmax()]))

        ax = fig.add_subplot(2, 1, k + 1)
        ax.plot(ang, avg, "k-", label="Elmer, from nodal stresses")
        # Pressure from the contact solver's nodal forces (slave surface only):
        # force summed through the thickness / (arc length x thickness).
        # Far more reliable than nodal stresses, especially for quadratics.
        if grid.GetPointData().GetArray("displacement contact force") is not None:
            fn = field(grid, "displacement contact force")[ids]
            if np.any(fn != 0):
                tot = np.array([fn[key == a].sum() for a in ang])
                arc = RADIUS*np.radians(np.gradient(ang))
                arc[0] /= 2
                arc[-1] /= 2
                pf = tot/(arc*thickness)
                pf = (pf[:-2] + 2*pf[1:-1] + pf[2:])/4   # damp node-to-node noise
                ax.plot(ang[1:-1], pf, "b-", label="Elmer, from contact forces")
                print("%s: peak from contact forces %.1f MPa" % (name, pf.max()))
        ax.plot(*refs[name], "ro", ms=3, label="Guide (read from graph)")
        ax.set_title("Contact Normal Stress in " + name)
        ax.set_xlabel("Angle (deg)")
        ax.set_ylabel("Contact normal stress (N/mm$^2$)")
        ax.set_xlim(0, 180)
        ax.set_xticks(range(0, 181, 30))
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(path)), "contact_pressure")
    fig.savefig(out + ".png", dpi=150)
    with open(out + ".csv", "w") as f:
        f.write("\n".join(rows) + "\n")
    print("Saved %s.png and .csv" % out)


main()
