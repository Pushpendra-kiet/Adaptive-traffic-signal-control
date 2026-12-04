"""Build the 2x2 SUMO grid that mirrors pesrl.env.

    python -m sumo_rs.network            # writes sumo_rs/net/grid.net.xml (+ vtypes) using netconvert

Naming (the SUMO environment relies on it):
    J0..J3      signalised junctions, J(i) with i = 2*row + col at x = 300*col, y = -300*row
    in{k}       incoming edge of approach k = 4*i + h   (h: 0=S 1=W 2=N 3=E = heading of the vehicles)
    out_{i}_{h} edge leaving the grid from junction i with heading h
    B{k}        boundary node feeding entry approach k;   X_{i}_{h} boundary exit node
"""
from __future__ import annotations
import os, subprocess, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NETDIR = os.path.join(HERE, "net")
LINK = 300.0          # m, same as the mesoscopic model (22 s at 13.9 m/s)
SPEED = 13.89
DR = (1, 0, -1, 0)
DC = (0, -1, 0, 1)

NET = os.path.join(NETDIR, "grid.net.xml")
VTYPES = os.path.join(NETDIR, "vtypes.rou.xml")


def _geometry():
    pos = {i: (LINK * (i % 2), -LINK * (i // 2)) for i in range(4)}   # (x, y) of J(i)
    nodes, edges = [], []
    for i in range(4):
        x, y = pos[i]
        nodes.append(f'<node id="J{i}" x="{x}" y="{y}" type="traffic_light"/>')
    for i in range(4):
        r, c = divmod(i, 2)
        x, y = pos[i]
        for h in range(4):
            k = 4 * i + h
            dx, dy = DC[h] * LINK, -DR[h] * LINK           # displacement of a vehicle with heading h
            ur, uc = r - DR[h], c - DC[h]
            if 0 <= ur < 2 and 0 <= uc < 2:
                frm = f"J{2 * ur + uc}"
            else:
                frm = f"B{k}"
                nodes.append(f'<node id="B{k}" x="{x - dx}" y="{y - dy}" type="dead_end"/>')
            edges.append(f'<edge id="in{k}" from="{frm}" to="J{i}" numLanes="1" speed="{SPEED}"/>')
            nr, nc = r + DR[h], c + DC[h]
            if not (0 <= nr < 2 and 0 <= nc < 2):
                nodes.append(f'<node id="X_{i}_{h}" x="{x + dx}" y="{y + dy}" type="dead_end"/>')
                edges.append(f'<edge id="out_{i}_{h}" from="J{i}" to="X_{i}_{h}" numLanes="1" speed="{SPEED}"/>')
    return nodes, edges


def find_netconvert():
    exe = shutil.which("netconvert")
    if exe:
        return exe
    home = os.environ.get("SUMO_HOME")
    if home:
        cand = os.path.join(home, "bin", "netconvert")
        for c in (cand, cand + ".exe"):
            if os.path.exists(c):
                return c
    raise RuntimeError("netconvert not found: add SUMO's bin folder to PATH or set SUMO_HOME")


def build(force=False):
    if os.path.exists(NET) and not force:
        return NET
    os.makedirs(NETDIR, exist_ok=True)
    nodes, edges = _geometry()
    nf, ef = os.path.join(NETDIR, "grid.nod.xml"), os.path.join(NETDIR, "grid.edg.xml")
    open(nf, "w").write('<nodes>\n  ' + "\n  ".join(nodes) + "\n</nodes>\n")
    open(ef, "w").write('<edges>\n  ' + "\n  ".join(edges) + "\n</edges>\n")
    open(VTYPES, "w").write(
        '<routes>\n'
        '  <vType id="car" vClass="passenger" length="5" minGap="2.5" accel="2.6" decel="4.5" sigma="0.5" maxSpeed="13.89"/>\n'
        '  <vType id="ev" vClass="emergency" length="6" minGap="2.5" accel="3.0" decel="5.0" sigma="0.2" maxSpeed="16.67" color="1,0,0" guiShape="emergency"/>\n'
        '</routes>\n')
    cmd = [find_netconvert(), "--node-files", nf, "--edge-files", ef, "--output-file", NET,
           "--no-turnarounds", "true", "--tls.default-type", "static", "--no-warnings", "true"]
    subprocess.run(cmd, check=True)
    return NET


if __name__ == "__main__":
    print("network written to", build(force="--force" in sys.argv))
