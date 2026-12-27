import numpy as np
from pypdf import PdfReader


def rolles_groups(root):
    """Figure 4. Return separate [absolute change, BMI loss >= 10] mark arrays.

    Rectangles identify the larger BMI loss group and circles the smaller.
    Arrays have no cross-figure, cross-panel or participant ordering.
    """
    ops = PdfReader(root / "surgery.pdf").pages[4].get_contents().operations
    panels = []
    for axis, stop, counts in [(869, 1360, (15, 20)), (1462, 1870, (14, 18))]:
        if [op for _, op in ops[axis : axis + 3]] != [b"cm", b"m", b"l"]:
            raise ValueError("Unexpected Figure 4 axis")
        x0, y0 = map(float, ops[axis][0][-2:])
        height = float(ops[axis + 2][0][1])
        ticks = sorted(float(ops[axis + j][0][1]) for j in range(8, 19, 2))
        if not 84 < height < 86 or not np.allclose(
            ticks, np.linspace(0, height, 6), atol=0.05
        ):
            raise ValueError("Unexpected Figure 4 tick spacing")
        dots = []
        for i in range(axis, stop):
            if ops[i][1] != b"f":
                continue
            shape, op = ops[i - 1]
            if op == b"re":
                x, y, w, h = map(float, shape)
                if not (4 < w < 4.5 and 4 < h < 4.5):
                    raise ValueError("Unexpected Figure 4 square")
                cx, cy = x + w / 2, y + h / 2
                large = 1
            elif op == b"c":
                if [c for _, c in ops[i - 6 : i]] != [
                    b"cm",
                    b"m",
                    b"c",
                    b"c",
                    b"c",
                    b"c",
                ]:
                    raise ValueError("Unexpected Figure 4 circle")
                origin = np.array(ops[i - 6][0][-2:], float)
                p, q = (np.array(ops[k][0][-2:], float) for k in [i - 5, i - 3])
                cx, cy = origin + (p + q) / 2
                large = 0
            else:
                raise ValueError("Unexpected Figure 4 mark")
            if not (0 < cx - x0 < 57 and (cx - x0 > 28) == bool(large)):
                raise ValueError("Figure 4 shape and position disagree")
            dots.append((5 * (cy - y0) / height - 2, large))
        if tuple(sum(g == k for _, g in dots) for k in (0, 1)) != counts:
            raise ValueError("Unexpected Figure 4 panel sizes")
        panels.append(np.array(sorted(dots), dtype=float))
    return tuple(panels)
