"""Modax scalar callbacks for the standard 103-state ABCMB perturbations.

Use ABCMB's background_fields and species layout. A callback must be a
tuple of scalar expressions with static state indices for Numba/Enzyme.
Generate repeated hierarchy rows in Python before compilation. Keep the
Jacobian mask structural by walking both arms of each generated branch.
"""

import ast
import linecache

import numpy as np

N = 103
KEEP = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    17,
    18,
    19,
    28,
    29,
    30,
    46,
    47,
    48,
    64,
    65,
    66,
    82,
    83,
    84,
    100,
    101,
    102,
)
DLOGF = (-0.65171022176901416, -3.2635175527957307, -7.7886225815820671)


def expressions(split_quotients=False):
    """Keep t = ln(a). A negative region selects the original pointwise switches."""
    preamble = """
    k = p[0]
    region = p[1]
    rsa = t > p[2] if region < 0 else region >= 3
    ufa = k*u[0] > 30.0 if region < 0 else region >= 1
    fluid = k*u[0] > 31.0 if region < 0 else region >= 2
    radiation = 0.0 if rsa else 1.0
    free = 0.0 if ufa or rsa else 1.0
    mass = 0.0 if fluid else 1.0
    correction = 1.0 if fluid else 0.0
    k2 = k*k
    g = u[1]
    stream = k*g
    opacity = u[3]
    hd = (k2*u[9]*y[0] + u[11]*y[1] + u[10]*y[2]
          + (0.0 if rsa else u[12]*y[4] + u[13]*y[28])
          + u[14]*y[46] + u[15]*y[64] + u[16]*y[82] + u[17]*y[100])
    photon = ((u[25] + u[26]/k2)*hd + u[27]*y[3]/k2
              + u[28]*y[2] + u[29]*y[0]) if rsa else y[5]
    neutrino = u[25]*hd if rsa else y[29]
    eta = (u[18]*y[3] + u[19]*photon + u[20]*neutrino
           + u[21]*y[47] + u[22]*y[65] + u[23]*y[83] + u[24]*y[101])/k2
    slip = photon-y[3]
    pol = 2.*y[6]+y[17]+y[19]
"""
    # A nested Enzyme sweep can square a denominator twice. With k*k
    # this forms k**8, below the normal FP32 range on the first modes.
    # The two sequential divisions require at most k**4 individually.
    if split_quotients:
        preamble = preamble.replace("/k2", "/k/k")
    rows = [None] * N
    rows[:4] = ["eta", "-.5*hd", "-.5*hd-g*y[3]", "k2*u[5]*y[2]-y[3]+u[4]*slip"]
    for start, last in [(4, 12), (28, 17)]:
        rows[start] = f"-4./3.*g*y[{start + 1}]-2./3.*hd"
        rows[start + 1] = f"k2*g*(.25*y[{start}]-y[{start + 2}])"
        rows[start + 2] = f"4./15.*g*y[{start + 1}]-.3*stream*y[{start + 3}]+2./15.*hd+.8*eta"
        if start == 4:
            rows[5] += "-opacity*slip"
            rows[6] += "+.05*opacity*pol"
        for ell in range(3, last):
            i = start + ell
            a = 6 if ell == 3 else ell
            rows[i] = f"stream*({a}.*y[{i - 1}]-{ell + 1}.*y[{i + 1}])/{2 * ell + 1}."
        i = start + last
        rows[i] = f"stream*y[{i - 1}]-{last + 1}.*u[2]*y[{i}]"
    for ell in range(10):
        i = 17 + ell
        rows[i] = f"stream*({ell}.*y[{i - 1}]-{ell + 1}.*y[{i + 1}])/{2 * ell + 1}."
    rows[17] = "-stream*y[18]+.5*opacity*pol"
    rows[19] += "+.1*opacity*pol"
    rows[27] = "stream*y[26]-11.*u[2]*y[27]"
    for i in range(6, 28):
        rows[i] += f"-opacity*y[{i}]"
    rows[30] = f"2./3.*g*y[29]-3.*u[2]*y[30]+hd/3. if ufa else {rows[30]}"
    for i in range(4, 46):
        gate = "free" if i > 30 else "radiation"
        rows[i] = f"{gate}*({rows[i]})"
    # Each frozen momentum bin continues to enter the metric and fluid corrections.
    rows[100:] = [
        "u[30]*y[100]+u[31]*y[101]+u[37]*hd",
        "k2*(u[32]*y[100]+u[34]*y[102])+u[33]*y[101]",
        "u[35]*y[101]+u[36]*y[102]+u[38]*hd",
    ]
    for b, df in enumerate(DLOGF):
        j, v = 46 + 18 * b, f"u[{6 + b}]"
        rows[j] = f"-{v}*y[{j + 1}]+({df})/6.*hd"
        rows[j + 1] = f"k2/3.*{v}*(y[{j}]-2.*y[{j + 2}])"
        rows[j + 2] = f".4*{v}*y[{j + 1}]-.6*k*{v}*y[{j + 3}]-({df})*(hd/15.+.4*eta)"
        for ell in range(3, 17):
            i = j + ell
            rows[i] = f"k*{v}*({ell}.*y[{i - 1}]-{ell + 1}.*y[{i + 1}])/{2 * ell + 1}."
        rows[j + 17] = f"k*{v}*y[{j + 16}]-18.*u[2]*y[{j + 17}]"
        rows[100] += f"+u[{39 + b}]*y[{j}]+u[{42 + b}]*y[{j + 1}]"
        rows[101] += f"+k2*(u[{45 + b}]*y[{j}]+u[{51 + b}]*y[{j + 2}])+u[{48 + b}]*y[{j + 1}]"
        rows[102] += f"+u[{54 + b}]*y[{j + 1}]+u[{57 + b}]*y[{j + 2}]"
    for i in range(46, N):
        gate = "mass" if i < 100 else "correction"
        rows[i] = f"{gate}*({rows[i]})"
    return preamble, rows


def dependencies(code):
    """Propagate state dependencies through this straight-line scalar program."""
    env = {}

    def read(expr):
        cols = set()
        for node in ast.walk(expr):
            if isinstance(node, ast.Name):
                cols.update(env.get(node.id, ()))
            if isinstance(node, ast.Subscript) and node.value.id == "y":
                cols.add(node.slice.value)
        return sorted(cols)

    body = ast.parse(code).body[0].body
    for statement in body[:-1]:
        if not isinstance(statement, ast.Assign):
            raise TypeError("Expected a scalar assignment")
        env[statement.targets[0].id] = read(statement.value)
    pattern = np.zeros((N, N), bool)
    for i, row in enumerate(body[-1].value.elts):
        pattern[i, read(row)] = True
    return pattern


class _TupleBlocks(ast.NodeTransformer):
    """Avoid CPython's large tuple LIST_TO_TUPLE lowering across branches."""

    def visit_Tuple(self, node):
        node = self.generic_visit(node)
        if len(node.elts) <= 16 or not isinstance(node.ctx, ast.Load):
            return node
        groups = [
            ast.Tuple(node.elts[i : i + 16], ast.Load()) for i in range(0, len(node.elts), 16)
        ]
        value = groups[0]
        for group in groups[1:]:
            value = ast.BinOp(value, ast.Add(), group)
        return ast.copy_location(value, node)


def compile_callback(name, code, **symbols):
    code = ast.unparse(_TupleBlocks().visit(ast.parse(code))) + "\n"
    filename = f"<abcmb_modax_{name}>"
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    scope = {"__name__": __name__, **symbols}
    exec(compile(code, filename, "exec"), scope)  # noqa: S102 - internal scalar expressions only
    return scope[name]


def build(split_quotients=False):
    preamble, rows = expressions(split_quotients)
    body = ",\n        ".join(rows)
    name = "rhs_split" if split_quotients else "rhs"
    code = f"def {name}(y, t, p, u):{preamble}    return (\n        {body}\n    )\n"
    return compile_callback(name, code), dependencies(code)


rhs, PATTERN = build()
keep = compile_callback(
    "keep", "def keep(y, t, p, u):\n    return (" + ", ".join(f"y[{i}]" for i in KEEP) + ")\n"
)
