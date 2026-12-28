"""Generate a forward-only, one-trajectory-per-thread sparse Rodas5P experiment."""

import re
from pathlib import Path

from research.planck.hmc.operator.device.source import HERE as DEVICE, hierarchy_source, kernel_source

# Possible nonzero feedback coefficients of the standard scalar hierarchy.
U = {"h": {1, 2, 4, 6, 28, 30, 46, 48, 64, 66, 82, 84, 100, 102},
     "eta": {0, 6, 30, 48, 66, 84}, "drag": {3, 5}, "pol": {6, 17, 19}}
V = {"h": {0, 1, 2, 4, 28, 46, 64, 82, 100},
     "eta": {3, 5, 29, 47, 65, 83, 101}, "drag": {3, 5}, "pol": {6, 17, 19}}
CHAINS = ((2, 4), (4, 17), (17, 28), (28, 46), (46, 64), (64, 82), (82, 100), (100, 103))
ACTIVE = {0: tuple(range(100)), 2: (*range(31), 100, 101, 102), 3: (*range(4), 100, 101, 102)}


def support(region):
    active = ACTIVE[region]
    index = set(active)
    terms = {(i, i): ["r.diag"] for i in active}
    for start, end in CHAINS:
        for i in range(start, end-1):
            if i in index and i+1 in index:
                terms[i, i+1] = ["r.upper"]
                terms[i+1, i] = ["r.lower"]
    for key in U:
        columns = V[key]
        if region == 3 and key in ("drag", "eta"):
            columns = columns | V["h"] | {3}
        for i in sorted(U[key] & index):
            for j in sorted(columns & index):
                terms.setdefault((i, j), []).append(f"r.{key}*v{j}.v{key}")
    return terms


def eliminate(active, terms):
    """Static sparse fill pattern. Greedily eliminate the smallest update first."""
    order, unseen, pattern = [], set(active), set(terms)
    while unseen:
        def neighbors(i):
            col = sorted(j for j in unseen-{i} if (j, i) in pattern)
            row = sorted(j for j in unseen-{i} if (i, j) in pattern)
            return col, row

        def cost(i):
            col, row = neighbors(i)
            return len(col)*len(row), len(col)+len(row), -i

        i = min(unseen, key=cost)
        col, row = neighbors(i)
        order.append((i, col, row))
        pattern.update((j, k) for j in col for k in row)
        unseen.remove(i)
    return order, {e: i for i, e in enumerate(sorted(pattern))}


def generate(region):
    active = ACTIVE[region]
    terms = support(region)
    order, index = eliminate(active, terms)
    columns = sorted(set().union(*V.values()) & set(active))
    matrix = lambda i, j: f"m[{index[i, j]}]"
    vector = lambda i: f"v[{active.index(i)}]"
    src = [f"template<> struct System<{region}> {{",
           f"  static constexpr int SIZE = {len(index)};",
           "  static __device__ __noinline__ bool factor(const Scalar* p, Scalar k, int phase,",
           "                                        Scalar scale, Scalar* m) {"]
    for i in columns:
        src.append(f"    auto v{i}=row<{region}>(p,k,phase,{i},false);")
    for i in active:
        src.append(f"    {{ auto r=row<{region}>(p,k,phase,{i},false);")
        for j in active:
            if (i, j) in terms:
                base = "Scalar(1)" if i == j else "Scalar(0)"
                value = "+".join(terms[i, j])
                src.append(f"      {matrix(i,j)}={base}-scale*({value});")
        src.append("    }")
    for i, j in sorted(set(index)-terms.keys()):
        src.append(f"    {matrix(i,j)}=0.;")
    src.append("    bool valid=true;")
    for i, col, adj in order:
        diag = matrix(i, i)
        src.append(f"    valid &= isfinite({diag}) && fabs({diag})>1.e-20;")
        src.append(f"    {diag}=Scalar(1)/{diag};")
        for j in adj:
            src.append(f"    {matrix(i,j)}*={diag};")
        for j in col:
            for k in adj:
                src.append(f"    {matrix(j,k)}-={matrix(j,i)}*{matrix(i,k)};")
    src += ["    return valid;", "  }",
            "  static __device__ __noinline__ void solve(const Scalar* m,Scalar* v) {"]
    for i, col, adj in order:
        src.append(f"    {vector(i)}*={matrix(i,i)};")
        for j in col:
            src.append(f"    {vector(j)}-={matrix(j,i)}*{vector(i)};")
    for i, col, adj in reversed(order):
        for j in adj:
            src.append(f"    {vector(i)}-={matrix(i,j)}*{vector(j)};")
    src.extend(["  }", "};"])
    return "\n".join(src)


def field_precision(code, use_float):
    """Specialize the hierarchy in the scalar experiment alone.

    Convert both constants and arithmetic. A float input times a double
    constant otherwise executes in double precision even on CUDA. Leave
    interpolation and its slope in double precision.
    """
    if not use_float:
        return code

    def narrow(text):
        literals = r"(?<![\w.])(?:\d+\.\d*(?:e[-+]?\d+)?|\.\d+(?:e[-+]?\d+)?|\d+e[-+]?\d+)(?!\w)"
        return re.sub(literals, r"\g<0>f", text.replace("double", "float"))

    start = code.index("__device__ __forceinline__ double interpolate(")
    end = code.index("__device__ __forceinline__ void radiation_tangent(")
    return narrow(code[:start])+code[start:end]+narrow(code[end:])


def precision_header(precision):
    if precision not in ("fp64", "mixed", "fp32"):
        raise ValueError("Expected fp64, mixed or fp32")
    real = "double" if precision == "fp64" else "float"
    acc = "float" if precision == "fp32" else "double"
    return f"using Scalar = {real};\nusing Accumulator = {acc};\n"


def source(pe, grid, mode="sparse", precision="fp64"):
    if precision != "fp64" and mode != "sparse":
        raise ValueError("Reduced precision needs the sparse scalar solver")
    if mode not in ("sparse", "pcr", "complete"):
        raise ValueError("Use sparse, pcr or complete")
    ref = kernel_source(pe, grid, 0, warp=True, align_events=True, descending=True, method="rodas5p")
    header, sep, _ = ref.partition("constexpr int WIDTH = 128;")
    if not sep or "constexpr int N = 103;" not in header:
        raise ValueError("Unexpected hierarchy header")
    columns, _ = pe._table_layout()
    indices = range(103) if columns is None else columns
    rows = ", ".join(str(int(i)) for i in indices)
    header += f"__constant__ int SAVE_ROW[KEEP] = {{{rows}}};\n"
    template = Path(__file__).with_name("thread.cu").read_text()
    header += f"constexpr bool COMPLETE = {int(mode == 'complete')};\n"
    header += precision_header(precision)
    if mode == "sparse":
        factors = "\n".join(generate(k) for k in ACTIVE)
    else:
        factors = Path(__file__).with_name("thread_pcr.cu").read_text()
    feedback = (DEVICE/"lanes.cu").read_text()
    feedback = feedback[feedback.index("__device__ __forceinline__ int feedback_row"):]
    feedback = feedback[:feedback.index("__device__ __forceinline__ double sum_warp")]
    field = field_precision(hierarchy_source(), precision != "fp64")
    return "\n".join((header, field, feedback, template.replace("@SYSTEMS@", factors)))
