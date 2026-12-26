"""Sliding 15-puzzle: exact fewest moves by A* over additive pattern tables.

Three disjoint groups of five tiles each have a pattern database worked
out beforehand and kept in table.txt: for every arrangement of a group's
tiles and the blank it stores how many moves beyond the group's Manhattan
distance those tiles need, capped at six, packed two bits per state,
deflated with lzma and written as base85. The bound for a board is its
Manhattan distance plus the three corrections; it never overshoots, so
the first time the search reaches the solved board its move count is
proven fewest. Boards are opened in order of moves made plus bound,
newest first inside one bound.
"""
import base64
import lzma
import os
import sys

GROUPS = ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15))
GOAL = 0
for _cell in range(15):
    GOAL |= (_cell + 1) << (4 * _cell)

# tile -> (group, weight of its position in that group's table index);
# index digits in base 16: blank first, then the group's tile positions.
TW = [None] * 16
for _gi, _group in enumerate(GROUPS):
    for _k, _t in enumerate(_group):
        TW[_t] = (_gi, 16 ** (_k + 1))

MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _hr, _hc = divmod(_t - 1, 4)
    for _cell in range(16):
        _r, _c = divmod(_cell, 4)
        MD[_t][_cell] = abs(_r - _hr) + abs(_c - _hc)

# blank cell -> [(neighbour cell, its shift, blank shift, blank delta)]
TRANS = []
for _bl in range(16):
    _r, _c = divmod(_bl, 4)
    _ns = []
    if _r > 0:
        _ns.append(_bl - 4)
    if _r < 3:
        _ns.append(_bl + 4)
    if _c > 0:
        _ns.append(_bl - 1)
    if _c < 3:
        _ns.append(_bl + 1)
    TRANS.append([(nb, 4 * nb, 4 * _bl, nb - _bl) for nb in _ns])


def load_tables():
    # table.txt holds one section per group: a single long base85 line,
    # sections separated by a blank line. Whitespace inside a section is
    # ignored, so the same data may be wrapped at any width.
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        sections = fh.read().split(b"\n\n")
    return [lzma.decompress(base64.b85decode(b"".join(sec.split())))
            for sec in sections if sec.split()]


def solve(board, tabs):
    """Fewest single-tile slides from board (16 ints, 0 = blank) to solved."""
    pos = [0] * 16
    start = 0
    md = 0
    for cell, t in enumerate(board):
        pos[t] = cell
        start |= t << (4 * cell)
        md += MD[t][cell]
    if start == GOAL:
        return 0
    idx = []
    for group in GROUPS:
        v = pos[0]
        for k, t in enumerate(group):
            v += pos[t] * (16 ** (k + 1))
        idx.append(v)
    p0, p1, p2 = tabs

    def corr(i0, i1, i2):
        return (((p0[i0 >> 2] >> ((i0 & 3) << 1)) & 3)
                + ((p1[i1 >> 2] >> ((i1 & 3) << 1)) & 3)
                + ((p2[i2 >> 2] >> ((i2 & 3) << 1)) & 3)) * 2

    h0 = md + corr(idx[0], idx[1], idx[2])
    # node: (board, blank, previous blank, i0, i1, i2, moves, manhattan)
    buckets = [[] for _ in range(160)]
    buckets[h0].append((start, pos[0], pos[0], idx[0], idx[1], idx[2], 0, md))
    seen = {start: 0}
    seen_get = seen.get
    f = h0
    while True:
        while not buckets[f]:
            f += 1
        stack = buckets[f]
        while stack:
            b, bl, prev, i0, i1, i2, g, bmd = stack.pop()
            if seen_get(b, 99) < g:
                continue
            ng = g + 1
            for nb, sh_nb, sh_bl, dblank in TRANS[bl]:
                if nb == prev:
                    continue
                tile = (b >> sh_nb) & 15
                nb_board = b ^ (tile << sh_nb) ^ (tile << sh_bl)
                if seen_get(nb_board, 99) <= ng:
                    continue
                seen[nb_board] = ng
                if nb_board == GOAL:
                    return ng
                gi, w = TW[tile]
                a = (bl - nb) * w
                if gi == 0:
                    j0, j1, j2 = i0 + dblank + a, i1 + dblank, i2 + dblank
                elif gi == 1:
                    j0, j1, j2 = i0 + dblank, i1 + dblank + a, i2 + dblank
                else:
                    j0, j1, j2 = i0 + dblank, i1 + dblank, i2 + dblank + a
                nmd = bmd + MD[tile][bl] - MD[tile][nb]
                nf = ng + nmd + corr(j0, j1, j2)
                buckets[nf].append(
                    (nb_board, nb, bl, j0, j1, j2, ng, nmd))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    names = []
    if os.path.isdir(in_dir):
        names = [n for n in sorted(os.listdir(in_dir))
                 if os.path.isfile(os.path.join(in_dir, n))]
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
    else:
        name = "entry.in"
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    boards = [nums[i:i + 16] for i in range(0, len(nums), 16)]
    tabs = load_tables()
    answers = [str(solve(board, tabs)) for board in boards]
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
