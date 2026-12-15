import os
import sys

sys.setrecursionlimit(10000)  # deep branch-and-bound on 40-vertex graphs


def max_clique_size(adj, n):
    """Exact maximum clique size of a graph with bitmask adjacency `adj`.

    Bitset branch and bound (BBMC style): candidates are a Python int
    bitmask, a greedy colouring of the candidates gives the upper bound,
    and vertices are tried in reverse colour order. Vertices are first
    relabelled by decreasing degree so colouring meets hubs first.
    """
    if n == 0:
        return 0
    order = sorted(range(n), key=lambda v: -adj[v].bit_count())
    pos = [0] * n
    for i, v in enumerate(order):
        pos[v] = i
    a = [0] * n
    for i, v in enumerate(order):
        m = 0
        nb = adj[v]
        while nb:
            b = nb & -nb
            m |= 1 << pos[b.bit_length() - 1]
            nb ^= b
        a[i] = m

    # Cheap greedy cliques from every start vertex for an initial bound.
    best = 1
    for start in range(n):
        cand = a[start]
        size = 1
        while cand:
            b = cand & -cand
            size += 1
            cand &= a[b.bit_length() - 1]
        if size > best:
            best = size
            if best == n:
                return best

    def expand(depth, p):
        nonlocal best
        # Greedy colouring of p: vertices[i] got colour colours[i], and a
        # clique inside p has at most colours[-1] vertices.
        vertices = []
        colours = []
        colour = 0
        rest = p
        while rest:
            colour += 1
            avail = rest
            while avail:
                b = avail & -avail
                vertices.append(b.bit_length() - 1)
                colours.append(colour)
                rest ^= b
                avail &= ~a[vertices[-1]]
                avail &= ~b
        for i in range(len(vertices) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = vertices[i]
            new_p = p & a[v]
            if new_p:
                expand(depth + 1, new_p)
            elif depth + 1 > best:
                best = depth + 1
            p ^= 1 << v

    expand(0, (1 << n) - 1)
    return best


class Cover:
    """Exact minimum vertex cover size of one graph (n <= 40)."""

    def __init__(self, adj, n):
        self.adj = adj
        self.n = n
        self.memo = {}

    def solve(self):
        return self._solve((1 << self.n) - 1)

    def _components(self, mask):
        comps = []
        rest = mask
        adj = self.adj
        while rest:
            b = rest & -rest
            comp = b
            frontier = b
            rest ^= b
            while frontier:
                nb = 0
                f = frontier
                while f:
                    bb = f & -f
                    nb |= adj[bb.bit_length() - 1]
                    f ^= bb
                frontier = nb & rest
                comp |= frontier
                rest &= ~frontier
            comps.append(comp)
        return comps

    def _bipartite_matching(self, mask):
        """Maximum matching size if the induced subgraph is bipartite.

        Returns -1 when it is not bipartite. By Koenig's theorem the
        matching size equals the minimum vertex cover size when it is.
        """
        adj = self.adj
        colour = {}
        left = []
        rest = mask
        while rest:
            b = rest & -rest
            start = b.bit_length() - 1
            colour[start] = 0
            left.append(start)
            queue = [start]
            rest ^= b
            while queue:
                v = queue.pop()
                nb = adj[v] & mask
                while nb:
                    bb = nb & -nb
                    u = bb.bit_length() - 1
                    nb ^= bb
                    if u in colour:
                        if colour[u] == colour[v]:
                            return -1
                    else:
                        colour[u] = colour[v] ^ 1
                        if colour[u] == 0:
                            left.append(u)
                        queue.append(u)
                        rest &= ~bb
        match_r = {}

        def augment(v, seen):
            nb = adj[v] & mask
            while nb:
                bb = nb & -nb
                u = bb.bit_length() - 1
                nb ^= bb
                if u in seen:
                    continue
                seen.add(u)
                if u not in match_r or augment(match_r[u], seen):
                    match_r[u] = v
                    return True
            return False

        size = 0
        for v in left:
            if augment(v, set()):
                size += 1
        return size

    def _solve(self, mask):
        adj = self.adj
        count = 0
        # Kernel reductions: isolated vertices drop out; a leaf forces its
        # only neighbour into every minimum cover.
        while True:
            changed = False
            r = mask
            while r:
                b = r & -r
                v = b.bit_length() - 1
                r ^= b
                nb = adj[v] & mask
                d = nb.bit_count()
                if d == 0:
                    mask ^= b
                    changed = True
                elif d == 1:
                    mask &= ~nb
                    count += 1
                    changed = True
                    break
            if not changed:
                break
        if not mask:
            return count
        hit = self.memo.get(mask)
        if hit is not None:
            return count + hit
        comps = self._components(mask)
        if len(comps) > 1:
            total = count + sum(self._solve(c) for c in comps)
            self.memo[mask] = total - count
            return total
        n = mask.bit_count()
        edges2 = 0
        r = mask
        while r:
            b = r & -r
            edges2 += (adj[b.bit_length() - 1] & mask).bit_count()
            r ^= b
        if edges2 <= 16 * n:
            matching = self._bipartite_matching(mask)
            if matching >= 0:
                self.memo[mask] = matching
                return count + matching
        # Minimum cover = n - maximum independent set, and an independent
        # set is a clique of the complement graph. The bitset clique search
        # on the complement is fast at n <= 40 for sparse, regular and
        # dense graphs alike, so it handles every component left over.
        verts = []
        r = mask
        while r:
            b = r & -r
            verts.append(b.bit_length() - 1)
            r ^= b
        comp_adj = [0] * n
        for i in range(n):
            nb = adj[verts[i]]
            row = 0
            for j in range(n):
                if j != i and not (nb >> verts[j]) & 1:
                    row |= 1 << j
            comp_adj[i] = row
        result = n - max_clique_size(comp_adj, n)
        self.memo[mask] = result
        return count + result


def main():
    name = next(f for f in os.listdir("/input") if f.endswith(".in"))
    with open(os.path.join("/input", name), "rb") as f:
        data = list(map(int, f.read().split()))
    it = iter(data)
    t = next(it, 0)
    answers = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(Cover(adj, n).solve()))
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", name[:-3] + ".out"), "w") as f:
        if answers:
            f.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
