"""Beat the slime mould entry: greedy marginal-benefit network growth on a
population lattice, reverse-delete pruning, large-neighborhood search and
simulated annealing (node moves / edge add-remove / shortcuts).

Targets for coverage, detour and cut-off share adapt to total population and
population-weighted cell density, leaving a margin over a typical real
railway. Deterministic: fixed seeds, fixed step counts, no internet, reads
only the city file given on the command line.
"""
import json, math, sys, time
from collections import deque
import numpy as np
from scipy.spatial import cKDTree, Delaunay, distance_matrix
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree


"""Optimizer eksperimen slime mould (kode sendiri). Dijalankan hanya di box."""

class City:
    def __init__(self, people, peaks, spacing=1.1, rot=0.0, offset=(0.0,0.0),
                 kmeans_n=0, edge_cap=3.2, knn_k=9):
        self.P = np.array(people, float)          # x,y,pop
        self.peaks = np.array(peaks, float)
        self.npeak = len(peaks)
        self.total_pop = self.P[:, 2].sum()
        self.edge_cap = edge_cap; self.knn_k = knn_k
        self.build_nodes(spacing, rot, offset, kmeans_n)
        self.build_edges()
        self.build_coverage()

    def build_nodes(self, spacing, rot=0.0, offset=(0.0,0.0), kmeans_n=0):
        P, peaks = self.P, self.peaks
        # hex lattice
        pts = []
        dy = spacing * math.sqrt(3) / 2
        row = 0
        y = -29.5
        while y <= 29.5:
            x = -29.5 + (spacing / 2 if row % 2 else 0.0)
            while x <= 29.5:
                pts.append((x, y)); x += spacing
            y += dy; row += 1
        pts = np.array(pts, float)
        if rot or offset != (0.0, 0.0):
            ca, sa = math.cos(rot), math.sin(rot)
            R = np.array([[ca, -sa], [sa, ca]])
            pts = pts @ R.T + np.array(offset)
            pts = pts[np.all(np.abs(pts) <= 29.8, axis=1)]
        # local population within 1.3 km (smoothed demand)
        tree = cKDTree(P[:, :2])
        idx = tree.query_ball_point(pts, 1.3)
        local = np.array([P[i, 2].sum() if i else 0.0 for i in idx])
        # keep lattice points whose local pop is meaningful, relative to city size:
        # threshold = pop that makes kept area cover ~92% of population (greedy by local)
        order = np.argsort(-local)
        # approximate: keep top points until cumulative local (overlapping, so scale) ...
        # simpler: keep if local >= 0.00035 * total_pop  (tuned by experiment)
        thresh = 0.00035 * self.total_pop
        keep = local >= thresh
        # also keep points near peaks and near peak-MST corridors (routing to far peaks)
        dpeak, _ = cKDTree(peaks).query(pts)
        keep |= dpeak <= 1.6
        M = minimum_spanning_tree(distance_matrix(peaks, peaks)).tocoo()
        # sample MST segments
        seg_pts = []
        for a, b in zip(M.row, M.col):
            pa, pb = peaks[a], peaks[b]
            L = math.dist(pa, pb); m = max(2, int(L / 0.8) + 1)
            seg_pts.append(pa + (pb - pa) * np.linspace(0, 1, m)[:, None])
        if seg_pts:
            seg_pts = np.vstack(seg_pts)
            dseg, _ = cKDTree(seg_pts).query(pts)
            keep |= dseg <= 1.1
        lat = pts[keep]
        # drop lattice points too close to a peak (peak node serves)
        dlat, _ = cKDTree(peaks).query(lat)
        lat = lat[dlat > 0.45]
        extra = []
        if kmeans_n:
            extra = self.kmeans_centers(kmeans_n)
            if len(extra):
                dlat, _ = cKDTree(peaks).query(extra)
                extra = extra[dlat > 0.45]
        self.nodes = np.vstack([peaks, lat] + ([extra] if len(extra) else []))
        self.n = len(self.nodes)

    def kmeans_centers(self, k):
        """Deterministic population-weighted Lloyd centers."""
        P = self.P
        # init: greedy farthest among top-pop cells
        cand_idx = np.argsort(-P[:, 2])[:800]
        centers = [P[cand_idx[0], :2]]
        dmin = np.hypot(P[cand_idx, 0] - centers[0][0], P[cand_idx, 1] - centers[0][1])
        while len(centers) < k:
            # score by pop * distance (deterministic)
            score = P[cand_idx, 2] * np.minimum(dmin, 6.0)
            j = int(np.argmax(score))
            centers.append(P[cand_idx[j], :2])
            d = np.hypot(P[cand_idx, 0] - centers[-1][0], P[cand_idx, 1] - centers[-1][1])
            dmin = np.minimum(dmin, d)
        C = np.array(centers, float)
        for _ in range(30):
            # assign cells to nearest center
            d, ii = cKDTree(C).query(P[:, :2])
            newC = C.copy()
            for j in range(k):
                m = ii == j
                if m.any():
                    w = P[m, 2]
                    newC[j] = (P[m, :2] * w[:, None]).sum(axis=0) / w.sum()
            if np.max(np.hypot(*(newC - C).T)) < 0.01:
                C = newC; break
            C = newC
        return np.clip(C, -29.8, 29.8)

    def build_edges(self):
        X = self.nodes; n = self.n
        edges = set()
        # Delaunay of all nodes, cap length
        try:
            tri = Delaunay(X)
            for t in tri.simplices:
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    a, b = int(a), int(b)
                    if math.dist(X[a], X[b]) <= self.edge_cap:
                        edges.add((min(a, b), max(a, b)))
        except Exception:
            pass
        # kNN edges
        k = min(self.knn_k, n)
        d, ii = cKDTree(X).query(X, k=k)
        for i in range(n):
            for j, dist in zip(ii[i][1:], d[i][1:]):
                j = int(j)
                if dist <= self.edge_cap:
                    edges.add((min(i, j), max(i, j)))
        # peak-peak kNN (long chords for detour)
        D = distance_matrix(self.peaks, self.peaks)
        for i in range(self.npeak):
            for j in np.argsort(D[i])[1:7]:
                j = int(j); edges.add((min(i, j), max(i, j)))
        # peak to nearest lattice nodes
        if n > self.npeak:
            d, ii = cKDTree(X[self.npeak:]).query(self.peaks, k=min(6, n - self.npeak))
            for i in range(self.npeak):
                for j in np.atleast_1d(ii[i]):
                    j = int(j) + self.npeak
                    edges.add((min(i, j), max(i, j)))
        # MST over all nodes via candidate graph is implicit; add peak MST edges
        M = minimum_spanning_tree(D).tocoo()
        for a, b in zip(M.row, M.col):
            a, b = int(a), int(b); edges.add((min(a, b), max(a, b)))
        self.edges = np.array(sorted(edges), dtype=np.int64)
        self.elen = np.hypot(*(X[self.edges[:, 0]] - X[self.edges[:, 1]]).T)
        self.e = len(self.edges)
        # adjacency candidate list per node
        self.adj = [[] for _ in range(n)]
        for ei, (a, b) in enumerate(self.edges):
            self.adj[a].append(ei); self.adj[b].append(ei)

    def build_coverage(self):
        # cells within 1.0 km of each segment
        P = self.P; X = self.nodes
        tree = cKDTree(P[:, :2])
        self.ecells = []
        self.ecovpop = np.zeros(self.e)
        for ei, (a, b) in enumerate(self.edges):
            pa, pb = X[a], X[b]
            mid = (pa + pb) / 2; rad = self.elen[ei] / 2 + 1.05
            cand = tree.query_ball_point(mid, rad)
            if not cand:
                self.ecells.append(np.empty(0, dtype=np.int64)); continue
            cand = np.array(cand, dtype=np.int64)
            pts = P[cand, :2]
            ab = pb - pa; L2 = float(ab @ ab)
            if L2 == 0:
                dist = np.hypot(*(pts - pa).T)
            else:
                t = np.clip(((pts - pa) @ ab) / L2, 0, 1)
                proj = pa + t[:, None] * ab
                dist = np.hypot(*(pts - proj).T)
            hit = cand[dist <= 0.995]
            self.ecells.append(hit)
            self.ecovpop[ei] = P[hit, 2].sum() if len(hit) else 0.0

    # ---- metrics on selected edge boolean mask ----
    def metrics(self, sel, cover_count=None):
        idx_all = np.where(sel)[0]
        # only component containing peak 0 counts (scorer ignores loose track)
        adj = [[] for _ in range(self.n)]
        for ei in idx_all:
            u, v = int(self.edges[ei, 0]), int(self.edges[ei, 1])
            adj[u].append(v); adj[v].append(u)
        seen = set([0]); stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        idx = np.array([ei for ei in idx_all
                        if int(self.edges[ei, 0]) in seen and int(self.edges[ei, 1]) in seen],
                       dtype=np.int64)
        length = float(self.elen[idx].sum()) if len(idx) else 0.0
        cc = np.zeros(len(self.P), dtype=np.int32)
        for ei in idx:
            cc[self.ecells[ei]] += 1
        cov = float(self.P[cc > 0, 2].sum() / self.total_pop)
        det, cut, connected = self.detour_cut(idx, length)
        return dict(length=length, cov=cov, detour=det, cut=cut, connected=connected)

    def detour_cut(self, idx, length):
        n = self.n
        if len(idx) == 0:
            return 9.9, 1.0, False
        a = self.edges[idx, 0]; b = self.edges[idx, 1]; w = self.elen[idx]
        G = csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
        D = dijkstra(G, indices=list(range(self.npeak)))  # peaks x nodes
        Dpp = D[:, :self.npeak]
        if not np.all(np.isfinite(Dpp)):
            return 9.9, 1.0, False
        E = distance_matrix(self.peaks, self.peaks)
        iu = np.triu_indices(self.npeak, 1)
        det = float(np.mean(Dpp[iu] / E[iu]))
        # bridges via iterative DFS lowlink on selected graph
        adj = [[] for _ in range(n)]
        for ei_pos, ei in enumerate(idx):
            u, v = int(self.edges[ei, 0]), int(self.edges[ei, 1])
            adj[u].append((v, ei_pos)); adj[v].append((u, ei_pos))
        disc = [-1] * n; low = [0] * n; parent_edge = [-1] * n
        subtree_peaks = [0] * n
        bridge_km = 0.0; timer = 0
        # iterative DFS from peak 0 (component containing peaks)
        stack = [(0, iter(adj[0]))]
        disc[0] = low[0] = timer; timer += 1
        order_parent = [-1] * n
        while stack:
            u, it = stack[-1]
            advanced = False
            for v, ei_pos in it:
                if ei_pos == parent_edge[u]:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer; timer += 1
                    parent_edge[v] = ei_pos; order_parent[v] = u
                    stack.append((v, iter(adj[v])))
                    advanced = True
                    break
                else:
                    low[u] = min(low[u], disc[v])
            if not advanced:
                stack.pop()
                p = order_parent[u]
                cnt = 1 if u < self.npeak else 0
                # children contributions already added via subtree_peaks[u] accumulation below
                subtree_peaks[u] += cnt
                if p != -1:
                    if low[u] > disc[p]:
                        # bridge p-u; strands peaks if both sides have peaks
                        below = subtree_peaks[u]
                        if 0 < below < self.npeak:
                            bridge_km += float(self.elen[idx[parent_edge[u]]])
                    low[p] = min(low[p], low[u])
                    subtree_peaks[p] += subtree_peaks[u]
        cut = bridge_km / length if length > 0 else 1.0
        return det, float(cut), True

    def cover_count(self, sel):
        cc = np.zeros(len(self.P), dtype=np.int32)
        for ei in np.where(sel)[0]:
            cc[self.ecells[ei]] += 1
        return cc

    def to_network(self, sel):
        idx = np.where(sel)[0]
        # keep only component containing peak 0, remap nodes (peaks keep order first)
        adj = [[] for _ in range(self.n)]
        for ei in idx:
            u, v = int(self.edges[ei, 0]), int(self.edges[ei, 1])
            adj[u].append(v); adj[v].append(u)
        seen = set([0]); stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        # order: peaks first in original order, then other seen nodes
        order = list(range(self.npeak)) + sorted(x for x in seen if x >= self.npeak)
        remap = {old: new for new, old in enumerate(order)}
        nodes = [[float(self.nodes[i, 0]), float(self.nodes[i, 1])] for i in order]
        links = []
        for ei in idx:
            u, v = int(self.edges[ei, 0]), int(self.edges[ei, 1])
            if u in seen and v in seen:
                links.append([remap[u], remap[v]])
        return {'nodes': nodes, 'links': links, 'peaks': list(range(self.npeak))}

"""Greedy construction + reverse-delete pruning + local search (kode sendiri, box only)."""

def skeleton(city):
    """Start: peak Delaunay-ish chords (peak-peak candidate edges with len<=9) + MST."""
    sel = np.zeros(city.e, bool)
    for ei, (a, b) in enumerate(city.edges):
        if a < city.npeak and b < city.npeak and city.elen[ei] <= 9.0:
            sel[ei] = True
    return sel

def greedy(city, cov_t, det_t, cut_t, verbose=True):
    sel = skeleton(city)
    cc = city.cover_count(sel)
    # union-find for connectivity bonus
    parent = list(range(city.n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    for ei in np.where(sel)[0]:
        union(int(city.edges[ei,0]), int(city.edges[ei,1]))
    # component peak counts
    def comp_peaks():
        from collections import Counter
        return Counter(find(i) for i in range(city.npeak))
    m = city.metrics(sel, cc)
    if verbose: print('  skeleton', {k: round(v,3) if isinstance(v,float) else v for k,v in m.items()}, 'edges', int(sel.sum()))
    # candidate pool: edges not selected; score recomputed in rounds (lazy greedy-ish)
    # benefit weights: coverage deficit, detour deficit, cut deficit
    for round_ in range(60):
        m = city.metrics(sel, cc)
        if m['cov'] >= cov_t and m['detour'] <= det_t and m['cut'] <= cut_t:
            break
        cov_def = max(0.0, cov_t - m['cov'])
        det_def = max(0.0, m['detour'] - det_t)
        cut_def = max(0.0, m['cut'] - cut_t)
        # distances peak->node for detour improvement estimate
        idx = np.where(sel)[0]
        a = city.edges[idx,0]; b = city.edges[idx,1]; w = city.elen[idx]
        G = csr_matrix((np.r_[w,w], (np.r_[a,b], np.r_[b,a])), shape=(city.n, city.n))
        D = dijkstra(G, indices=list(range(city.npeak)))  # peak x node
        Dpp = D[:, :city.npeak]
        E = distance_matrix(city.peaks, city.peaks)
        iu = np.triu_indices(city.npeak, 1)
        # current excess detour per pair (km over target*euclid)
        excess = np.maximum(0.0, Dpp - det_t * E)  # peak x peak
        total_excess = excess[iu].sum()
        uncovered_pop = city.P[cc == 0, 2]
        # score all unselected edges (vectorized coverage part, loop detour part on shortlist)
        cand = np.where(~sel)[0]
        # new covered pop per edge
        newpop = np.zeros(len(cand))
        for ci, ei in enumerate(cand):
            cells = city.ecells[ei]
            if len(cells):
                newpop[ci] = city.P[cells[cc[cells] == 0], 2].sum()
        cov_gain = newpop / city.total_pop  # share
        # heuristic score per km
        # value of coverage share: 1.0 share ~ cov_value km; scale so greedy balances
        cov_value = 2600.0 if cov_def > 0 else 300.0
        score = (cov_value * np.minimum(cov_gain, max(cov_def, 0.002))) / np.maximum(city.elen[cand], 0.2)
        # shortlist top 400 by coverage score + edges incident to peaks + long chords
        short = list(cand[np.argsort(-score)[:400]])
        # add candidate edges that connect different components or touch peaks
        cp = comp_peaks()
        for ei in cand:
            u, v = int(city.edges[ei,0]), int(city.edges[ei,1])
            if find(u) != find(v):
                short.append(ei)
        short = sorted(set(int(x) for x in short))
        best = None
        for ei in short:
            u, v = int(city.edges[ei,0]), int(city.edges[ei,1])
            wlen = city.elen[ei]
            cells = city.ecells[ei]
            npop = city.P[cells[cc[cells]==0],2].sum()/city.total_pop if len(cells) else 0.0
            val = cov_value * min(npop, max(cov_def, 0.002))
            # detour improvement: new dist via edge for peak pairs
            if det_def > 0 and total_excess > 0:
                via1 = D[:, u][:, None] + wlen + D[:, v][None, :]
                via2 = D[:, v][:, None] + wlen + D[:, u][None, :]
                via = np.minimum(via1, via2)
                imp = np.maximum(0.0, np.minimum(Dpp, det_t*E + excess) - np.maximum(via, det_t*E))
                # only upper triangle, cap at excess
                imp = np.minimum(imp, excess)
                det_gain_km = imp[iu].sum()
                val += 14.0 * det_gain_km  # km of excess removed valued
            # cut improvement: edge inside same component creates cycle; approximate value
            if cut_def > 0 and find(u) == find(v):
                # cycle length approx via current dist between u,v (use peak dists lower bound?) use wlen
                val += 18.0 * min(wlen, 3.0) * min(1.0, cut_def/0.05)
            # connectivity bonus
            if find(u) != find(v):
                pu = cp.get(find(u), 0); pv = cp.get(find(v), 0)
                if pu and pv:
                    val += 400.0
                elif pu or pv:
                    val += 6.0
            s = val / max(wlen, 0.2)
            if best is None or s > best[0]:
                best = (s, ei)
        if best is None:
            break
        # add best edge, plus in same round add other high scorers? one at a time is slow;
        # batch: re-score shortlist quickly by coverage only and add top few non-overlapping
        ei = best[1]
        sel[ei] = True; cc[city.ecells[ei]] += 1
        union(int(city.edges[ei,0]), int(city.edges[ei,1]))
        if verbose and round_ % 10 == 0:
            print(f"  greedy round {round_} len {m['length']:.0f} cov {m['cov']:.3f} det {m['detour']:.3f} cut {m['cut']:.3f} edges {int(sel.sum())}")
    m = city.metrics(sel, cc)
    if verbose: print('  greedy done', {k: round(v,3) if isinstance(v,float) else v for k,v in m.items()}, 'edges', int(sel.sum()))
    return sel, cc

def clean_disconnected(city, sel):
    idx = np.where(sel)[0]
    adj = [[] for _ in range(city.n)]
    for ei in idx:
        u, v = int(city.edges[ei,0]), int(city.edges[ei,1])
        adj[u].append(v); adj[v].append(u)
    seen = set([0]); stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    sel = sel.copy()
    for ei in idx:
        if int(city.edges[ei,0]) not in seen or int(city.edges[ei,1]) not in seen:
            sel[ei] = False
    return sel

def prune(city, sel, cc, cov_t, det_t, cut_t, verbose=True, max_passes=8):
    """Reverse-delete: try removing edges, keep constraints. Order by low value density."""
    sel = clean_disconnected(city, sel); cc = city.cover_count(sel)
    for p in range(max_passes):
        sel = clean_disconnected(city, sel); cc = city.cover_count(sel)
        m0 = city.metrics(sel, cc)
        idx = list(np.where(sel)[0])
        # value density: unique covered pop per km + peak incidence
        def density(ei):
            cells = city.ecells[ei]
            uniq = city.P[cells[cc[cells]==1],2].sum()/city.total_pop if len(cells) else 0.0
            return uniq / max(city.elen[ei], 0.2)
        idx.sort(key=lambda ei: (density(ei), -city.elen[ei]))
        removed = 0
        for ei in idx:
            if not sel[ei]:
                continue
            # quick coverage check
            cells = city.ecells[ei]
            uniq_pop = city.P[cells[cc[cells]==1],2].sum() if len(cells) else 0.0
            cov_after = m0['cov'] - uniq_pop/city.total_pop
            if cov_after < cov_t:
                continue
            sel[ei] = False; cc[cells] -= 1
            m = city.metrics(sel, cc)
            if m['connected'] and m['cov'] >= cov_t and m['detour'] <= det_t and m['cut'] <= cut_t:
                removed += 1; m0 = m
            else:
                sel[ei] = True; cc[cells] += 1
        m = city.metrics(sel, cc)
        if verbose: print(f"  prune pass {p} removed {removed} len {m['length']:.1f} cov {m['cov']:.3f} det {m['detour']:.3f} cut {m['cut']:.3f} edges {int(sel.sum())}")
        if removed == 0:
            break
    return sel, cc

"""Greedy marginal-benefit construction (kode sendiri, box only)."""

def coverage_matrix(city):
    rows=[]; cols=[]
    for ei,cells in enumerate(city.ecells):
        rows.extend([ei]*len(cells)); cols.extend(cells.tolist())
    return csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(city.e,len(city.P)))

def bridges_info(city, sel):
    idx=np.where(sel)[0]
    adj=[[] for _ in range(city.n)]
    for pos,ei in enumerate(idx):
        u,v=int(city.edges[ei,0]),int(city.edges[ei,1])
        adj[u].append((v,pos)); adj[v].append((u,pos))
    disc=[-1]*city.n; low=[0]*city.n; parent=[-1]*city.n; pedge=[-1]*city.n
    timer=0; stack=[(0,iter(adj[0]))]; disc[0]=low[0]=timer; timer+=1
    subtree=[0]*city.n; bridge_pos=set()
    while stack:
        u,it=stack[-1]; adv=False
        for v,pos in it:
            if pos==pedge[u]: continue
            if disc[v]==-1:
                disc[v]=low[v]=timer; timer+=1; parent[v]=u; pedge[v]=pos
                stack.append((v,iter(adj[v]))); adv=True; break
            else:
                low[u]=min(low[u],disc[v])
        if not adv:
            stack.pop(); subtree[u]+= 1 if u<city.npeak else 0
            p=parent[u]
            if p!=-1:
                if low[u]>disc[p]: bridge_pos.add(pedge[u])
                low[p]=min(low[p],low[u]); subtree[p]+=subtree[u]
    # components after removing bridges
    comp=[-1]*city.n; cid=0
    for s in range(city.n):
        if disc[s]==-1 or comp[s]!=-1: continue
        dq=deque([s]); comp[s]=cid
        while dq:
            u=dq.popleft()
            for v,pos in adj[u]:
                if pos in bridge_pos: continue
                if comp[v]==-1:
                    comp[v]=cid; dq.append(v)
        cid+=1
    # bridge tree
    tree=[[] for _ in range(cid)]
    stranded_km=0.0
    # peak count per component side: use subtree for bridge parent-child
    # map bridge pos -> (child node) ; child is deeper node
    pos_child={}
    for node in range(city.n):
        if pedge[node] in bridge_pos:
            pos_child[pedge[node]]=node
    for pos in bridge_pos:
        ei=idx[pos]; u,v=int(city.edges[ei,0]),int(city.edges[ei,1])
        child=pos_child[pos]; below=subtree[child]
        strand = 0<below<city.npeak
        km=float(city.elen[ei]) if strand else 0.0
        if strand: stranded_km+=km
        tree[comp[u]].append((comp[v],km)); tree[comp[v]].append((comp[u],km))
    # BFS prefix over bridge tree from comp[0]
    root=comp[0]; depth=[-1]*cid; par=[-1]*cid; pref=[0.0]*cid
    dq=deque([root]); depth[root]=0
    while dq:
        u=dq.popleft()
        for v,km in tree[u]:
            if depth[v]==-1:
                depth[v]=depth[u]+1; par[v]=u; pref[v]=pref[u]+km; dq.append(v)
    def path_stranded_km(a_node,b_node):
        a,b=comp[a_node],comp[b_node]
        if a==b or depth[a]==-1 or depth[b]==-1: return 0.0
        # lift to LCA
        x,y=a,b
        while depth[x]>depth[y]: x=par[x]
        while depth[y]>depth[x]: y=par[y]
        while x!=y:
            x=par[x]; y=par[y]
            if x==-1 or y==-1: return 0.0
        return pref[a]+pref[b]-2*pref[x]
    return dict(stranded_km=stranded_km, path_km=path_stranded_km, comp=comp)

def greedy(city, cov_t, det_t, cut_t, A=1800.0, B=0.045, C=0.9, verbose=True, max_iter=1500, init_sel=None):
    t0=time.time()
    Amat=coverage_matrix(city)
    if init_sel is not None:
        sel=init_sel.copy()
    else:
        sel=np.zeros(city.e,bool)
        # skeleton: peak MST
        Dp=distance_matrix(city.peaks,city.peaks)
        M=minimum_spanning_tree(Dp).tocoo(); mst=set((min(int(a),int(b)),max(int(a),int(b))) for a,b in zip(M.row,M.col))
        for ei,(a,b) in enumerate(city.edges):
            if (int(a),int(b)) in mst: sel[ei]=True
    cc=city.cover_count(sel)
    parent=list(range(city.n))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[ra]=rb
    for ei in np.where(sel)[0]: union(int(city.edges[ei,0]),int(city.edges[ei,1]))
    E=distance_matrix(city.peaks,city.peaks); iu=np.triu_indices(city.npeak,1)
    for it in range(max_iter):
        m=city.metrics(sel,cc)
        if m['cov']>=cov_t and m['detour']<=det_t and m['cut']<=cut_t:
            break
        cov_def=max(0.0,cov_t-m['cov']); det_def=max(0.0,m['detour']-det_t); cut_def=max(0.0,m['cut']-cut_t)
        # coverage marginal for all edges
        w_pop=np.where(cc==0, city.P[:,2], 0.0)
        newpop=Amat.dot(w_pop)/city.total_pop  # share
        root=find(0)
        in_main=np.array([find(i)==root for i in range(city.n)])
        u=city.edges[:,0]; v=city.edges[:,1]
        frontier=(~sel)&(in_main[u]|in_main[v])
        cand=np.where(frontier)[0]
        a_val=A if cov_def>0 else A*0.12
        score0=(a_val*np.minimum(newpop[cand],max(cov_def,0.001)))/np.maximum(city.elen[cand],0.3)
        short=list(cand[np.argsort(-score0)[:350]])
        # peak-peak chords
        short += [int(ei) for ei in cand if city.edges[ei,0]<city.npeak and city.edges[ei,1]<city.npeak]
        # short internal cycle edges
        internal=[int(ei) for ei in cand if in_main[city.edges[ei,0]] and in_main[city.edges[ei,1]]]
        internal.sort(key=lambda ei: city.elen[ei])
        short += internal[:120]
        short=sorted(set(short))
        # detour prep
        idx=np.where(sel)[0]; aa=city.edges[idx,0]; bb=city.edges[idx,1]; ww=city.elen[idx]
        G=csr_matrix((np.r_[ww,ww],(np.r_[aa,bb],np.r_[bb,aa])),shape=(city.n,city.n))
        D=dijkstra(G,indices=list(range(city.npeak)))
        Dpp=D[:,:city.npeak]
        # nodes unreachable get large D; frontier outside node: D inf -> via inf, gain 0 fine
        D=np.where(np.isfinite(D),D,1e6); Dpp=np.where(np.isfinite(Dpp),Dpp,1e6)
        excess=np.maximum(0.0,Dpp-det_t*E)
        binfo=bridges_info(city,sel) if cut_def>0 else None
        best=None
        for ei in short:
            uu,vv=int(city.edges[ei,0]),int(city.edges[ei,1]); wlen=float(city.elen[ei])
            val=a_val*min(float(newpop[ei]),max(cov_def,0.001))
            if det_def>0:
                via=np.minimum(D[:,uu][:,None]+wlen+D[:,vv][None,:], D[:,vv][:,None]+wlen+D[:,uu][None,:])
                gain=np.minimum(excess,np.maximum(0.0,Dpp-np.maximum(via,det_t*E)))
                val+=B*float(gain[iu].sum())
            if cut_def>0 and in_main[uu] and in_main[vv]:
                val+=C*binfo['path_km'](uu,vv)
            s=val/max(wlen,0.3)
            if best is None or s>best[0]: best=(s,ei,val)
        if best is None or best[2]<=0:
            if verbose: print('  greedy stall',m)
            break
        ei=best[1]; sel[ei]=True; cc[city.ecells[ei]]+=1
        union(int(city.edges[ei,0]),int(city.edges[ei,1]))
        if verbose and it%50==0:
            print(f"  it{it} len {m['length']:.0f} cov {m['cov']:.3f} det {m['detour']:.3f} cut {m['cut']:.3f} edges {int(sel.sum())} t {time.time()-t0:.0f}s")
    m=city.metrics(sel,cc)
    if verbose: print('  greedy done',{k:round(v,3) if isinstance(v,float) else v for k,v in m.items()},'edges',int(sel.sum()),'t',round(time.time()-t0,1))
    return sel,cc

"""Large-neighborhood search: destroy + greedy repair + prune (kode sendiri, box only)."""

def mst_edge_mask(city):
    Dp=distance_matrix(city.peaks,city.peaks)
    M=minimum_spanning_tree(Dp).tocoo()
    mst=set((min(int(a),int(b)),max(int(a),int(b))) for a,b in zip(M.row,M.col))
    mask=np.zeros(city.e,bool)
    for ei,(a,b) in enumerate(city.edges):
        if (int(a),int(b)) in mst: mask[ei]=True
    return mask

def lns(city, sel, cc, cov_t, det_t, cut_t, iters=20, seed=7, verbose=True):
    rng=np.random.default_rng(seed)
    protect=mst_edge_mask(city)
    best_sel, best_cc = sel.copy(), cc.copy()
    best_m=city.metrics(best_sel,best_cc)
    assert best_m['cov']>=cov_t and best_m['detour']<=det_t and best_m['cut']<=cut_t, best_m
    for it in range(iters):
        cur_sel=best_sel.copy()
        idx=np.where(cur_sel & ~protect)[0]
        mode=it%3
        if mode==0:
            # random removal
            frac=rng.uniform(0.08,0.25)
            kill=rng.choice(idx,size=max(5,int(len(idx)*frac)),replace=False)
        elif mode==1:
            # geographic disc removal
            center=city.nodes[rng.integers(0,city.n)]
            radius=rng.uniform(4,9)
            mid=(city.nodes[city.edges[idx,0]]+city.nodes[city.edges[idx,1]])/2
            d=np.hypot(mid[:,0]-center[0],mid[:,1]-center[1])
            kill=idx[d<=radius]
            if len(kill)<5:
                kill=rng.choice(idx,size=10,replace=False)
        else:
            # low-density / long edge removal
            dens=city.ecovpop[idx]/np.maximum(city.elen[idx],0.2)
            order=idx[np.argsort(dens)]
            k=int(len(idx)*rng.uniform(0.1,0.3))
            kill=rng.choice(order[:max(k*2,10)],size=min(k,len(order)),replace=False)
        cur_sel[kill]=False
        cur_sel=clean_disconnected(city,cur_sel)
        # ensure MST skeleton present for connectivity
        cur_sel|=protect
        A=1800*float(np.exp(rng.normal(0,0.35)))
        B=0.045*float(np.exp(rng.normal(0,0.5)))
        C=0.9*float(np.exp(rng.normal(0,0.5)))
        cur_sel,cur_cc=greedy(city,cov_t,det_t,cut_t,A=A,B=B,C=C,verbose=False,init_sel=cur_sel)
        cur_sel,cur_cc=prune(city,cur_sel,cur_cc,cov_t,det_t,cut_t,verbose=False,max_passes=2)
        m=city.metrics(cur_sel,cur_cc)
        ok=m['connected'] and m['cov']>=cov_t and m['detour']<=det_t and m['cut']<=cut_t
        if verbose:
            print(f"  LNS {it} mode{mode} kill {len(kill)} len {m['length']:.1f} cov {m['cov']:.3f} det {m['detour']:.3f} cut {m['cut']:.3f} {'ACCEPT' if ok and m['length']<best_m['length']-0.3 else ''} best {best_m['length']:.1f}")
        if ok and m['length']<best_m['length']-0.3:
            best_sel,best_cc,best_m=cur_sel,cur_cc,m
    return best_sel,best_cc

"""Dynamic metrics + simulated annealing post-process (kode sendiri, box only)."""

def dyn_metrics(city, X, edges):
    """edges: list of (u,v). Returns length, cov, detour, cut, connected."""
    if not edges:
        return dict(length=0.0, cov=0.0, detour=9.9, cut=1.0, connected=False)
    E=np.array(edges,dtype=np.int64)
    # component of peak 0
    adj=[[] for _ in range(len(X))]
    for pos,(u,v) in enumerate(edges):
        adj[u].append((v,pos)); adj[v].append((u,pos))
    seen=set([0]); stack=[0]
    while stack:
        u=stack.pop()
        for v,_ in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    if any(i not in seen for i in range(city.npeak)):
        connected=False
    else:
        connected=True
    keep=[(u,v) for u,v in edges if u in seen and v in seen]
    if not keep:
        return dict(length=0.0, cov=0.0, detour=9.9, cut=1.0, connected=False)
    K=np.array(keep,dtype=np.int64)
    seg=X[K[:,1]]-X[K[:,0]]
    elen=np.hypot(seg[:,0],seg[:,1])
    length=float(elen.sum())
    # exact coverage: cells within 0.995 km of a segment
    if not hasattr(city,'_ptree'):
        city._ptree=cKDTree(city.P[:,:2])
    covered=np.zeros(len(city.P),bool)
    for (u,v),L in zip(keep,elen):
        pa,pb=X[u],X[v]
        cand=city._ptree.query_ball_point((pa+pb)/2,L/2+1.05)
        if not cand:
            continue
        cand=np.array(cand,dtype=np.int64)
        pts=city.P[cand,:2]; ab=pb-pa; L2=float(ab@ab)
        if L2==0:
            dist=np.hypot(*(pts-pa).T)
        else:
            t=np.clip(((pts-pa)@ab)/L2,0,1)
            dist=np.hypot(*(pts-(pa+t[:,None]*ab)).T)
        covered[cand[dist<=0.995]]=True
    cov=float(city.P[covered,2].sum()/city.total_pop)
    if not connected:
        return dict(length=length,cov=cov,detour=9.9,cut=1.0,connected=False)
    # detour
    n=len(X)
    G=csr_matrix((np.r_[elen,elen],(np.r_[K[:,0],K[:,1]],np.r_[K[:,1],K[:,0]])),shape=(n,n))
    D=dijkstra(G,indices=list(range(city.npeak)))[:,:city.npeak]
    if not np.all(np.isfinite(D)):
        return dict(length=length,cov=cov,detour=9.9,cut=1.0,connected=False)
    Eu=distance_matrix(city.peaks,city.peaks); iu=np.triu_indices(city.npeak,1)
    det=float(np.mean(D[iu]/Eu[iu]))
    # bridges
    adj=[[] for _ in range(n)]
    for pos,(u,v) in enumerate(keep):
        adj[u].append((v,pos)); adj[v].append((u,pos))
    disc=[-1]*n; low=[0]*n; parent=[-1]*n; pedge=[-1]*n; subtree=[0]*n
    timer=0; stack=[(0,iter(adj[0]))]; disc[0]=low[0]=timer; timer+=1
    bridge_km=0.0
    while stack:
        u,it=stack[-1]; adv=False
        for v,pos in it:
            if pos==pedge[u]: continue
            if disc[v]==-1:
                disc[v]=low[v]=timer; timer+=1; parent[v]=u; pedge[v]=pos
                stack.append((v,iter(adj[v]))); adv=True; break
            else:
                low[u]=min(low[u],disc[v])
        if not adv:
            stack.pop(); subtree[u]+=1 if u<city.npeak else 0
            p=parent[u]
            if p!=-1:
                if low[u]>disc[p] and 0<subtree[u]<city.npeak:
                    bridge_km+=float(elen[pedge[u]])
                low[p]=min(low[p],low[u]); subtree[p]+=subtree[u]
    cut=bridge_km/length if length else 1.0
    return dict(length=length,cov=cov,detour=det,cut=float(cut),connected=True)

def objective(m,cov_t,det_t,cut_t):
    if not m['connected']:
        return m['length']+5000.0
    return (m['length']
            +5000.0*max(0.0,cov_t-m['cov'])
            +2000.0*max(0.0,m['detour']-det_t)
            +2500.0*max(0.0,m['cut']-cut_t))

def anneal(city, sel, cov_t, det_t, cut_t, steps=12000, seed=11, verbose=True):
    rng=np.random.default_rng(seed)
    X=city.nodes.copy()
    edges=[(int(city.edges[ei,0]),int(city.edges[ei,1])) for ei in np.where(sel)[0]]
    edge_set=set(edges)
    cand=[(int(a),int(b)) for a,b in city.edges]
    dens=city.ecovpop/np.maximum(city.elen,0.2)
    top_cand=[cand[i] for i in np.argsort(-dens)[:900]]
    m=dyn_metrics(city,X,edges); cur=objective(m,cov_t,det_t,cut_t)
    best=(cur,X.copy(),list(edges),dict(m))
    if verbose: print('  anneal start',round(cur,1),{k:round(v,3) if isinstance(v,float) else v for k,v in m.items()},'edges',len(edges),flush=True)
    # nodes in use
    for step in range(steps):
        T=1.2*(0.01/1.2)**(step/max(1,steps-1))
        kind=rng.random()
        X2=X; edges2=edges; undo=None
        if kind<0.45:
            # move a non-peak node in use
            used=sorted(set([u for e in edges for u in e if u>=city.npeak]))
            if not used: continue
            node=int(used[rng.integers(0,len(used))])
            X2=X.copy()
            scale=0.3*(0.3+0.7*(1-step/steps))
            nbrs=[v if u==node else u for u,v in edges if u==node or v==node]
            centroid=X[nbrs].mean(axis=0) if nbrs else X[node]
            # pull toward neighbour centroid (straighten) plus population nearby
            near=city.P[np.hypot(city.P[:,0]-X[node,0],city.P[:,1]-X[node,1])<=1.3]
            if len(near):
                pop_c=(near[:,:2]*near[:,2:3]).sum(axis=0)/near[:,2].sum()
            else:
                pop_c=X[node]
            target=0.55*centroid+0.45*pop_c
            X2[node]=np.clip(X[node]+0.5*(target-X[node])+rng.normal(0,scale,2),-29.8,29.8)
        elif kind<0.65:
            # add candidate edge
            # biased: sample from high coverage-density candidates
            rank=int(len(top_cand)*(rng.random()**2))
            e=top_cand[rank]
            if e in edge_set: continue
            edges2=edges+[e]
        elif kind<0.85:
            # remove edge
            if len(edges)<=city.npeak: continue
            i=int(rng.integers(0,len(edges)))
            edges2=edges[:i]+edges[i+1:]
        else:
            # shortcut a degree-2 node or split an edge with existing unused node
            deg={}
            nbr={}
            for u,v in edges:
                deg[u]=deg.get(u,0)+1; deg[v]=deg.get(v,0)+1
                nbr.setdefault(u,[]).append(v); nbr.setdefault(v,[]).append(u)
            deg2=[u for u,d in deg.items() if d==2 and u>=city.npeak]
            if deg2 and rng.random()<0.7:
                u=int(deg2[rng.integers(0,len(deg2))]); a,b=nbr[u]
                e=(min(a,b),max(a,b))
                if e in edge_set: continue
                edges2=[x for x in edges if u not in x]+[e]
            else:
                # split: pick edge, insert nearest unused lattice node to midpoint
                i=int(rng.integers(0,len(edges))); u,v=edges[i]
                mid=(X[u]+X[v])/2
                d=np.hypot(X[:,0]-mid[0],X[:,1]-mid[1])
                used=set([a for e in edges for a in e])
                order=np.argsort(d)
                w=None
                for cand_node in order[:40]:
                    if int(cand_node) not in used and cand_node>=city.npeak:
                        w=int(cand_node); break
                if w is None: continue
                X2=X.copy(); X2[w]=np.clip(mid+rng.normal(0,0.4,2),-29.8,29.8)
                edges2=edges[:i]+edges[i+1:]+[(min(u,w),max(u,w)),(min(w,v),max(w,v))]
        m2=dyn_metrics(city,X2,edges2)
        obj2=objective(m2,cov_t,det_t,cut_t)
        if obj2<=cur or rng.random()<math.exp(-(obj2-cur)/max(T,1e-9)):
            X,edges,cur,m=X2,edges2,obj2,m2
            edge_set=set(edges)
            if obj2<best[0]:
                best=(obj2,X.copy(),list(edges),dict(m2))
        if verbose and step%2000==1999:
            print(f"  anneal {step+1} T{T:.2f} cur {cur:.1f} best {best[0]:.1f} len {best[3]['length']:.1f} cov {best[3]['cov']:.3f} det {best[3]['detour']:.3f} cut {best[3]['cut']:.3f}",flush=True)
    return best[1],best[2],best[3]

def edges_to_network(city,X,edges):
    adj=[[] for _ in range(len(X))]
    for u,v in edges:
        adj[u].append(v); adj[v].append(u)
    seen=set([0]); stack=[0]
    while stack:
        u=stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    order=list(range(city.npeak))+sorted(x for x in seen if x>=city.npeak)
    remap={old:new for new,old in enumerate(order)}
    nodes=[[float(X[i,0]),float(X[i,1])] for i in order]
    links=[[remap[u],remap[v]] for u,v in edges if u in seen and v in seen]
    return {'nodes':nodes,'links':links,'peaks':list(range(city.npeak))}


def targets(people):
    P = np.array(people, float)
    tot = P[:, 2].sum()
    pw_cell = float((P[:, 2] ** 2).sum() / tot) if tot > 0 else 0.0
    d = pw_cell / 1000.0
    pop_term = math.log(min(max(tot, 1.0), 13_000_000.0) / 2_500_000.0)
    cov_t = min(0.82, max(0.70, 0.705 + 0.02 * pop_term + 0.055 * math.tanh(max(0.0, d - 2.0) / 4.0)))
    det_t = min(1.365, max(1.285, 1.365 - 0.02 * pop_term - 0.008 * max(0.0, d - 2.0)))
    cut_t = 0.016
    return cov_t, det_t, cut_t


def design(people, peaks):
    cov_t, det_t, cut_t = targets(people)
    city = City(people, peaks, spacing=1.1)
    sel, cc = greedy(city, cov_t, det_t, cut_t, A=1800.0, B=0.03, C=0.6, verbose=False)
    sel, cc = prune(city, sel, cc, cov_t, det_t, cut_t, verbose=False)
    lns_iters = 9 if city.n > 2000 else (12 if city.n > 1700 else 18)
    sel, cc = lns(city, sel, cc, cov_t, det_t, cut_t, iters=lns_iters, seed=7, verbose=False)
    # anneal from LNS solution; keep whichever feasible solution is shorter
    anneal_steps = 9000 if city.n > 2000 else 14000
    X, edges, bm = anneal(city, sel, cov_t, det_t, cut_t, steps=anneal_steps, seed=11, verbose=False)
    m0 = city.metrics(sel, cc)
    feasible0 = m0['connected'] and m0['cov'] >= cov_t and m0['detour'] <= det_t and m0['cut'] <= cut_t
    feasible_a = bm['connected'] and bm['cov'] >= cov_t - 0.002 and bm['detour'] <= det_t and bm['cut'] <= cut_t
    if feasible_a and (not feasible0 or bm['length'] < m0['length']):
        return edges_to_network(city, X, edges)
    if feasible0:
        return city.to_network(sel)
    # fallback: anneal result if it at least connects peaks, else greedy network
    if bm['connected']:
        return edges_to_network(city, X, edges)
    return city.to_network(sel)


if __name__ == '__main__':
    import json as _json
    import sys as _sys
    _city = _json.load(open(_sys.argv[1]))
    _net = design(_city['people'], _city['peaks'])
    _json.dump(_net, open(_sys.argv[2], 'w'))
