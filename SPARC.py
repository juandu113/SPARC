#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import time
import random
import argparse
from collections import defaultdict, Counter

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

np.seterr(all='ignore')

try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def normalize_feats(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (x - mean) / std

def split_line(line):
    line = line.strip()
    if not line:
        return None
    parts = line.split('\t') if '\t' in line else line.split(',')
    parts = [p.strip() for p in parts]
    return parts if len(parts) >= 3 else None

class Settings:

    dataset = 'tmall'
    data_dir = None
    target_behavior = None
    graph_mode = 'all'

    d = 32
    n_layers = 3
    K = 8
    L = 20
    Ks = 10
    E = 4
    Tr = 10
    M = 32

    d_state = 16
    expand = 2
    conv_kernel = 4

    lr = 5e-4
    batch_size = 256
    weight_decay = 1e-4
    lambda_bal = 0.01
    dropout = 0.2
    grad_clip = 5.0
    epochs = 200
    patience = 20
    eval_every = 1

    n_time_buckets = 10
    n_deg_buckets = 5
    n_roles = 3
    n_rels = 3

    seed = 42
    topk = 10
    eval_block = 512
    use_faiss = True
    device = None

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
        if self.device is None:
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu')
        cfg = DATASET_CONFIGS.get(self.dataset, {})
        if self.target_behavior is None:
            self.target_behavior = cfg.get('target', 'buy')
        if self.data_dir is None:
            self.data_dir = os.path.join('..', 'Data', self.dataset)

DATASET_CONFIGS = {

    'tmall':        {'target': 'buy'},
    'taobao':       {'target': 'buy'},
    'jdata':        {'target': 'order'},
    'retailrocket': {'target': 'transaction'},
}

class SPARCData:

    def __init__(self, args):
        self.args = args
        t0 = time.time()
        print(f"[Data] loading {args.data_dir}/interactions.txt ...")
        self._load()
        self._split()
        self._build_lightgcn_graph()
        self._build_archive_graphs_and_walks()
        self._extract_features()
        print(f"[Data] done in {time.time() - t0:.1f}s")

    def _load(self):
        args = self.args
        path = os.path.join(args.data_dir, 'interactions.txt')
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"[Data] {path} not found.\n"
                f"       Expected format (one interaction per line):\n"
                f"       user_id\\titem_id\\tbehavior\\ttimestamp")

        user_map, item_map, beh_map = {}, {}, {}
        rows = []
        order = 0
        with open(path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc='read', mininterval=5.0, leave=False):
                parts = split_line(line)
                if parts is None:
                    continue
                u, i, b = parts[0], parts[1], parts[2]
                t = float(parts[3]) if len(parts) > 3 and parts[3] else 0.0
                if u not in user_map:
                    user_map[u] = len(user_map)
                if i not in item_map:
                    item_map[i] = len(item_map)
                if b not in beh_map:
                    beh_map[b] = len(beh_map)
                rows.append((user_map[u], item_map[i], beh_map[b], t, order))
                order += 1

        self.n_users, self.n_items = len(user_map), len(item_map)
        if args.target_behavior not in beh_map:
            raise ValueError(
                f"[Data] target behavior '{args.target_behavior}' not in "
                f"{sorted(beh_map)}; pass --target <label>")
        self.target_beh = args.target_behavior
        self.beh2id = beh_map
        self.beh_names = sorted(beh_map, key=beh_map.get)
        self.tid = beh_map[args.target_behavior]

        archives = defaultdict(list)
        for u, i, b, t, o in rows:
            archives[u].append((t, o, i, b))
        self.archives = {}
        for u, ev in archives.items():
            ev.sort(key=lambda x: (x[0], x[1]))
            self.archives[u] = [(i, b, t) for (t, o, i, b) in ev]

        n_int = len(rows)
        dens = n_int / (self.n_users * self.n_items) * 100.0
        print(f"[Data] users={self.n_users:,}  items={self.n_items:,}  "
              f"interactions={n_int:,}  behaviors={self.beh_names}  "
              f"density={dens:.4f}%")

    def _split(self):
        self.train_pairs = []
        self.val_items, self.test_items = {}, {}
        self.train_item_sets = defaultdict(set)
        self.kept = {}

        for u, arch in self.archives.items():
            tgt_pos = [k for k, (_, b, _) in enumerate(arch)
                       if b == self.tid]
            n = len(tgt_pos)
            drop = set()
            if n >= 3:
                nb = max(1, int(round(n * 0.1)))
                te = tgt_pos[-nb:]
                va = tgt_pos[-2 * nb:-nb]
                drop = set(te) | set(va)
                self.test_items[u] = sorted({arch[k][0] for k in te})
                self.val_items[u] = sorted({arch[k][0] for k in va})
            elif n == 2:
                drop = {tgt_pos[-1], tgt_pos[-2]}
                self.test_items[u] = [arch[tgt_pos[-1]][0]]
                self.val_items[u] = [arch[tgt_pos[-2]][0]]
            elif n == 1:
                drop = {tgt_pos[-1]}
                self.test_items[u] = [arch[tgt_pos[-1]][0]]

            kept = [occ for k, occ in enumerate(arch) if k not in drop]
            self.kept[u] = kept
            for i, b, _ in kept:
                self.train_item_sets[u].add(i)
                if b == self.tid:
                    self.train_pairs.append((u, i))

        if not self.train_pairs:
            raise ValueError("[Data] no training target interactions")
        print(f"[Data] train target pairs={len(self.train_pairs):,}  "
              f"val users={len(self.val_items):,}  "
              f"test users={len(self.test_items):,}")

    def _build_lightgcn_graph(self):
        args = self.args
        n_u, n_i = self.n_users, self.n_items
        pairs = set()
        for u, kept in self.kept.items():
            for i, b, _ in kept:
                if args.graph_mode == 'target' and b != self.tid:
                    continue
                pairs.add((u, i))
        rows = np.array([p[0] for p in pairs], dtype=np.int64)
        cols = np.array([p[1] for p in pairs], dtype=np.int64)
        vals = np.ones(len(pairs), dtype=np.float32)
        R = sp.coo_matrix((vals, (rows, cols)), shape=(n_u, n_i)).tocsr()

        adj = sp.bmat([[None, R], [R.T, None]], format='coo')
        deg = np.asarray(adj.sum(axis=1)).flatten()
        d_inv_sqrt = np.power(np.maximum(deg, 1e-12), -0.5)
        adj_norm = (sp.diags(d_inv_sqrt) @ adj @ sp.diags(d_inv_sqrt)).tocoo()

        idx = torch.LongTensor(np.vstack([adj_norm.row, adj_norm.col]))
        val = torch.FloatTensor(adj_norm.data)
        self.adj = torch.sparse_coo_tensor(
            idx, val, (n_u + n_i, n_u + n_i)).coalesce()
        print(f"[Data] LightGCN graph: {len(pairs):,} unique ui-pairs "
              f"(mode={args.graph_mode})")

    def _build_archive_graphs_and_walks(self):
        args = self.args
        rng = random.Random(args.seed)
        K, L = args.K, args.L
        n = self.n_users

        self.occ_deg = [None] * n
        self.occ_role = [None] * n
        self.seq_out = [None] * n
        self.ret_out = [None] * n
        self.occ_beh = [None] * n
        self.arch_len = np.zeros(n, dtype=np.int64)

        tokens = np.zeros((n, K, L, 5), dtype=np.uint8)
        walk_len = np.ones((n, K), dtype=np.int64)

        n_rev_users, rev_ratio_acc = 0, 0.0

        for u, kept in tqdm(self.kept.items(), desc='archive-graphs',
                            mininterval=5.0, leave=False):
            N = len(kept)
            self.arch_len[u] = N
            items = [i for i, b, t in kept]
            behs = [b for i, b, t in kept]
            ts = [t for i, b, t in kept]

            seq = [k + 1 if k + 1 < N else -1 for k in range(N)]
            ret = [-1] * N
            last = {}
            role = [0] * N
            for p, it in enumerate(items):
                if it in last:
                    ret[last[it]] = p
                    role[p] = 2
                    if role[last[it]] == 0:
                        role[last[it]] = 1
                last[it] = p

            deg = [0] * N
            for p in range(N):
                if seq[p] >= 0:
                    deg[p] += 1
                    deg[seq[p]] += 1
                if ret[p] >= 0:
                    deg[p] += 1
                    deg[ret[p]] += 1

            self.occ_deg[u], self.occ_role[u] = deg, role
            self.seq_out[u], self.ret_out[u] = seq, ret
            self.occ_beh[u] = behs

            n_ret = sum(1 for x in ret if x >= 0)
            if n_ret > 0:
                n_rev_users += 1
                rev_ratio_acc += n_ret / max(1, N - 1)

            deg_b = [min(args.n_deg_buckets - 1,
                         int(math.log2(1 + dg))) for dg in deg]
            for k in range(K):
                cur = rng.randrange(N)
                prev_t = ts[cur]
                tokens[u, k, 0, 0] = behs[cur]
                tokens[u, k, 0, 1] = deg_b[cur]
                tokens[u, k, 0, 2] = role[cur]
                tokens[u, k, 0, 3] = 0
                tokens[u, k, 0, 4] = 0
                j = 1
                while j < L:
                    outs = []
                    if seq[cur] >= 0:
                        outs.append((1, seq[cur]))
                    if ret[cur] >= 0:
                        outs.append((2, ret[cur]))
                    if not outs:
                        break
                    rel, nxt = outs[rng.randrange(len(outs))]
                    dt = ts[nxt] - prev_t
                    tb = (min(args.n_time_buckets - 1,
                              int(math.log(1 + dt, 4))) if dt > 0 else 0)
                    tokens[u, k, j, 0] = behs[nxt]
                    tokens[u, k, j, 1] = deg_b[nxt]
                    tokens[u, k, j, 2] = role[nxt]
                    tokens[u, k, j, 3] = rel
                    tokens[u, k, j, 4] = tb
                    prev_t = ts[nxt]
                    cur = nxt
                    j += 1
                walk_len[u, k] = j

        self.tokens = torch.from_numpy(tokens)
        self.walk_len = torch.from_numpy(walk_len)
        print(f"[Data] users with revisit edges: "
              f"{n_rev_users / max(1, n) * 100:.1f}%  "
              f"avg revisit ratio: "
              f"{rev_ratio_acc / max(1, n_rev_users):.3f}")

    def _enum_paths(self, u):
        seq, ret = self.seq_out[u], self.ret_out[u]
        behs = self.occ_beh[u]
        for p in range(len(behs)):
            for r1, q1 in ((1, seq[p]), (2, ret[p])):
                if q1 < 0:
                    continue
                for r2, q2 in ((1, seq[q1]), (2, ret[q1])):
                    if q2 < 0:
                        continue
                    t2 = (behs[p], r1, behs[q1], r2, behs[q2])
                    yield t2
                    for r3, q3 in ((1, seq[q2]), (2, ret[q2])):
                        if q3 < 0:
                            continue
                        yield t2 + (behs[q2], r3, behs[q3])

    def _extract_features(self):
        args = self.args
        n = self.n_users
        micro = np.zeros((n, 8), dtype=np.float32)
        macro = np.zeros((n, 6), dtype=np.float32)

        motif_global = Counter()
        nA = len(self.beh_names)
        for u in tqdm(range(n), desc='features',
                      mininterval=5.0, leave=False):
            kept = self.kept.get(u, [])
            N = len(kept)
            if N == 0:
                continue
            seq, ret, deg = self.seq_out[u], self.ret_out[u], self.occ_deg[u]
            behs, ts = self.occ_beh[u], [t for i, b, t in kept]

            E_ret = sum(1 for x in ret if x >= 0)
            micro[u, 0] = E_ret / max(1, N - 1)
            if E_ret > 0:
                micro[u, 1] = sum(ret[p] - p for p in range(N)
                                  if ret[p] >= 0) / (E_ret * N)
            eset = set()
            for p in range(N):
                if seq[p] >= 0:
                    eset.add((p, seq[p]))
                if ret[p] >= 0:
                    eset.add((p, ret[p]))
            nbrs = defaultdict(list)
            for a, b in eset:
                nbrs[a].append(b)
                nbrs[b].append(a)
            E = len(eset)
            micro[u, 5] = (2.0 * E / N) / max(1, N - 1)
            if N > 1:
                dg = np.array(deg, dtype=np.float64)
                micro[u, 2] = sum(x * (x - 1) / 2.0 for x in deg) / \
                    (N * (N - 1) / 2.0)
                micro[u, 3] = 0.0
                micro[u, 4] = float((dg >= 3).sum()) / N
                micro[u, 6] = dg.std() / max(1, N - 1)
                tri_e, cl_acc, cl_n = 0, 0.0, 0
                for v, nv in nbrs.items():
                    dv = len(nv)
                    if dv < 2:
                        continue
                    e_v = 0
                    for a_i in range(dv):
                        for b_i in range(a_i + 1, dv):
                            if (nv[a_i], nv[b_i]) in eset or \
                               (nv[b_i], nv[a_i]) in eset:
                                e_v += 1
                    tri_e += e_v
                    cl_acc += 2.0 * e_v / (dv * (dv - 1))
                    cl_n += 1
                micro[u, 3] = (tri_e / 3.0) / \
                    max(1.0, N * (N - 1) * (N - 2) / 6.0)
                micro[u, 7] = cl_acc / cl_n if cl_n else 0.0

            pa = np.bincount(behs, minlength=nA).astype(np.float64)
            pa = pa / max(1, pa.sum())
            nz = pa[pa > 0]
            H_a = -(nz * np.log(nz)).sum() / max(1e-9, math.log(nA))
            cov = float((pa > 0).sum()) / nA
            trans = Counter(zip(behs[:-1], behs[1:]))
            ptot = max(1, sum(trans.values()))
            pt = np.array([c / ptot for c in trans.values()])
            H_t = -(pt * np.log(pt)).sum() / max(1e-9, math.log(nA * nA))
            dts = [math.log1p(max(0.0, ts[k + 1] - ts[k]))
                   for k in range(N - 1)]
            macro[u] = [math.log1p(N), cov, H_a, H_t,
                        float(np.mean(dts)) if dts else 0.0,
                        float(np.std(dts)) if dts else 0.0]

            for t in self._enum_paths(u):
                motif_global[t] += 1

        vocab = [t for t, _ in motif_global.most_common(args.M)]
        motif_index = {t: j for j, t in enumerate(vocab)}
        meso = np.zeros((n, args.M), dtype=np.float32)
        for u in range(n):
            if self.arch_len[u] == 0:
                continue
            for t in self._enum_paths(u):
                j = motif_index.get(t)
                if j is not None:
                    meso[u, j] += 1.0
        meso = np.log1p(meso)

        self.feats = torch.from_numpy(np.hstack(
            [normalize_feats(micro),
             normalize_feats(meso)[:, :len(vocab)],
             normalize_feats(macro)]).astype(np.float32))
        print(f"[Data] motif vocabulary: {len(vocab)}/{args.M} templates; "
              f"feature dim = {self.feats.shape[1]}")

    def finalize(self):
        self.arch_len_t = torch.from_numpy(self.arch_len)
        self.train_pairs_u = torch.from_numpy(
            np.array([p[0] for p in self.train_pairs], dtype=np.int64))
        self.train_pairs_i = torch.from_numpy(
            np.array([p[1] for p in self.train_pairs], dtype=np.int64))

class MambaLite(nn.Module):

    def __init__(self, d_model, d_state=16, expand=2, kernel=4):
        super().__init__()
        self.d = d_model
        self.ed = expand * d_model
        self.N = d_state
        self.dt_rank = max(1, self.ed // 16)

        self.in_proj = nn.Linear(d_model, 2 * self.ed, bias=False)
        self.conv1d = nn.Conv1d(self.ed, self.ed, kernel,
                                groups=self.ed, padding=kernel - 1)
        self.x_proj = nn.Linear(self.ed, self.dt_rank + 2 * d_state,
                                bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.ed, bias=True)

        dt_init = torch.exp(torch.rand(self.ed) *
                            (math.log(0.1) - math.log(0.001)) +
                            math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt_init +
                                     torch.log(-torch.expm1(-dt_init)))

        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(
            torch.log(A.unsqueeze(0).repeat(self.ed, 1)))
        self.D = nn.Parameter(torch.ones(self.ed))
        self.out_proj = nn.Linear(self.ed, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = self.conv1d(u.transpose(1, 2))[..., :T].transpose(1, 2)
        u = F.silu(u)

        dbl = self.x_proj(u)
        dt = F.softplus(self.dt_proj(dbl[..., :self.dt_rank]))
        Bp = dbl[..., self.dt_rank:self.dt_rank + self.N]
        Cp = dbl[..., self.dt_rank + self.N:]

        A = -torch.exp(self.A_log)
        h = x.new_zeros(B, self.ed, self.N)
        ys = []
        for t in range(T):
            decay = torch.exp(dt[:, t].unsqueeze(-1) * A.unsqueeze(0))
            inp = (dt[:, t].unsqueeze(-1) * Bp[:, t].unsqueeze(1) *
                   u[:, t].unsqueeze(-1))
            h = decay * h + inp
            ys.append(torch.einsum('ben,bn->be', h, Cp[:, t]))
        y = torch.stack(ys, dim=1) + self.D * u
        y = y * F.silu(z)
        return self.out_proj(y)

class LightGCN(nn.Module):

    def __init__(self, n_users, n_items, d, n_layers):
        super().__init__()
        self.n_users, self.n_items = n_users, n_items
        self.n_layers = n_layers
        self.user_emb = nn.Embedding(n_users, d)
        self.item_emb = nn.Embedding(n_items, d)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, adj):
        e0 = torch.cat([self.user_emb.weight, self.item_emb.weight], 0)
        out, e = [e0], e0
        for _ in range(self.n_layers):
            e = torch.sparse.mm(adj, e)
            out.append(e)
        return torch.stack(out, 0).mean(0)

class SPARCModel(nn.Module):

    def __init__(self, args, meta):
        super().__init__()
        self.args = args
        d = args.d
        self.d = d
        self.register_buffer('tokens', torch.empty(0, dtype=torch.uint8),
                             persistent=False)
        self.register_buffer('walk_len', torch.empty(0, dtype=torch.long),
                             persistent=False)
        self.register_buffer('feats', torch.empty(0), persistent=False)
        self.register_buffer('arch_len', torch.empty(0, dtype=torch.long),
                             persistent=False)
        self.register_buffer('nbr', torch.zeros(1, 1, dtype=torch.long),
                             persistent=False)

        self.lg = LightGCN(meta['n_users'], meta['n_items'],
                           d, args.n_layers)

        self.act_emb = nn.Embedding(meta['n_beh'], d)
        self.deg_emb = nn.Embedding(args.n_deg_buckets, d)
        self.role_emb = nn.Embedding(args.n_roles, d)
        self.rel_emb = nn.Embedding(args.n_rels, d)
        self.time_emb = nn.Embedding(args.n_time_buckets, d)
        for e in (self.act_emb, self.deg_emb, self.role_emb,
                  self.rel_emb, self.time_emb):
            nn.init.xavier_uniform_(e.weight)

        self.mamba = MambaLite(d, args.d_state, args.expand,
                               args.conv_kernel)
        self.drop = nn.Dropout(args.dropout)
        self.phi_g = nn.Linear(8, d)
        self.phi_m = nn.Linear(meta['M'], d)
        self.phi_s = nn.Linear(6, d)
        self.fuse = nn.Linear(4 * d, d)
        self.fuse_ln = nn.LayerNorm(d)

        self.router = nn.Sequential(
            nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, args.E))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            for _ in range(args.E)])
        self.Wq = nn.Linear(d, d)
        self.Wk = nn.Linear(d, d)
        self.att = nn.Linear(2 * d + 1, 1, bias=False)
        self.WT = nn.Linear(d, d)

        self.alpha_mlp = nn.Sequential(
            nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 1))

    def struct_rep(self, uids):
        tk = self.tokens[uids].long()
        B, K, L, _ = tk.shape
        x = (self.act_emb(tk[..., 0]) + self.deg_emb(tk[..., 1]) +
             self.role_emb(tk[..., 2]) + self.rel_emb(tk[..., 3]) +
             self.time_emb(tk[..., 4]))
        x = self.drop(x)
        H = self.mamba(x.reshape(B * K, L, self.d)).view(B, K, L, self.d)

        lens = self.walk_len[uids]
        mask = (torch.arange(L, device=x.device)[None, None, :] <
                lens[:, :, None]).float().unsqueeze(-1)
        p = (H * mask).sum(dim=(1, 2)) / \
            lens.sum(dim=1).clamp(min=1).unsqueeze(-1)

        f = self.feats[uids]
        M = self.phi_m.in_features
        zg = self.phi_g(f[:, :8])
        zm = self.phi_m(f[:, 8:8 + M])
        zs = self.phi_s(f[:, 8 + M:])
        z = self.fuse_ln(self.fuse(torch.cat([p, zg, zm, zs], dim=-1)))
        return z

    def forward(self, uids, adj):
        nbr = self.nbr[uids]
        e_all = self.lg(adj)
        eu = e_all[:self.lg.n_users]
        ei = e_all[self.lg.n_users:]

        uniq, inv = torch.unique(
            torch.cat([uids, nbr.reshape(-1)]), return_inverse=True)
        z_all = self.struct_rep(uniq)
        z_u = z_all[inv[:len(uids)]]
        z_v = z_all[inv[len(uids):]].view(len(uids), -1, self.d)

        zu1 = z_u.unsqueeze(1)
        c = torch.cat([zu1.expand_as(z_v), z_v,
                       (zu1 - z_v).abs(), zu1 * z_v], dim=-1)
        gamma = F.softmax(self.router(c), dim=-1)
        q = sum(gamma[..., e:e + 1] * self.experts[e](z_v)
                for e in range(self.args.E))

        sim = F.cosine_similarity(zu1, z_v, dim=-1,
                                  eps=1e-8).unsqueeze(-1)
        eps = F.leaky_relu(self.att(torch.cat(
            [self.Wq(zu1).expand(-1, q.size(1), -1),
             self.Wk(q), sim], dim=-1))).squeeze(-1)
        beta = F.softmax(eps, dim=1)
        T = (beta.unsqueeze(-1) * q).sum(dim=1)

        logN = torch.log1p(self.arch_len[uids].float()).unsqueeze(-1)
        alpha = torch.sigmoid(self.alpha_mlp(
            torch.cat([logN, z_u], dim=-1)))

        h = eu[uids] + alpha * self.WT(T)
        return h, ei, gamma

    @staticmethod
    def balance_loss(gamma):
        gbar = gamma.reshape(-1, gamma.size(-1)).mean(dim=0)
        return (gbar ** 2).sum()

@torch.no_grad()
def refresh_neighbors(model, args, verbose=True):
    t0 = time.time()
    model.eval()
    n = model.lg.n_users
    zs = []
    for s in range(0, n, 8192):
        uids = torch.arange(s, min(s + 8192, n), device=args.device)
        zs.append(F.normalize(model.struct_rep(uids), dim=-1))
    z = torch.cat(zs)

    Ks = args.Ks
    rows = torch.arange(n, device=args.device)
    nbr = torch.zeros(n, Ks, dtype=torch.long, device=args.device)
    backend = 'torch-topk'
    if args.use_faiss and HAS_FAISS:
        try:
            index = faiss.IndexHNSWFlat(z.size(1), 32)
            index.add(z.cpu().numpy())
            _, I = index.search(z.cpu().numpy(), Ks + 1)
            I = torch.from_numpy(I).to(args.device)
            keep = I != rows[:, None]
            for r in range(n):
                nbr[r] = I[r][keep[r]][:Ks]
            backend = 'faiss-HNSW'
        except Exception:
            nbr.zero_()
    if backend == 'torch-topk':
        for s in range(0, n, 4096):
            e = min(s + 4096, n)
            sims = z[s:e] @ z.T
            topi = torch.topk(sims, Ks + 1, dim=1).indices
            blk_rows = torch.arange(s, e, device=args.device)
            keep = topi != blk_rows[:, None]
            for r in range(e - s):
                nbr[s + r] = topi[r][keep[r]][:Ks]
            del sims, topi
    model.nbr = nbr
    model.train()
    if verbose:
        print(f"[Refresh] {n:,} users x K_s={Ks} neighbors "
              f"({time.time() - t0:.1f}s, backend={backend})")

@torch.no_grad()
def evaluate(model, data, args, split='val'):
    model.eval()
    gold = data.val_items if split == 'val' else data.test_items
    users = sorted(gold.keys())
    K = args.topk
    adj = data.adj
    e_all = model.lg(adj)
    ei = e_all[model.lg.n_users:]

    rec_sum, ndcg_sum, hr_sum = 0.0, 0.0, 0.0
    bs = args.eval_block
    for s in tqdm(range(0, len(users), bs), desc=f'eval-{split}',
                  mininterval=10.0, leave=False):
        chunk = users[s:s + bs]
        uids = torch.tensor(chunk, dtype=torch.long, device=args.device)
        h, _, _ = model.forward(uids, adj)
        scores = h @ ei.T
        for r, u in enumerate(chunk):
            ti = data.train_item_sets.get(u)
            if ti:
                scores[r, torch.tensor(sorted(ti),
                                       device=args.device)] = -1e9
        topk_idx = torch.topk(scores, K, dim=1).indices.cpu().numpy()
        for r, u in enumerate(chunk):
            pos = set(gold[u])
            hits = [j for j, i in enumerate(topk_idx[r]) if int(i) in pos]
            rec_sum += len(hits) / max(1, len(pos))
            dcg = sum(1.0 / math.log2(j + 2) for j in hits)
            idcg = sum(1.0 / math.log2(k + 2)
                       for k in range(min(K, len(pos))))
            ndcg_sum += dcg / idcg if idcg > 0 else 0.0
            hr_sum += 1.0 if hits else 0.0
    n_eval = max(1, len(users))
    return rec_sum / n_eval, ndcg_sum / n_eval, hr_sum / n_eval

def print_evaluation(tag, rec, ndcg, hr):
    lines = [f"  {tag}  Recall@10 : {rec:.4f}",
             f"  {tag}  NDCG@10   : {ndcg:.4f}",
             f"  {tag}  HR@10     : {hr:.4f}"]
    w = max(len(ln) for ln in lines) + 2
    print("┌" + "─" * w + "┐")
    for ln in lines:
        print("│" + ln.ljust(w) + "│")
    print("└" + "─" * w + "┘")

def train(args):
    set_seed(args.seed)
    data = SPARCData(args)
    data.finalize()
    data.adj = data.adj.to(args.device)
    data.tokens = data.tokens.to(args.device)
    data.walk_len = data.walk_len.to(args.device)
    data.feats = data.feats.to(args.device)
    data.arch_len_t = data.arch_len_t.to(args.device)
    data.train_pairs_u = data.train_pairs_u
    data.train_pairs_i = data.train_pairs_i

    model = SPARCModel(args, {
        'n_users': data.n_users, 'n_items': data.n_items,
        'n_beh': len(data.beh_names), 'M': data.feats.shape[1] - 14
    }).to(args.device)
    model.tokens = data.tokens
    model.walk_len = data.walk_len
    model.feats = data.feats
    model.arch_len = data.arch_len_t

    n_emb = (data.n_users + data.n_items) * args.d
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[Model] total params={n_total:,}  "
          f"(embedding={n_emb:,}, structural+migration={n_total - n_emb:,})")
    print(f"[Train] lr={args.lr}  λ_bal={args.lambda_bal}  "
          f"λ_Θ={args.weight_decay}  dropout={args.dropout}  "
          f"batch={args.batch_size}  d={args.d}  L={args.n_layers}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    pairs_u, pairs_i = data.train_pairs_u, data.train_pairs_i
    n_pairs = len(pairs_u)
    n_items = data.n_items

    refresh_neighbors(model, args)
    best = {'ndcg': -1.0, 'epoch': -1,
            'state': {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()},
            'nbr': None}
    wait = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if epoch % args.Tr == 0:
            refresh_neighbors(model, args)
        model.train()
        perm = torch.randperm(n_pairs)
        ep_loss, ep_bal, nb = 0.0, 0.0, 0
        pbar = tqdm(range(0, n_pairs, args.batch_size),
                    desc=f'epoch {epoch}', mininterval=10.0, leave=False)
        for s in pbar:
            idx = perm[s:s + args.batch_size]
            u = pairs_u[idx].to(args.device)
            ip = pairs_i[idx].to(args.device)
            ineg = torch.randint(0, n_items, (len(u),), device=args.device)
            h, ei, gamma = model(u, data.adj)
            yp = (h * ei[ip]).sum(-1)
            yn = (h * ei[ineg]).sum(-1)
            bpr = -F.logsigmoid(yp - yn).mean()
            bal = SPARCModel.balance_loss(gamma)
            loss = bpr + args.lambda_bal * bal
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_value_(model.parameters(), args.grad_clip)
            opt.step()
            ep_loss += bpr.item()
            ep_bal += bal.item()
            nb += 1
            pbar.set_postfix(loss=f"{ep_loss / nb:.4f}")
        dt = time.time() - t0

        msg = (f"Epoch {epoch:>3d} | BPR {ep_loss / max(1, nb):.5f} | "
               f"bal {ep_bal / max(1, nb):.4f} | {dt:.1f}s")
        if epoch % args.eval_every == 0:
            r, n_, h_ = evaluate(model, data, args, split='val')
            msg += f" | val R@10 {r:.4f} N@10 {n_:.4f} HR@10 {h_:.4f}"
            if n_ > best['ndcg']:
                best['ndcg'], best['epoch'] = n_, epoch
                best['state'] = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()}
                best['nbr'] = model.nbr.detach().cpu().clone()
                wait = 0
            else:
                wait += 1
        print(msg)
        if wait >= args.patience:
            print(f"[EarlyStop] no val NDCG@10 gain for "
                  f"{args.patience} evals")
            break

    model.load_state_dict(best['state'])
    if best['nbr'] is not None:
        model.nbr = best['nbr'].to(args.device)
    r, n_, h_ = evaluate(model, data, args, split='test')
    print(f"\n[Best] epoch {best['epoch']}  (val NDCG@10 {best['ndcg']:.4f})")
    print_evaluation('Test ', r, n_, h_)
    return model

def get_args():
    p = argparse.ArgumentParser(description='SPARC (PyTorch reproduction)')
    p.add_argument('--dataset', default='tmall')
    p.add_argument('--data_dir', default=None)
    p.add_argument('--target', default=None,
                   help='target behavior label (default per dataset)')
    p.add_argument('--graph_mode', default='all', choices=['all', 'target'])
    p.add_argument('--d', type=int, default=32)
    p.add_argument('--n_layers', type=int, default=3)
    p.add_argument('--K', type=int, default=8)
    p.add_argument('--L', type=int, default=20)
    p.add_argument('--Ks', type=int, default=10)
    p.add_argument('--E', type=int, default=4)
    p.add_argument('--Tr', type=int, default=10)
    p.add_argument('--M', type=int, default=32)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--lambda_bal', type=float, default=0.01)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--eval_every', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval_block', type=int, default=512)
    p.add_argument('--no_faiss', action='store_true')
    return p.parse_args()

if __name__ == '__main__':
    cli = get_args()
    settings = Settings(
        dataset=cli.dataset, data_dir=cli.data_dir,
        target_behavior=cli.target, graph_mode=cli.graph_mode,
        d=cli.d, n_layers=cli.n_layers, K=cli.K, L=cli.L, Ks=cli.Ks,
        E=cli.E, Tr=cli.Tr, M=cli.M, lr=cli.lr,
        batch_size=cli.batch_size, weight_decay=cli.weight_decay,
        lambda_bal=cli.lambda_bal, dropout=cli.dropout,
        epochs=cli.epochs, patience=cli.patience,
        eval_every=cli.eval_every, seed=cli.seed,
        eval_block=cli.eval_block,
        use_faiss=(not cli.no_faiss))
    print(f"[SPARC] dataset={settings.dataset}  "
          f"target='{settings.target_behavior}'  "
          f"device={settings.device}  faiss={HAS_FAISS}")
    train(settings)
