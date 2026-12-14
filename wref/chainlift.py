"""Lift consensus (query) coordinates to GRCh38 (target) via a bcftools consensus --chain file. numpy."""
import numpy as np


class Lift:
    def __init__(self, chain_path=None):
        self.blocks = {}   # qname -> (qstart array, tstart array, size array) 0-based
        if chain_path is None:
            return
        cur = None
        for line in open(chain_path):
            f = line.split()
            if not f:
                continue
            if f[0] == 'chain':
                tname, tstart, qname, qstart = f[2], int(f[5]), f[7], int(f[10])
                cur = [qname, tstart, qstart, [], [], []]
                self.blocks.setdefault(qname, cur)
                continue
            size = int(f[0])
            cur[3].append(cur[2]); cur[4].append(cur[1]); cur[5].append(size)
            if len(f) == 3:
                cur[1] += size + int(f[1]); cur[2] += size + int(f[2])
        for q, c in list(self.blocks.items()):
            self.blocks[q] = (np.array(c[3]), np.array(c[4]), np.array(c[5]))

    def lift(self, chrom, pos0):
        """pos0: array of 0-based query positions on chrom -> 0-based target positions (gaps -> nearest aligned base)."""
        pos0 = np.asarray(pos0, dtype=np.int64)
        if chrom not in self.blocks:
            return pos0.copy()
        qs, ts, sz = self.blocks[chrom]
        i = np.clip(np.searchsorted(qs, pos0, side='right') - 1, 0, len(qs) - 1)
        off = pos0 - qs[i]
        inblk = (off >= 0) & (off < sz[i])
        t = ts[i] + np.clip(off, 0, sz[i] - 1)
        # positions in an inserted gap after block i: nearer of block i end or block i+1 start
        nxt = np.minimum(i + 1, len(qs) - 1)
        d_end = pos0 - (qs[i] + sz[i] - 1); d_nxt = qs[nxt] - pos0
        use_nxt = (~inblk) & (d_nxt < d_end) & (nxt > i)
        t = np.where(use_nxt, ts[nxt], t)
        return t
