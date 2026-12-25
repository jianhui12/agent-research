"""Exact dynamic choice indices for risk-neutral DAV. No rounded bound keys."""
from math import inf


class Winners:
    """Fixed leaves. Each internal node stores the minimum of its children."""

    def __init__(self, keys):
        self.size = 1 << max(0,(len(keys)-1).bit_length())
        self.tree = [(inf,)]*(2*self.size)
        self.tree[self.size:self.size+len(keys)] = keys
        for i in range(self.size-1,0,-1):
            self.tree[i] = min(self.tree[2*i],self.tree[2*i+1])

    @property
    def top(self):
        return self.tree[1]

    def set(self, i, value):
        k = self.size+i
        self.tree[k] = value
        while k > 1:
            k //= 2
            new = min(self.tree[2*k],self.tree[2*k+1])
            if self.tree[k] == new:
                break
            self.tree[k] = new

    def minimum(self, i, j):
        i, j = i+self.size, j+self.size
        result = (inf,)
        while i < j:
            if i & 1:
                result = min(result,self.tree[i])
                i += 1
            if j & 1:
                j -= 1
                result = min(result,self.tree[j])
            i //= 2
            j //= 2
        return result


class Endpoints:
    """Static descending endpoint order, dynamic deletion; retain rounding ties."""

    def __init__(self, data, axis):
        self.ids = sorted(data, key=lambda u: -data[u][axis])
        self.pos = {u:i for i,u in enumerate(self.ids)}
        self.values = [data[u][axis] for u in self.ids]
        self.first = Winners([(i,) for i in range(len(data))])
        self.secondary = Winners([(data[u][2],u) for u in self.ids])
        self.fixed = 0.  # STOP, then the best already priced endpoint

    def delete(self, u, point):
        j = self.pos[u]
        self.first.set(j,(inf,))
        self.secondary.set(j,(inf,))
        self.fixed = max(self.fixed,point)

    def score(self, partner, fee):
        # For every unknown source except the largest unknown partner,
        # the same constant is added. Evaluate the exceptional row separately.
        n = len(self.ids)
        b = partner.first.top[0]
        other = partner.first.minimum(b+1,n)[0]
        except_id = partner.ids[b]
        j = self.pos[except_id]
        rest = max(partner.fixed,partner.values[other] if other<n else -inf)
        special = (-(self.values[j]+rest-fee),*self.secondary.minimum(j,j+1))
        top = self.first.top[0]
        if top==j:
            top = self.first.minimum(j+1,n)[0]
        if top>=n:
            return special
        add = max(partner.fixed,partner.values[b])
        best = self.values[top]+add-fee
        # Binary search the *rounded sum*, not the endpoint alone.
        lo,hi = top+1,n
        while lo<hi:
            mid = (lo+hi)//2
            if self.values[mid]+add-fee >= best:
                lo = mid+1
            else:
                hi = mid
        tie = min(self.secondary.minimum(0,min(j,lo)),self.secondary.minimum(j+1,lo))
        return min(special,(-best,*tie))


class ResidualIndex:
    """Maintain a probe's exact next (-cap,-width,id) with distinct partners."""

    def __init__(self, probe, *, cutoff=16):
        self.fee = probe.fee
        self.data = {u:(h,d-l,l-h) for u,(d,l,h) in probe.rows.items() if u is not None}
        self.axes = [Endpoints(self.data,k) for k in (0,1)] if len(self.data)>cutoff else []
        self.fixed = (0.,0.)
        # envelope() originally computes (hi+d)-lo, before the first update.
        self.key = min(((-probe.possible[u],v[2],u) for u,v in self.data.items()),
                       default=(inf,))

    def delete(self, u, x, y):
        del self.data[u]
        self.fixed = max(self.fixed[0],x), max(self.fixed[1],y)
        for tree, point in zip(self.axes,(x,y)):
            tree.delete(u,point)
        if not self.data:
            self.key = (inf,)
        elif self.axes:
            a,b = self.axes
            self.key = min(a.score(b,self.fee),b.score(a,self.fee))
        else:
            self.key = self._small()

    def _small(self):
        # A bounded scan is cheaper for the small DAV graphs.
        f,p = self.fixed
        f2=p2=-inf
        fi=pi=None
        for u,(x,y,_) in self.data.items():
            if x>f:
                f2,f,fi=f,x,u
            elif x>f2:
                f2=x
            if y>p:
                p2,p,pi=p,y,u
            elif y>p2:
                p2=y
        best=(inf,)
        for u,(x,y,width) in self.data.items():
            cap = max(x+(p2 if pi==u else p),y+(f2 if fi==u else f))-self.fee
            best=min(best,(-cap,width,u))
        return best
