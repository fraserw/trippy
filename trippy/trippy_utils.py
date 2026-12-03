import os
import numpy as np
from skimage.util.shape import view_as_windows

def extent(r1,r2,n):
    lr1=np.log10(r1)
    lr2=np.log10(r2)

    return 10.0**(np.linspace(lr1,lr2,n))

def expand2d(a, repFact):
    """Rebin a 2d array to a large size.
    output will be xrepfact,xrepfact of the original
    Basic memory enhancements included to speed things up.
    """
    (A,B)=a.shape
    #both of the below methods take equal length of time to run regardless of array size
    #but much much faster for larger array sizes. Making code easier with the faster version
    #old version kept here.
    #if A*repFact<1000 and B*repFact<1000:
    #    return np.repeat(np.repeat(a,repFact,axis=0),repFact,axis=1)/(repFact*repFact)
    #else:
    #    out=np.zeros((A*repFact,B*repFact),dtype=a.dtype)
    #    for i in range(A):
    #        r=np.repeat(a[i],repFact)
    #        for j in range(repFact):
    #            out[i*repFact+j,:]=r
    #    return out/(float(repFact)*float(repFact))
    out = np.zeros((A * repFact, B * repFact), dtype=a.dtype)
    for i in range(A):
        r = np.repeat(a[i], repFact)
        for j in range(repFact):
            out[i * repFact + j, :] = r
    return out / (float(repFact) * float(repFact))

def downSample2d(arr,sf):
    isf2 = 1.0/(sf*sf)
    (A,B) = arr.shape
    windows = view_as_windows(arr, (sf,sf), step = sf)
    return windows.sum(3).sum(2)*isf2


def _moffatStampNumpy(dY, dX, alpha, beta, repFact):
    """numpy fallback for moffatStampDownSampled."""
    a2 = alpha*alpha
    t = 1. + (dY*dY/a2)[:, None] + (dX*dX/a2)[None, :]
    return downSample2d((beta-1)*(np.pi*a2)*t**(-beta), repFact)

try:
    #set the environment variable TRIPPY_DISABLE_NUMBA=1 to force the numpy fallbacks (e.g. for testing)
    if os.environ.get('TRIPPY_DISABLE_NUMBA', '').strip() not in ('', '0'):
        raise ImportError('numba disabled by TRIPPY_DISABLE_NUMBA')
    import numba

    @numba.njit(parallel=True, cache=True)
    def _moffatStampsNumba(dYs, dXs, alpha, beta, repFact):
        #batched version of _moffatStampNumba: one stamp per row of dYs/dXs. Same arithmetic per pixel.
        a2 = alpha*alpha
        ia2 = 1.0/a2
        C = (beta-1)*(np.pi*a2)
        n = dYs.shape[0]
        nY = dYs.shape[1]//repFact
        nX = dXs.shape[1]//repFact
        out = np.zeros((n, nY, nX))
        isf2 = 1.0/(repFact*repFact)
        for p in numba.prange(n*nY):
            w = p//nY
            I = p - w*nY
            for k in range(repFact):
                y2 = dYs[w, I*repFact+k]*dYs[w, I*repFact+k]*ia2
                for J in range(nX):
                    s = 0.0
                    for l in range(repFact):
                        x = dXs[w, J*repFact+l]
                        s += (1.0 + y2 + x*x*ia2)**(-beta)
                    out[w, I, J] += s
        return out*(C*isf2)

    @numba.njit(parallel=True, cache=True)
    def _moffatStampNumba(dY, dX, alpha, beta, repFact):
        a2 = alpha*alpha
        ia2 = 1.0/a2
        C = (beta-1)*(np.pi*a2)
        nY = dY.size//repFact
        nX = dX.size//repFact
        out = np.zeros((nY, nX))
        isf2 = 1.0/(repFact*repFact)
        for I in numba.prange(nY):
            for k in range(repFact):
                y2 = dY[I*repFact+k]*dY[I*repFact+k]*ia2
                for J in range(nX):
                    s = 0.0
                    for l in range(repFact):
                        x = dX[J*repFact+l]
                        s += (1.0 + y2 + x*x*ia2)**(-beta)
                    out[I, J] += s
        return out*(C*isf2)

    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


def overlapGroups(regions, width):
    """
    Group rectangular regions that overlap, directly or through other regions.

    regions: sequence whose items start with (row0, row1, col0, col1) (half-open), each at most
             width x width in size.
    Returns a list of groups, each a sorted list of indices into regions; groups are ordered by
    their first index. Uses a grid hash with cell size width, so it scales linearly with the
    number of regions.
    """
    n = len(regions)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cells = {}
    for i, r in enumerate(regions):
        cells.setdefault((r[0]//width, r[2]//width), []).append(i)

    for (cy, cx), members in cells.items():
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                others = cells.get((cy+dy, cx+dx))
                if not others:
                    continue
                for i in members:
                    ri = regions[i]
                    for j in others:
                        if j <= i:
                            continue
                        rj = regions[j]
                        if ri[0] < rj[1] and rj[0] < ri[1] and ri[2] < rj[3] and rj[2] < ri[3]:
                            pi, pj = find(i), find(j)
                            if pi != pj:
                                parent[max(pi, pj)] = min(pi, pj)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def moffatStampDownSampled(dY, dX, alpha, beta, repFact):
    """
    Moffat profile evaluated on the supersampled grid of offsets dY (rows) x dX (columns),
    then downsampled by repFact (block mean), i.e. identical to
        downSample2d(modelPSF.moffat(sqrt(dY[:,None]**2 + dX[None,:]**2)), repFact)
    but without building the full supersampled radius and profile arrays.
    Uses a parallel numba kernel when numba is installed, numpy otherwise.
    NOTE: the profile formula must match modelPSF.moffat().
    """
    dY = np.ascontiguousarray(dY, dtype=np.float64)
    dX = np.ascontiguousarray(dX, dtype=np.float64)
    if HAVE_NUMBA:
        return _moffatStampNumba(dY, dX, float(alpha), float(beta), int(repFact))
    return _moffatStampNumpy(dY, dX, alpha, beta, repFact)



"""
try:

    from numba import jit

    def downSample2dold(a, sampFact):
        (A, B) = a.shape
        o = np.zeros((int(A/sampFact),int(B/sampFact)),dtype='float64')
        return ds2d_func(a,o,A,B,sampFact)

    @jit(nopython=True)
    def ds2d_func(a,o,A,B,sampFact):
        isf2 = 1.0/(sampFact*sampFact)
        for i in range(0,A,sampFact):
            for j in range(0,B,sampFact):
                o[int(i/sampFact),int(j/sampFact)] = np.sum(a[i:i+sampFact,j:j+sampFact])
        return o*isf2


except:
    def downSample2d(a,sampFact):
        (A,B)=a.shape
        A = int(A/sampFact)
        B = int(B/sampFact)
        return np.array([np.sum(a[i:i+sampFact,j:j+sampFact]) for i in range(0,sampFact*A,sampFact) for j in range(0,sampFact*B,sampFact)]).reshape(A,B)/(sampFact*sampFact)

"""


class line:
    def __init__(self,p1,p2):
        if p2[0]!=p1[0]:
            self.m = (p2[1]-p1[1])/(p2[0]-p1[0])
        else:
            self.m = 0.0
        self.b = p2[1]-self.m*p2[0]
        self.xlim = np.array([min(p1[0],p2[0]),max(p1[0],p2[0])])
        self.ylim = np.array([min(p1[1],p2[1]),max(p1[1],p2[1])])

    def __call__(self,x):
        return self.m*x+self.b


def moffatStampsDownSampled(dYs, dXs, alpha, beta, repFact):
    """
    Batched moffatStampDownSampled: dYs and dXs are 2D arrays with one set of supersampled row/column
    offsets per source. Returns an array of shape (n, len(dY)/repFact, len(dX)/repFact) whose entries are
    identical to calling moffatStampDownSampled for each source. Uses one parallel numba call when numba is
    available, and a loop over sources with the numpy version otherwise.
    """
    dYs = np.ascontiguousarray(dYs, dtype=np.float64)
    dXs = np.ascontiguousarray(dXs, dtype=np.float64)
    if HAVE_NUMBA:
        return _moffatStampsNumba(dYs, dXs, float(alpha), float(beta), int(repFact))
    return np.array([_moffatStampNumpy(dYs[i], dXs[i], alpha, beta, repFact) for i in range(len(dYs))])
