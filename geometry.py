"""Coordinate and metric diagnostics. H. Hamam, MIT, version 1.0.0."""
import numpy as np


def grid(x):
    """One empirical entropy per (batch, sample, coordinate) slice; natural logs."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        return grid(x[None, ...])[0]
    b, n, k = x.shape
    if not (1 <= k <= 16 and n > 1 and np.isfinite(x).all()):
        raise ValueError("Use finite samples with at least two rows and 1–16 columns.")
    lo, hi = x.min(1), x.max(1)
    # For a constant column a common bit has no effect.
    z = (x >= ((lo + hi) / 2)[:, None, :])
    codes = z.astype(np.int32) @ (1 << np.arange(k, dtype=np.int32))
    counts = np.bincount((codes + (np.arange(b) << k)[:, None]).ravel(),
                         minlength=b << k).reshape(b, -1)
    return np.log(n) - (counts * np.log(np.maximum(counts, 1))).sum(1) / n


def metrics(x, bits=10):
    """Maximum, RMS, and negative log expected random-hyperplane collision."""
    y = np.asarray(x, dtype=np.float64)
    y = y - y.mean(axis=0)
    r = np.linalg.norm(y, axis=1)
    if np.any(r == 0):
        raise ValueError("Angular score requires no row equal to the centroid.")
    u = y / r[:, None]
    total = 0.
    for i in range(0, len(u), 256):
        a = np.clip(u[i:i+256] @ u.T, -1., 1.)
        a[np.arange(len(a)), i + np.arange(len(a))] = 1.
        total += ((1 - np.arccos(a) / np.pi)**bits).sum()
    return np.array([r.max(), np.sqrt(np.mean(r*r)), -np.log(total / len(u)**2)])


def witness(n=1000, scale=.9537, sharp=False):
    """The browser construction, with one cyclic background coordinate per row."""
    if not 8 <= n <= 1024 or not scale > 0:
        raise ValueError("Use 8 to 1024 rows and positive scale")
    i = np.arange(n)
    u = np.repeat(np.where(i == 0 if sharp else i % 2 == 1, 1., -1.)[:,None], 10, 1)
    v = 2*((i[:,None] >> (np.arange(10) % (10 if sharp else 3))) & 1)-1.
    w = np.zeros((n,748))
    w[i,i%748] = 1+i/n
    return scale*np.c_[u,v,w], np.c_[v,u,w]


def selftest():
    for sharp in [False, True]:
        a,b = witness(sharp=sharp)
        p = np.r_[10:20,0:10,20:768]
        assert np.allclose(a[:,p],.9537*b)
        h = np.array([grid(z[:,:10]) for z in [a,b]])
        target = [-.999*np.log(.999)-.001*np.log(.001),np.log(1000)] if sharp else np.log([2,8])
        np.testing.assert_allclose(h,target,atol=1e-12)
        np.testing.assert_allclose([grid(z[:,p[:10]]) for z in [a,b]],h[::-1],atol=1e-12)
        m,l = metrics(a),metrics(b)
        np.testing.assert_allclose(m/l,[.9537,.9537,1],atol=1e-11,rtol=0)
        print('sharp' if sharp else 'balanced',h, 'invariants A, B',m,l)
    rng = np.random.default_rng(152)
    x = rng.normal(size=(8,1000,10))
    for sample, h in zip(x,grid(x)):
        z = np.clip(np.floor(2*(sample-sample.min(0))/np.ptp(sample,axis=0)),0,1)
        freq = np.unique(z, axis=0, return_counts=True)[1]/len(z)
        np.testing.assert_allclose(h,-freq@np.log(freq),atol=1e-12)
    q,r=np.linalg.qr(rng.normal(size=(10,10)))
    np.testing.assert_allclose(metrics(x[0]),metrics(x[0]@q+2),atol=1e-12)
    print("All geometry checks passed.")


if __name__ == '__main__':
    selftest()
