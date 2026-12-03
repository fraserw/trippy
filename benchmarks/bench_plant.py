#!/usr/bin/env python
"""
Benchmark trippy.psf.modelPSF.plant using the PSF from the unit tests
(trippy/tests/test_psf.fits) and the unit-test image (trippy/tests/test_image.fits).

Usage (from the repo root, with the environment active):
    python benchmarks/bench_plant.py                 # run, print table, save JSON + reference outputs
    python benchmarks/bench_plant.py --label after_numba_v1
    python benchmarks/bench_plant.py --check benchmarks/results/<file>.npz   # also compare outputs to a reference

Timings are wall-clock seconds for a single plant() call (min / median over repeats).
The image copy that plant() modifies in place is made outside the timed region.
Noise is disabled (addNoise=False) so outputs are deterministic and comparable between versions.
"""
from __future__ import print_function, division

import argparse, json, os, platform, subprocess, sys, time, datetime
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from trippy import psf  # noqa: E402

TESTS = os.path.join(ROOT, 'trippy', 'tests')
RESULTS = os.path.join(HERE, 'results')

# TSF settings taken from trippy/tests/test.py
EXPTIME = 360.0
PIXSCALE = 0.185
RATES = [0.4, 1.0, 2.5]
ANGLES = [37.0, 0.0, -58.7]


def git_info():
    def run(*a):
        try:
            return subprocess.check_output(['git'] + list(a), cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return 'unknown'
    return {'commit': run('rev-parse', '--short', 'HEAD'),
            'branch': run('rev-parse', '--abbrev-ref', 'HEAD'),
            'dirty': bool(run('status', '--porcelain', '--untracked-files=no'))}


def cpu_name():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'unknown'


def positions(n, shape, margin, seed):
    rng = np.random.default_rng(seed)
    A, B = shape
    x = rng.uniform(margin, B - margin, n)
    y = rng.uniform(margin, A - margin, n)
    amp = rng.uniform(5e3, 5e4, n)
    return x, y, amp


def build_cases(image):
    full = image
    cut = np.ascontiguousarray(image[1000:1200, 500:700])
    x1, y1, a1 = positions(1, full.shape, 100, 1)
    x100, y100, a100 = positions(100, full.shape, 100, 2)
    xc, yc, ac = np.array([100.37]), np.array([99.81]), np.array([2.0e4])
    return [
        # name, image, x, y, amp, useLinePSF, tsf_index, repeats
        ('psf_1src_full',      full, x1,   y1,   a1,   False, None, 15),
        ('tsf_1src_full_r2.5', full, x1,   y1,   a1,   True,  2,    15),
        ('psf_1src_cutout200', cut,  xc,   yc,   ac,   False, None, 50),
        ('tsf_1src_cutout200', cut,  xc,   yc,   ac,   True,  1,    50),
        ('psf_100src_full',    full, x100, y100, a100, False, None, 5),
        ('tsf_100src_full_r1', full, x100, y100, a100, True,  1,    5),
    ]


def stamps(model, x, y, half=30, nmax=3):
    out = []
    A, B = model.shape
    for xi, yi in list(zip(x, y))[:nmax]:
        xi, yi = int(xi), int(yi)
        s = model[max(0, yi - half):min(A, yi + half + 1), max(0, xi - half):min(B, xi + half + 1)]
        out.append(np.array(s, dtype=np.float64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', default='baseline')
    ap.add_argument('--check', default=None, help='reference .npz to compare outputs against')
    ap.add_argument('--repeat-scale', type=float, default=1.0)
    ap.add_argument('--only', default=None, help='comma-separated case names')
    args = ap.parse_args()

    image = fits.getdata(os.path.join(TESTS, 'test_image.fits'))
    print('image', image.shape, image.dtype)

    t0 = time.perf_counter()
    P = psf.modelPSF(restore=os.path.join(TESTS, 'test_psf.fits'))
    t_restore = time.perf_counter() - t0

    # build the three test TSFs once; keep copies of longPSF so cases can switch between them
    longPSFs, t_line = {}, {}
    for i, (r, a) in enumerate(zip(RATES, ANGLES)):
        t0 = time.perf_counter()
        P.line(r, a, EXPTIME / 3600., pixScale=PIXSCALE, useLookupTable=True, verbose=False)
        t_line[i] = time.perf_counter() - t0
        longPSFs[i] = (np.copy(P.longPSF), np.copy(P.longpsf))

    ref = dict(np.load(args.check)) if args.check else None
    cases = build_cases(image)
    if args.only:
        keep = set(args.only.split(','))
        cases = [c for c in cases if c[0] in keep]

    results, arrays = [], {}
    for name, img, x, y, amp, useLine, ti, nrep in cases:
        if ti is not None:
            P.longPSF, P.longpsf = (np.copy(longPSFs[ti][0]), np.copy(longPSFs[ti][1]))
        nrep = max(2, int(round(nrep * args.repeat_scale)))
        # warm-up (also produces the reference model)
        model = P.plant(x, y, amp, np.zeros_like(img), useLinePSF=useLine, addNoise=False, returnModel=True)
        times = []
        for _ in range(nrep):
            data = np.copy(img)
            t0 = time.perf_counter()
            P.plant(x, y, amp, data, useLinePSF=useLine, addNoise=False)
            times.append(time.perf_counter() - t0)
        times = np.array(times)
        res = {'case': name, 'image_shape': list(img.shape), 'n_sources': int(len(x)),
               'useLinePSF': useLine, 'tsf_rate': RATES[ti] if ti is not None else None,
               'repeats': nrep, 'min_s': float(times.min()), 'median_s': float(np.median(times)),
               'mean_s': float(times.mean()), 'std_s': float(times.std()),
               'per_source_median_s': float(np.median(times) / len(x)),
               'model_sum': float(np.sum(model, dtype=np.float64)), 'model_max': float(np.max(model))}
        for k, s in enumerate(stamps(model, x, y)):
            arrays['%s__stamp%d' % (name, k)] = s
        arrays['%s__sum' % name] = np.array(res['model_sum'])
        if ref is not None:
            d = [np.max(np.abs(arrays[k] - ref[k])) for k in arrays if k.startswith(name + '__stamp') and k in ref]
            res['max_abs_diff_vs_ref'] = float(max(d)) if d else None
            if '%s__sum' % name in ref:
                res['rel_sum_diff_vs_ref'] = float(abs(res['model_sum'] - ref['%s__sum' % name]) / abs(ref['%s__sum' % name]))
        results.append(res)
        extra = ''
        if 'max_abs_diff_vs_ref' in res:
            extra = '  maxdiff=%.3g relsum=%.3g' % (res['max_abs_diff_vs_ref'], res.get('rel_sum_diff_vs_ref', np.nan))
        print('%-22s n=%3d  min %8.4f s  median %8.4f s  per-src %8.5f s%s' %
              (name, len(x), res['min_s'], res['median_s'], res['per_source_median_s'], extra))
        sys.stdout.flush()

    import numba, scipy, astropy
    meta = {'label': args.label,
            'date': datetime.datetime.now().isoformat(timespec='seconds'),
            'git': git_info(),
            'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'astropy': astropy.__version__, 'numba': numba.__version__,
            'platform': platform.platform(), 'cpu': cpu_name(), 'n_cpus': os.cpu_count(),
            'psf_file': 'trippy/tests/test_psf.fits', 'image_file': 'trippy/tests/test_image.fits',
            'repFact': int(P.repFact), 'boxSize': int(P.boxSize),
            'setup_times_s': {'restore_psf': t_restore,
                              **{'line_rate%g' % RATES[i]: t for i, t in t_line.items()}},
            'notes': 'addNoise=False (addNoise=True currently fails: scipy.randn no longer exists).'}

    os.makedirs(RESULTS, exist_ok=True)
    stem = 'plant_%s_%s' % (args.label, meta['git']['commit'])
    with open(os.path.join(RESULTS, stem + '.json'), 'w') as f:
        json.dump({'meta': meta, 'results': results}, f, indent=2)
    np.savez_compressed(os.path.join(RESULTS, stem + '.npz'), **arrays)
    print('saved', os.path.relpath(os.path.join(RESULTS, stem + '.json'), ROOT),
          'and', stem + '.npz')


if __name__ == '__main__':
    main()
