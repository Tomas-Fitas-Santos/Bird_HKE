"""Bounded local cache of immutable source images; no annotations or augmentation."""
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

logger = logging.getLogger(__name__)
FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION


def _digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic(path, write):
    fd, tmp = tempfile.mkstemp(prefix='.cache-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            write(handle)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class ImageCache:
    def __init__(self, mode, mapping):
        self.mode = mode
        self.mapping = mapping

    def read(self, source):
        cached = self.mapping.get(str(source))
        if cached is None:
            return cv2.imread(str(source), FLAGS)
        if self.mode == 'jpeg':
            value = cv2.imread(cached, FLAGS)
            if value is None:
                raise ValueError(f'Corrupt cached image: {cached}')
            return value
        return np.load(cached, allow_pickle=False)


def prepare_image_cache(cfg, datasets):
    """Prepare a shared, read-only mapping before worker creation.

    Lock preparation across jobs, use source stat fingerprints and validate
    cached content at startup. Budget exhaustion falls back to original reads;
    no source file or annotation is ever modified or evicted. Linux/WSL only.
    """
    import fcntl

    if any(ds.data_format == 'zip' for ds in datasets):
        raise ValueError('Image cache currently supports ordinary image files, not zip datasets')
    root = Path(cfg.ROOT).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    objects = root / 'objects'
    objects.mkdir(exist_ok=True)
    budget = int(cfg.MAX_GB * 1024 ** 3)
    mapping = {}
    paths = list(dict.fromkeys(str(rec['image']) for ds in datasets for rec in ds.db))
    built = reused = skipped = 0
    with open(root / '.prepare.lock', 'a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = sum(p.stat().st_size for p in objects.iterdir() if p.is_file())
        for source in paths:
            src = Path(source).resolve(strict=True)
            st = src.stat()
            identity = json.dumps([str(src), st.st_size, st.st_mtime_ns, st.st_ctime_ns,
                                   cfg.MODE, FLAGS, cv2.__version__], separators=(',', ':'))
            key = hashlib.sha256(identity.encode()).hexdigest()
            dest = objects / (key + ('.jpg' if cfg.MODE == 'jpeg' else '.npy'))
            sidecar = objects / (key + '.json')
            if dest.exists() and sidecar.exists():
                try:
                    record = json.loads(sidecar.read_text())
                    if (record['identity'] == identity and record['size'] == dest.stat().st_size
                            and (not cfg.VERIFY_INTEGRITY or record['sha256'] == _digest(dest))):
                        mapping[source] = str(dest)
                        reused += 1
                        continue
                except (OSError, ValueError, KeyError):
                    pass
                # Do not replace/remove objects in use by another job.
                skipped += 1
                logger.warning('Invalid cache object, reading source instead: %s', dest)
                continue
            if dest.exists() or sidecar.exists():
                skipped += 1
                continue
            if used >= budget:
                skipped += 1
                continue
            if cfg.MODE == 'jpeg':
                payload = src.read_bytes()
                if len(payload) != st.st_size:
                    raise RuntimeError(f'Source changed while caching: {src}')
                size = len(payload)
                def write(handle):
                    handle.write(payload)
            else:
                image = cv2.imread(str(src), FLAGS)
                if image is None:
                    raise ValueError(f'Cannot decode {src}')
                size = image.nbytes + 256
                def write(handle):
                    np.save(handle, image, allow_pickle=False)
            if used + size + 4096 > budget or shutil.disk_usage(root).free < size + 512 * 1024**2:
                skipped += 1
                continue
            now = src.stat()
            if (now.st_size, now.st_mtime_ns, now.st_ctime_ns) != (st.st_size, st.st_mtime_ns, st.st_ctime_ns):
                raise RuntimeError(f'Source changed while caching: {src}')
            _atomic(dest, write)
            try:
                digest = _digest(dest)
                if cfg.MODE == 'jpeg':
                    if digest != hashlib.sha256(payload).hexdigest():
                        raise IOError(f'JPEG cache integrity check failed: {src}')
                elif not np.array_equal(image, np.load(dest, allow_pickle=False)):
                    raise IOError(f'Decoded cache integrity check failed: {src}')
                record = {'identity': identity, 'size': dest.stat().st_size, 'sha256': digest}
                _atomic(sidecar, lambda handle: handle.write(json.dumps(record).encode()))
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
            used += dest.stat().st_size + sidecar.stat().st_size
            mapping[source] = str(dest)
            built += 1
            if built % 1000 == 0:
                logger.info('Cache: %d built, %d reused, %d/%d available', built, reused, len(mapping), len(paths))
    return ImageCache(cfg.MODE, mapping), {
        'mode': cfg.MODE, 'root': str(root), 'unique_images': len(paths),
        'cached': len(mapping), 'built': built, 'reused': reused,
        'source_fallback': skipped, 'cache_bytes': used, 'budget_bytes': budget,
    }
