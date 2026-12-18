import time, json, os, platform, threading
from contextlib import contextmanager
import psutil, cv2
from config import ROOT

_proc = psutil.Process(os.getpid())

def rss_mb(children=True):
    total = _proc.memory_info().rss
    if children:
        for c in _proc.children(recursive=True):
            try:
                total += c.memory_info().rss
            except psutil.Error:
                pass
    return total / 2**20

class StageTimer:
    def __init__(self):
        self.t, self.n = {}, {}
    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        yield
        self.t[name] = self.t.get(name, 0) + time.perf_counter() - t0
        self.n[name] = self.n.get(name, 0) + 1
    def summary(self):
        return {k: {'total_s': round(v, 3), 'mean_ms': round(1000 * v / self.n[k], 3)}
                for k, v in self.t.items()}

class PeakMem:
    def __enter__(self):
        self.peak = rss_mb()
        self._stop = False
        def loop():
            while not self._stop:
                self.peak = max(self.peak, rss_mb())
                time.sleep(0.1)
        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()
        return self
    def __exit__(self, *a):
        self._stop = True
        self._th.join()

def system_info():
    return {'cpu': platform.processor(),
            'cores_physical': psutil.cpu_count(logical=False),
            'cores_logical': psutil.cpu_count(),
            'ram_gb': round(psutil.virtual_memory().total / 2**30, 1),
            'os': platform.platform(), 'python': platform.python_version(),
            'opencv': cv2.__version__}

def save_run(name, metrics):
    out = ROOT / 'outputs' / 'benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    data = {'system': system_info(), **metrics}
    (out / (name + '.json')).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')