from dataclasses import dataclass
import numpy as np

@dataclass
class Instance:
    seed: int
    zones: np.ndarray
    sites: np.ndarray
    demand: np.ndarray
    capacity: np.ndarray
    fixed: np.ndarray
    latency: np.ndarray
    cost: np.ndarray
    allowed: np.ndarray
    penalty: float
    max_latency: float

    @property
    def n(self): return len(self.sites)
    @property
    def m(self): return len(self.zones)
    @property
    def s(self): return len(self.demand)

    def describe(self):
        return {
            "seed": self.seed, "zones": self.m, "candidate_sites": self.n,
            "scenarios": self.s, "mean_demand": round(float(self.demand.sum(axis=1).mean()), 3),
            "total_capacity": round(float(self.capacity.sum()), 3),
            "latency_limit_ms": self.max_latency,
            "eligible_link_share": round(float(self.allowed.mean()), 3),
            "workload_model": "synthetic; scenario demand plus local hotspot",
        }

def generate(seed: int, n: int = 10, m: int = 18, s: int = 6) -> Instance:
    if min(n, m, s) < 2:
        raise ValueError("n, m and s must each be at least 2")
    rng = np.random.default_rng(seed)
    zones = rng.uniform(0, 1, (m, 2))
    sites = rng.uniform(0, 1, (n, 2))
    d = np.linalg.norm(zones[:, None, :] - sites[None, :, :], axis=-1)
    # A modeled round-trip propagation/processing latency, not device measurements.
    latency = 3 + 23*d + rng.uniform(0, 1.8, (m,n))
    max_latency = 18.0
    allowed = latency <= max_latency
    base = rng.uniform(3, 12, m)
    demand = []
    for _ in range(s):
        hotspot = rng.uniform(0, 1, 2)
        intensity = rng.uniform(0.25, 0.95)
        hot = np.exp(-np.sum((zones - hotspot)**2,axis=1)/0.10)
        demand.append(np.maximum(0.4, base*rng.lognormal(0,0.24,m)*rng.uniform(.75, 1.3)*(1+intensity*hot)))
    demand = np.array(demand)
    capacity = rng.uniform(.7,1.3,n) * (demand.sum(axis=1).mean()/n)*1.65
    fixed = 0.8*capacity + rng.uniform(4, 15, n)
    cost = 0.12*latency + rng.uniform(.02,.18,n)[None,:]
    return Instance(seed,zones,sites,demand,capacity,fixed,latency,cost,allowed,5.0,max_latency)
