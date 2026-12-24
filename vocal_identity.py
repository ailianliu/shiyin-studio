"""Conservative same-phrase timbre checks. No reference or embedding is written."""
import re

import numpy as np
from scipy import ndimage

from library import VOICES
import similarity


def _phrases(f0, energy):
    # Prefer a rest between 5 and 9 seconds. In long legato passages take
    # the quietest join and crossfade only that boundary if rolling back.
    voice = ndimage.uniform_filter1d((f0>0).astype(float), 25)
    cost = voice + ndimage.uniform_filter1d(energy, 5) / max(energy.max(), 1.e-9)
    a = 0
    while len(f0)-a > 1100:
        b = a+500+int(np.argmin(cost[a+500:a+900]))
        yield a,b
        a = b
    yield a,len(f0)


def _drifted(before, after, reference):
    # These are conservative rejection heuristics, not identity probabilities.
    if similarity.score(before,after)<.95:
        return True
    return (reference is not None and
            similarity.score(reference,before)-similarity.score(reference,after)>.035)


class TimbreGuard:
    def __init__(self, origin):
        key = origin.get('voice','')
        self.available = bool(re.fullmatch('[a-f0-9]{32}',key)) and similarity.MODEL_PATH.is_file()
        self.reference = None
        self.checked = 0
        self.protected = 0
        if self.available:
            reference = VOICES/key/'reference.wav'
            if reference.is_file():
                try:
                    self.reference = similarity.embedding(reference)
                except (ValueError, RuntimeError, OSError):
                    # The same-take check is also usable for older voice banks.
                    pass

    def check(self, dry, candidate, rate, f0):
        """Restore the dry signal in-place for rejected phrases, before gain riding."""
        rejected = np.zeros(len(f0),bool)
        if not self.available or not np.any(f0>0) or np.array_equal(dry,candidate):
            return rejected
        hop = rate//100
        raw = dry.reshape(-1,hop)
        edited = candidate.reshape(-1,hop)
        energy = np.mean(raw**2,axis=1)
        active = (f0>0) & (energy>1.e-8)
        context = ndimage.maximum_filter1d(active,21,mode='constant')
        for a,b in _phrases(f0,energy):
            count = int(active[a:b].sum())
            if count<100 or np.array_equal(raw[a:b],edited[a:b]):
                continue
            keep = context[a:b]
            try:
                before,after = (similarity.embedding_samples(part[a:b][keep].ravel(),rate)
                                for part in (raw,edited))
            except (ValueError, RuntimeError, OSError):
                # A missing or damaged verifier must not disable classic covers.
                self.available = False
                break
            self.checked += count
            if _drifted(before,after,self.reference):
                rejected[a:b] = True
                self.protected += count
        if rejected.any():
            # Keep 20 ms transitions. The interior is the exact dry signal,
            # avoiding phase cancellation from parallel pitch-shifted voices.
            blend = np.repeat(rejected,hop).astype('float32')
            blend = ndimage.uniform_filter1d(blend,2*hop+1,mode='nearest')
            candidate[:] = candidate*(1-blend)+dry*blend
        return rejected
