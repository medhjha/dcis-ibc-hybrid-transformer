import pywt
import numpy as np
import torch
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC


class WaveletProcessor:
    """
    Haar wavelet decomposition + binary PSO feature selection for methylation data.
    Call fit() once on training data, then transform() for all subsequent data.

    Level-3 decomposition reduces 450K CpG sites to ~56K approximation coefficients.
    PSO then selects the most discriminative subset using SVC cross-validation fitness.
    """

    def __init__(self, wavelet_type='haar', level=3, n_particles=50, n_iters=100, cv_folds=3):
        self.wavelet_type  = wavelet_type
        self.level         = level
        self.n_particles   = n_particles
        self.n_iters       = n_iters
        self.cv_folds      = cv_folds
        self.selected_mask = None
        self._fitted       = False

    def _decompose(self, x):
        coeffs = pywt.wavedec(x, self.wavelet_type, level=self.level)
        return coeffs[0]   # level-3 approximation only

    def _decompose_batch(self, X):
        return np.vstack([self._decompose(X[i]) for i in range(X.shape[0])])

    def fit(self, X, y):
        print(f"HWT: {X.shape[0]} samples x {X.shape[1]} CpGs")
        X_wav = self._decompose_batch(X)
        print(f"after decomposition: {X_wav.shape[1]} coefficients")

        print(f"PSO: {self.n_particles} particles, {self.n_iters} iters")
        self.selected_mask   = self._pso(X_wav, y)
        self._n_wav_features = X_wav.shape[1]
        self._fitted         = True
        print(f"selected features: {self.selected_mask.sum()}")

    def transform(self, X):
        if not self._fitted:
            raise RuntimeError("call fit() before transform()")

        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.array(X)

        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)

        X_wav      = self._decompose_batch(X)
        X_selected = X_wav[:, self.selected_mask]

        if single:
            X_selected = X_selected.squeeze(0)

        return torch.tensor(X_selected, dtype=torch.float32)

    def _pso(self, X, y):
        try:
            import pyswarms as ps
            return self._pso_pyswarms(X, y, ps)
        except ImportError:
            print("pyswarms not found — using variance-based fallback")
            return self._variance_fallback(X)

    def _pso_pyswarms(self, X, y, ps):
        n_features = X.shape[1]

        def fitness(particles):
            scores = []
            for p in particles:
                sel = p > 0.5
                if sel.sum() == 0:
                    scores.append(0.0)
                    continue
                score = cross_val_score(
                    SVC(kernel='linear', max_iter=500),
                    X[:, sel], y, cv=self.cv_folds
                ).mean()
                scores.append(score)
            return -np.array(scores)

        options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
        try:
            opt = ps.discrete.binary.BinaryPSO(self.n_particles, n_features, options=options)
        except AttributeError:
            opt = ps.discrete.BinaryPSO(self.n_particles, n_features, options=options)

        _, best = opt.optimize(fitness, iters=self.n_iters, verbose=False)
        return best > 0.5

    def _variance_fallback(self, X, keep_ratio=0.125):
        n_keep = max(1, int(X.shape[1] * keep_ratio))
        top    = np.argsort(X.var(axis=0))[::-1][:n_keep]
        mask   = np.zeros(X.shape[1], dtype=bool)
        mask[top] = True
        return mask

    def save(self, path):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'selected_mask':  self.selected_mask,
                'n_wav_features': getattr(self, '_n_wav_features', None),
                'wavelet_type':   self.wavelet_type,
                'level':          self.level,
                'fitted':         self._fitted
            }, f)

    def load(self, path):
        import pickle
        with open(path, 'rb') as f:
            s = pickle.load(f)
        self.selected_mask   = s['selected_mask']
        self._n_wav_features = s['n_wav_features']
        self.wavelet_type    = s['wavelet_type']
        self.level           = s['level']
        self._fitted         = s['fitted']
