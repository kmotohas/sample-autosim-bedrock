"""Training-only transforms for persistence, analog continuation and POD/ridge AR."""
import numpy as np

from data import FIELDS, H, conditions, frames


def scale(values):
    return np.where(values > 1e-10, values, 1.)


class Persistence:
    def predict(self, history, mask, scalars, dt):
        return np.broadcast_to(history[-1, ..., :2], (H, *mask.shape, 2))


class Training:
    def __init__(self, data):
        self.data = data
        scalars = conditions(data)
        self.scalar_mean = scalars.mean(axis=0)
        self.scalar_scale = scale(scalars.std(axis=0))
        self.scalars = (scalars - self.scalar_mean) / self.scalar_scale
        totals = np.zeros(3)
        squares = np.zeros(3)
        count = 0
        for index, mask in enumerate(data['solid_mask']):
            fluid = mask == 0
            for channel, key in enumerate(FIELDS):
                vals = data[key][index][:, fluid]
                totals[channel] += vals.sum(dtype=float)
                squares[channel] += np.einsum('ij,ij->', vals, vals, dtype=float)
            count += vals.size
        self.field_mean = totals / count
        self.field_scale = scale(np.sqrt(np.maximum(0, squares / count - self.field_mean**2)))


class Analog(Training):
    def predict(self, history, mask, scalars, dt):
        """Exhaustive valid 4-frame matches on jointly fluid cells; tie = first match."""
        best = np.inf
        selected = None
        params = (scalars - self.scalar_mean) / self.scalar_scale
        for index, other in enumerate(self.scalars):
            fluid = (~mask) & (self.data['solid_mask'][index] == 0)
            if not fluid.any():
                continue
            count = self.data['velocity_x'].shape[1] - H - 3
            errors = np.zeros(count) + np.mean((params - other)**2)
            for channel, key in enumerate(FIELDS):
                series = self.data[key][index, :count+3][:, fluid].astype(float)
                for lag in range(4):
                    residual = series[lag:lag+count] - history[lag, ..., channel][fluid]
                    errors += np.einsum('ij,ij->i', residual, residual) / (12 * fluid.sum() * self.field_scale[channel]**2)
            start = int(np.argmin(errors))
            if errors[start] < best:
                best, selected = errors[start], (index, start)
        if selected is None:
            raise ValueError('No training segment shares fluid cells with input')
        index, start = selected
        pred = frames(self.data, index, slice(start+4, start+4+H), FIELDS[:2])
        pred[:, mask] = 0
        return pred


class PodBasis(Training):
    """Randomized POD of standardized centered snapshots, streamed by trajectory."""
    def __init__(self, data, max_rank, seed):
        super().__init__(data)
        shape = data['solid_mask'].shape[1:]
        dim = int(np.prod(shape)) * 3
        self.mean = np.zeros(dim)
        size = data['velocity_x'].shape[0] * data['velocity_x'].shape[1]
        for _, seq in self.sequences():
            self.mean += seq.sum(axis=0) / size
        rng = np.random.default_rng(seed)
        sketch = rng.standard_normal((dim, min(max_rank+8, dim, size)))
        basis = np.zeros_like(sketch)
        for _, seq in self.sequences():
            seq -= self.mean
            basis += seq.T @ (seq @ sketch)
        basis, _ = np.linalg.qr(basis, mode='reduced')
        reduced = np.stack([(seq - self.mean) @ basis for _, seq in self.sequences()])
        _, _, right = np.linalg.svd(reduced.reshape(-1, reduced.shape[-1]), full_matrices=False)
        self.basis = basis @ right[:max_rank].T
        self.codes = reduced @ right[:max_rank].T

    def normalize(self, array, mask):
        normalized = (array - self.field_mean) / self.field_scale
        normalized[:, mask] = 0
        return normalized.reshape(len(array), -1)

    def sequences(self):
        for index, mask in enumerate(self.data['solid_mask']):
            yield index, self.normalize(frames(self.data, index, slice(None)), mask.astype(bool))


class PodAR:
    def __init__(self, pod, rank, alpha):
        self.pod = pod
        self.basis = pod.basis[:, :rank]
        design, targets = [], []
        for codes, scalars in zip(pod.codes[..., :rank], pod.scalars):
            delay = np.concatenate([codes[lag:len(codes)-4+lag] for lag in range(4)], axis=1)
            design.append(np.column_stack((delay, np.tile(scalars, (len(delay), 1)), np.ones(len(delay)))))
            targets.append(codes[4:])
        design = np.concatenate(design)
        penalty = alpha * np.eye(design.shape[1])
        penalty[-1, -1] = 0
        self.coef = np.linalg.solve(design.T @ design + penalty, design.T @ np.concatenate(targets))

    def predict(self, history, mask, scalars, dt):
        delay = (self.pod.normalize(history, mask) - self.pod.mean) @ self.basis
        scalars = (scalars - self.pod.scalar_mean) / self.pod.scalar_scale
        rollout = []
        for _ in range(H):
            code = np.r_[delay.ravel(), scalars, 1.] @ self.coef
            rollout.append(code)
            delay = np.vstack((delay[1:], code))
        fields = (np.stack(rollout) @ self.basis.T + self.pod.mean).reshape(H, *mask.shape, 3)
        fields = fields * self.pod.field_scale + self.pod.field_mean
        fields[:, mask] = 0
        return fields[..., :2].astype(np.float32)
