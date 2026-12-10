"""Dimensionless wake signals, periodicity and repeatable stationarity decisions."""

import numpy as np


def peak(signal, interval):
    signal = np.asarray(signal)
    if len(signal) < 12 or signal.std() < .001:
        return np.nan, 0.
    power = abs(np.fft.rfft((signal-signal.mean())*np.hanning(len(signal))))**2
    index = int(np.argmax(power[1:])+1)
    if index < 2 or index >= len(power)-1:
        return np.nan, 0.
    left, center, right = np.log(np.maximum(power[index-1:index+2], 1e-100))
    shift = .5*(left-right)/(left-2*center+right) if left+right != 2*center else 0.
    fraction = power[index-1:index+2].sum()/power[1:].sum()
    return (index+np.clip(shift, -.5, .5))/(len(signal)*interval), fraction


def classify(signals, interval):
    amplitude = np.std(signals, axis=0).max()
    if amplitude < .001:
        return 'steady'
    spectra = [peak(column, interval) for column in np.asarray(signals).T]
    active = [entry for entry, column in zip(spectra, np.asarray(signals).T) if column.std() >= .01]
    if not active or not any(np.isfinite(entry[0]) for entry in active):
        return 'weak'
    frequencies, fractions = np.array(active).T
    if min(fractions) >= .65 and np.ptp(frequencies) <= .1*np.median(frequencies):
        return 'periodic'
    return 'multimode'


def levels(block):
    return np.r_[block[:, 0].mean(), block[:, 1].std(), np.sqrt(np.mean(block[:, 2:]**2, axis=0))]


def stationary(history, width):
    if len(history) < 3*width:
        return False
    blocks = np.asarray(history[-3*width:]).reshape(3, width, -1)
    maxima, minima = np.ptp([levels(block) for block in blocks], axis=0), np.min(
        np.abs([levels(block) for block in blocks]), axis=0)
    return bool(np.all(maxima <= .01 + .02*minima))
