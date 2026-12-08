#!/usr/bin/env python3
"""Analyze extensive SO3LR energy current from one NVE trajectory."""

import argparse
import csv
from pathlib import Path

import numpy as np

KB = 8.617333262145e-5  # eV/K
CONVERSION = 1602.176634  # eV/(angstrom ps) to W/m


def load_current(paths, stride):
    series = []
    for path in paths:
        data = np.loadtxt(path, ndmin=2)
        if data.shape[1] < 4 or not np.isfinite(data).all():
            raise ValueError(f"Invalid current data in {path}")
        frame = data[:, :4]
        steps = frame[:, 0]
        if not np.array_equal(steps, steps.astype(np.int64)) or not np.all(np.diff(steps) == stride):
            raise ValueError(f"Expected integer steps spaced by {stride} in {path}")
        if series and frame[0, 0] == series[-1][-1, 0]:
            np.testing.assert_allclose(frame[0], series[-1][-1], rtol=1e-9, atol=1e-6)
            frame = frame[1:]
        if len(frame):
            series.append(frame)
    result = np.concatenate(series)
    if not np.all(np.diff(result[:, 0]) == stride):
        raise ValueError("Input segments must be in order with consistent step numbers and no gaps")
    return result


def integrate(values, nlag, sample_ps, prefactor, *, center=True):
    if len(values) <= nlag:
        raise ValueError("Correlation window must be shorter than the analysis block")
    if center:
        values = values - values.mean(axis=0)
    n = len(values)
    spec = np.fft.rfft(values, n=2*n, axis=0)
    corr = np.fft.irfft(spec.conj()*spec, n=2*n, axis=0)[:nlag+1]
    corr /= (n - np.arange(nlag+1))[:, None]
    increments = (corr[1:] + corr[:-1]) * (.5 * sample_ps * prefactor)
    return np.vstack((np.zeros((1,3)), np.cumsum(increments, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", nargs="+", type=Path)
    parser.add_argument("--temperature", type=float, required=True, help="Mean NVE temperature in K")
    parser.add_argument("--volume", type=float, required=True, help="Fixed NVE volume in cubic angstroms")
    parser.add_argument("--dt-fs", type=float, default=.5)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--windows-ps", nargs="+", type=float, default=[.5,1.,2.,5.,10.])
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("green-kubo-analysis"))
    parser.add_argument("--online", type=Path, help="Compare a single segment with kappa-online.dat")
    parser.add_argument("--online-temperature", type=float, default=300.)
    parser.add_argument("--online-window-ps", type=float, help="The window configured in LAMMPS")
    args = parser.parse_args()
    if min(args.temperature, args.volume, args.dt_fs, args.stride, args.blocks, *args.windows_ps) <= 0:
        parser.error("Temperatures, volume, sampling and block parameters must be positive")

    sample_ps = args.dt_fs*args.stride/1000
    indices = np.rint(np.array(args.windows_ps)/sample_ps).astype(int)
    nlag = int(indices.max())
    current = load_current(args.current, args.stride)
    values = current[:,1:4]
    prefactor = CONVERSION/(KB*args.temperature**2*args.volume)
    full = integrate(values, nlag, sample_ps, prefactor)
    blocks = [integrate(chunk, nlag, sample_ps, prefactor).mean(axis=1)
              for chunk in np.array_split(values, args.blocks)]

    if args.online:
        if len(args.current) != 1 or args.online_window_ps is None or args.online_temperature <= 0:
            parser.error("--online requires one current file and a positive online temperature and window")
        online = np.loadtxt(args.online, ndmin=2)
        last = online[-1]
        if online.shape[1] != 5 or not np.isfinite(online).all() or last[0] not in current[:,0]:
            raise ValueError("Expected step, kx, ky, kz, kmean at an available current timestep")
        until = values[current[:,0] <= last[0]]
        lag = round(args.online_window_ps/sample_ps)
        if lag < 1:
            raise ValueError("Online correlation window is too short")
        raw = integrate(until, lag, sample_ps, CONVERSION/(KB*args.online_temperature**2*args.volume), center=False)[-1]
        np.testing.assert_allclose(last[1:], [*raw,raw.mean()], rtol=2e-7, atol=2e-6)
        print(f"Online/offline raw-current check passed at step {last[0]:.0f}")

    args.out.mkdir(parents=True, exist_ok=True)
    headers = ["lag_ps", "kx_W_mK", "ky_W_mK", "kz_W_mK", "mean_W_mK"]
    headers.extend(f"block_{i}_W_mK" for i in range(1,len(blocks)+1))
    matrix = np.column_stack((np.arange(nlag+1)*sample_ps, full, full.mean(axis=1), *blocks))
    np.savetxt(args.out / "running-integrals.csv", matrix, delimiter=",", header=",".join(headers), comments="")
    with (args.out / "window-summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*headers, "block_sd_W_mK"])
        for i in indices:
            sd = np.std(matrix[i,5:], ddof=1) if len(blocks)>1 else ""
            writer.writerow([*matrix[i], sd])
    print(f"Analyzed {len(current)} samples with {sample_ps*1000:g} fs spacing. Results in {args.out}.")


if __name__ == "__main__":
    main()
