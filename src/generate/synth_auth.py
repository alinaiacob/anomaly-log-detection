# src/generate/synth_auth.py
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class SynthConfig:
    days: int = 7
    n_users: int = 50
    n_ips: int = 250
    seed: int = 42
    out_csv: str = "data/raw/auth_logs.csv"

    # Normal traffic volume
    base_events_per_day: int = 6000

    # Brute force injection
    bruteforce_campaigns: int = 6
    bruteforce_minutes: int = 10
    bruteforce_attempts_per_minute: int = 18  # ~180 fails / campaign
    bruteforce_success_prob: float = 0.02     # sometimes succeeds (optional)


def _make_users(n: int) -> list[str]:
    return [f"user_{i:03d}" for i in range(1, n + 1)]


def _make_ips(n: int, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """
    Return (office_ips, internet_ips).
    Office are a small subset with higher success probability.
    """
    # simple pools
    office = [f"10.0.0.{i}" for i in range(10, 10 + min(80, n // 3))]
    remaining = n - len(office)
    internet = []
    for _ in range(remaining):
        internet.append(f"{rng.integers(1, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 255)}")
    return office, internet


def _sample_timestamps(start: pd.Timestamp, end: pd.Timestamp, n: int, rng: np.random.Generator) -> pd.DatetimeIndex:
    """
    Sample timestamps with a "working hours" bias.
    """
    # sample uniform then bias by hour weight
    ts = start + pd.to_timedelta(rng.random(n) * (end - start).total_seconds(), unit="s")
    hours = ts.hour

    # weight: more likely 9-18, less at night
    w = np.where((hours >= 9) & (hours <= 18), 1.0, 0.25)
    keep = rng.random(n) < w
    # if we dropped too many, resample until enough
    ts_kept = ts[keep]
    while len(ts_kept) < n:
        extra = start + pd.to_timedelta(rng.random(n) * (end - start).total_seconds(), unit="s")
        hours2 = extra.hour
        w2 = np.where((hours2 >= 9) & (hours2 <= 18), 1.0, 0.25)
        extra_keep = extra[rng.random(n) < w2]
        ts_kept = np.concatenate([ts_kept, extra_keep])
    ts_kept = ts_kept[:n]
    return pd.to_datetime(ts_kept).sort_values()


def generate_normal_logs(cfg: SynthConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)

    users = _make_users(cfg.n_users)
    office_ips, internet_ips = _make_ips(cfg.n_ips, rng)
    all_ips = office_ips + internet_ips

    start = pd.Timestamp.utcnow().floor("D") - pd.Timedelta(days=cfg.days)
    end = pd.Timestamp.utcnow().floor("D")

    n_events = cfg.base_events_per_day * cfg.days

    ts = _sample_timestamps(start, end, n_events, rng)
    user = rng.choice(users, size=n_events, replace=True)

    # choose src_ip with a slight per-user preference to mimic stable behavior
    # (each user has 2 "favorite" IPs)
    fav1 = {u: rng.choice(all_ips) for u in users}
    fav2 = {u: rng.choice(all_ips) for u in users}

    src_ip = []
    for u in user:
        r = rng.random()
        if r < 0.55:
            src_ip.append(fav1[u])
        elif r < 0.75:
            src_ip.append(fav2[u])
        else:
            src_ip.append(rng.choice(all_ips))
    src_ip = np.array(src_ip, dtype=object)

    # success probability higher for office IPs
    is_office = np.isin(src_ip, office_ips)
    # also bias by hour (better success in working hours)
    hours = pd.to_datetime(ts).hour
    work_hours = (hours >= 8) & (hours <= 19)

    p_success = np.where(is_office, 0.92, 0.72)
    p_success = np.where(work_hours, p_success, p_success - 0.15)
    p_success = np.clip(p_success, 0.10, 0.98)

    success = rng.random(n_events) < p_success
    event = np.where(success, "LOGIN_SUCCESS", "LOGIN_FAIL")

    # simple host dimension (optional but useful later)
    dst_host = rng.choice([f"host-{i:02d}" for i in range(1, 21)], size=n_events, replace=True)

    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(ts, utc=True),
            "user": user,
            "src_ip": src_ip,
            "dst_host": dst_host,
            "event": event,
            "label": 0,  # normal
            "attack_type": "",
        }
    )
    return df


def inject_bruteforce(df: pd.DataFrame, cfg: SynthConfig) -> pd.DataFrame:
    """
    Inject bursts of LOGIN_FAIL attempts from a few attacker IPs targeting some users.
    Optionally a tiny chance of success to look realistic.
    """
    rng = np.random.default_rng(cfg.seed + 1)

    users = df["user"].unique().tolist()

    start = df["ts"].min()
    end = df["ts"].max()

    attacker_ips = [f"185.199.{rng.integers(0,255)}.{rng.integers(1,255)}" for _ in range(max(3, cfg.bruteforce_campaigns // 2))]

    injected = []
    for _ in range(cfg.bruteforce_campaigns):
        attack_user = rng.choice(users)
        attack_ip = rng.choice(attacker_ips)

        # pick a random start time; align to minute
        t0 = start + pd.to_timedelta(rng.random() * (end - start).total_seconds(), unit="s")
        t0 = pd.Timestamp(t0).floor("min")

        for m in range(cfg.bruteforce_minutes):
            minute_ts = t0 + pd.Timedelta(minutes=m)
            n = cfg.bruteforce_attempts_per_minute

            # spread within that minute
            offsets = rng.integers(0, 60, size=n)
            ts = minute_ts + pd.to_timedelta(offsets, unit="s")

            success = rng.random(n) < cfg.bruteforce_success_prob
            event = np.where(success, "LOGIN_SUCCESS", "LOGIN_FAIL")

            injected.append(
                pd.DataFrame(
                    {
                        "ts": pd.to_datetime(ts, utc=True),
                        "user": [attack_user] * n,
                        "src_ip": [attack_ip] * n,
                        "dst_host": rng.choice(df["dst_host"].unique(), size=n, replace=True),
                        "event": event,
                        "label": 1,
                        "attack_type": "bruteforce",
                    }
                )
            )

    if injected:
        inj = pd.concat(injected, ignore_index=True)
        out = pd.concat([df, inj], ignore_index=True).sort_values("ts").reset_index(drop=True)
        return out
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--out", type=str, default="../../data/raw/auth_logs.csv")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = SynthConfig(days=args.days, out_csv=args.out, seed=args.seed)

    out_path = Path(cfg.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_normal_logs(cfg)
    df = inject_bruteforce(df, cfg)

    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows -> {out_path}")
    print(df["label"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()