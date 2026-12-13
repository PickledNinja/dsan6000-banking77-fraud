"""Simulated arrival times for the Banking77 message stream.

Banking77 has no timestamps, so we attach a *simulated* `event_ts` to every
message (approved by the instructor). The arrivals are deliberately NOT spread
perfectly evenly. Real support-chat traffic has structure, so the simulation has:

  * a time-of-day profile (quiet overnight, lunchtime and evening peaks),
  * a day-of-week profile (Monday busiest, weekends quieter),
  * random day-to-day variation (some days busier than others), and
  * random hour-to-hour noise, because each message's slot is drawn independently.

On top of that, one **fraud incident is planted** so the monitoring layer has
something real to find: on Thu 19 Nov 2026, 14:00-17:00 UTC, a share of the
`card_payment_not_recognised` and `compromised_card` messages are moved into
that window (as if a merchant breach caused a wave of complaints). The moved
rows are flagged `eval_injected_spike` for evaluation only.

Everything is driven by hashes of `msg_id` plus a fixed seed, so every run, on
a laptop or a cluster, produces the same timestamps.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

START = datetime(2026, 11, 2, tzinfo=timezone.utc)      # a Monday
N_DAYS = 28                                            # four full weeks
N_BUCKETS = 100_000                                    # resolution of the inverse-CDF lookup

# relative traffic by hour of day (UTC), shaped like a retail-bank support desk
HOUR_PROFILE = np.array([
    0.25, 0.15, 0.10, 0.08, 0.08, 0.12,   # 00-05 overnight
    0.30, 0.60, 0.95, 1.20, 1.30, 1.35,   # 06-11 morning ramp
    1.45, 1.40, 1.25, 1.15, 1.15, 1.25,   # 12-17 lunch peak, afternoon
    1.40, 1.50, 1.35, 1.05, 0.70, 0.45,   # 18-23 evening peak
])
# Monday .. Sunday
DOW_PROFILE = np.array([1.15, 1.05, 1.00, 1.00, 1.05, 0.80, 0.70])
DAY_NOISE_SD = 0.12                                    # log-normal day-to-day variation

SPIKE_INTENTS = ("card_payment_not_recognised", "compromised_card")
SPIKE_START = datetime(2026, 11, 19, 14, tzinfo=timezone.utc)
SPIKE_HOURS = 3
SPIKE_SHARE = 0.025                                    # share of those intents' messages moved into the window


def slot_weights(seed: int) -> pd.DataFrame:
    """One row per hour slot (28 days x 24 h) with its share of all traffic."""
    rng = np.random.default_rng(seed)
    day_noise = rng.lognormal(0.0, DAY_NOISE_SD, N_DAYS)
    rows = []
    for d in range(N_DAYS):
        for h in range(24):
            rows.append((d * 24 + h, DOW_PROFILE[d % 7] * day_noise[d] * HOUR_PROFILE[h]))
    w = pd.DataFrame(rows, columns=["slot", "w"])
    w["p"] = w.w / w.w.sum()
    return w


def bucket_to_slot(seed: int) -> pd.DataFrame:
    """Inverse-CDF lookup table: uniform bucket (0..N_BUCKETS-1) -> hour slot."""
    w = slot_weights(seed)
    cdf = w.p.cumsum().to_numpy()
    mids = (np.arange(N_BUCKETS) + 0.5) / N_BUCKETS
    return pd.DataFrame({"bucket": np.arange(N_BUCKETS),
                         "slot": np.searchsorted(cdf, mids).clip(0, len(w) - 1)})


def _uniform(col, salt: int):
    """Deterministic uniform(0,1) draw per row."""
    return (F.abs(F.xxhash64(col, F.lit(salt))) % 1_000_000_000) / 1_000_000_000.0


def add_event_time(spark, df, spike_intent_ids, seed: int):
    """Add `event_ts` (UTC timestamp) and `eval_injected_spike` to a silver DataFrame."""
    lookup = F.broadcast(spark.createDataFrame(bucket_to_slot(seed)))
    start = int(START.timestamp())
    spike_start = int(SPIKE_START.timestamp())

    df = (df
        .withColumn("bucket", F.floor(_uniform("msg_id", seed + 1) * N_BUCKETS).cast("int"))
        .join(lookup, "bucket", "left")
        .withColumn("_sec_in_hour", F.floor(_uniform("msg_id", seed + 2) * 3600))
        .withColumn("eval_injected_spike",
                    F.col("label_true").isin(list(spike_intent_ids)) &
                    (_uniform("msg_id", seed + 3) < SPIKE_SHARE))
        .withColumn("_epoch",
                    F.when(F.col("eval_injected_spike"),
                           F.lit(spike_start) + F.floor(_uniform("msg_id", seed + 4) * SPIKE_HOURS * 3600))
                     .otherwise(F.lit(start) + F.col("slot") * 3600 + F.col("_sec_in_hour")))
        .withColumn("event_ts", F.timestamp_seconds(F.col("_epoch").cast("long")))
        .drop("bucket", "slot", "_sec_in_hour", "_epoch"))
    return df
