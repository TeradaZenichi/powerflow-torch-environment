"""Meter prices with interval publication and per-lane current overrides."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import torch


PRICE_FIELDS = ("buy_price_per_kwh", "sell_price_per_kwh")


@dataclass(frozen=True)
class PublishedPrices:
    rates: np.ndarray
    published: np.ndarray


def publication_steps(frame, timeline, default):
    if "published_at" not in frame:
        return np.full(len(frame), default, dtype=np.int64)
    published = pd.to_datetime(frame["published_at"], utc=True, format="mixed")
    if published.isna().any() or (published > frame["timestamp"]).any():
        raise ValueError("published_at must be present and no later than the interval")
    return timeline.searchsorted(published)


def load_prices(path, timeline):
    frame = pd.read_csv(path, dtype={"id": str})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    indices = timeline.get_indexer(frame["timestamp"])
    if (indices < 0).any() or frame.duplicated(["kind", "id", "timestamp"]).any():
        raise ValueError("Each local price must identify one unique meter interval")
    rates = frame[list(PRICE_FIELDS)].to_numpy(dtype=float)
    if np.isinf(rates).any() or np.isnan(rates).all(axis=1).any():
        raise ValueError("Supply at least one finite rate for each local price")
    frame["release"] = publication_steps(frame, timeline, 0)
    frame["index"] = indices
    result = {}
    for key, values in frame.groupby(["kind", "id"], dropna=False, sort=False):
        table = np.full((len(timeline), 2), np.nan)
        table[values["index"]] = rates[values.index]
        release = np.full(len(timeline), len(timeline), dtype=np.int64)
        release[values["index"]] = values["release"]
        result[key] = PublishedPrices(table, release)
    return result


class Tariffs:
    """Device tensors for file prices and current-interval overrides."""

    def __init__(self, case, feeder_rates, *, device, dtype, num_envs):
        self.device, self.dtype = device, dtype
        self.shape = (num_envs, 2)
        self.feeder_rates = feeder_rates
        self.feeder_publication = torch.as_tensor(case.feeder_publication, device=device)
        self.meters = {("node", node.rsplit(".", 1)[0]) for node in case.network.nodes}
        self.meters.update((kind, item.id) for kind in ("bess", "pv", "evse") for item in getattr(case, kind))
        self.profiles = {
            meter: (torch.as_tensor(price.rates, device=device, dtype=dtype),
                    torch.as_tensor(price.published, device=device))
            for meter, price in case.local_prices.items()
        }
        if set(self.profiles) - self.meters:
            raise ValueError("Local-price files contain unknown meters")
        self.overrides = {}

    def set(self, meter, mask, buy, sell):
        if meter not in self.meters:
            raise ValueError(f"Unknown tariff meter {meter}")
        if (buy is None and sell is None) or any(
                value is not None and not math.isfinite(value) for value in (buy, sell)):
            raise ValueError("Supply at least one finite local price")
        price = self.overrides.get(meter, torch.full(self.shape, float("nan"), device=self.device, dtype=self.dtype))
        update = torch.as_tensor([float("nan") if value is None else value for value in (buy, sell)],
                                 device=self.device, dtype=self.dtype)
        self.overrides[meter] = torch.where(mask[:, None] & torch.isfinite(update), update, price)

    def clear(self, mask):
        for meter, values in self.overrides.items():
            self.overrides[meter] = torch.where(mask[:, None], float("nan"), values)

    def rate(self, meter, index, ahead=0):
        stop = len(self.feeder_rates)
        requested = index + ahead
        rows = requested.clamp_max(stop - 1)
        if meter[0] == "feeder":
            result = self.feeder_rates[rows]
            if ahead:
                result = torch.where((self.feeder_publication[rows] <= index)[:, None], result, float("nan"))
        elif meter in self.profiles:
            rates, publication = self.profiles[meter]
            result = torch.where((publication[rows] <= index)[:, None], rates[rows], float("nan"))
        else:
            result = torch.full(self.shape, float("nan"), device=self.device, dtype=self.dtype)
        if ahead:
            return torch.where((requested < stop)[:, None], result, float("nan"))
        if meter in self.overrides:
            override = self.overrides[meter]
            result = torch.where(torch.isfinite(override), override, result)
        return result
