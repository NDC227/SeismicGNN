import argparse
import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from obspy import Stream, Trace, UTCDateTime, read_inventory
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNException
from tqdm import tqdm

from data_processing.data_utils import (
    align_waveforms_to_reference,
    apply_node_masking,
    geodetic_to_ecef,
    normalize_event_graph,
)


SPLITS = ("train", "val", "test")
SAMPLE_RATE_HZ = 100.0
WINDOW_SAMPLES = 6000
RESPONSE_PREFILTER_HZ = (0.3, 0.5, 20.0, 25.0)
PROVIDERS = (
    ("EARTHSCOPE", "EarthScope FDSN"),
    ("https://eida.gein.noa.gr", "NOA EIDA FDSN"),
)
CSV_COLUMNS = (
    "trace_name",
    "source_id",
    "trace_category",
    "snr_db",
    "network_code",
    "receiver_code",
    "receiver_type",
    "trace_start_time",
    "source_origin_time",
    "receiver_latitude",
    "receiver_longitude",
    "receiver_elevation_m",
)


class ResponseCoverageError(ValueError):
    pass


def _orientation_matrix(channels):
    rows = []
    for channel in channels:
        azimuth = np.deg2rad(channel.azimuth)
        dip = np.deg2rad(channel.dip)
        rows.append(
            (
                np.cos(dip) * np.sin(azimuth),
                np.cos(dip) * np.cos(azimuth),
                -np.sin(dip),
            )
        )

    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ResponseCoverageError("Station response has invalid channel orientations")
    if np.linalg.cond(matrix) > 1e4:
        raise ResponseCoverageError("Station response channel orientations are singular")
    return matrix


def _active_channel_candidates(inventory, network_code, station_code, code, start, end):
    candidates = []
    for network in inventory:
        if network.code != network_code:
            continue
        for station in network:
            if station.code != station_code:
                continue
            for channel in station:
                if channel.code != code or channel.response is None:
                    continue
                if channel.start_date is not None and channel.start_date > start:
                    continue
                if channel.end_date is not None and channel.end_date < end:
                    continue
                candidates.append(channel)
    return candidates


def _select_response_channels(
    inventory, network_code, station_code, receiver_type, start_time
):
    start = UTCDateTime(start_time)
    end = start + WINDOW_SAMPLES / SAMPLE_RATE_HZ
    layouts = (
        ("ENZ", (receiver_type + "E", receiver_type + "N", receiver_type + "Z")),
        ("12Z", (receiver_type + "1", receiver_type + "2", receiver_type + "Z")),
    )
    errors = []

    for layout, codes in layouts:
        by_code = {
            code: _active_channel_candidates(
                inventory, network_code, station_code, code, start, end
            )
            for code in codes
        }
        if any(not candidates for candidates in by_code.values()):
            errors.append(f"{layout} response channels unavailable")
            continue

        common_locations = set.intersection(
            *(set(channel.location_code for channel in candidates)
              for candidates in by_code.values())
        )
        if "" in common_locations:
            location = ""
        elif len(common_locations) == 1:
            location = next(iter(common_locations))
        else:
            errors.append(f"{layout} channels have ambiguous location codes")
            continue

        selected = []
        ambiguous = False
        for code in codes:
            candidates = [
                channel
                for channel in by_code[code]
                if channel.location_code == location
            ]
            if len(candidates) != 1:
                ambiguous = True
                break
            selected.append(candidates[0])
        if ambiguous:
            errors.append(f"{layout} response epochs are ambiguous")
            continue

        _orientation_matrix(selected)
        return layout, selected

    raise ResponseCoverageError(
        f"No complete response for {network_code}.{station_code} at {start}: "
        + "; ".join(errors)
    )


def convert_counts_to_velocity(
    raw_data,
    inventory,
    network_code,
    station_code,
    receiver_type,
    trace_start_time,
):
    """Convert STEAD E/N/Z counts to E/N/Z ground velocity in m/s."""
    data = np.asarray(raw_data, dtype=np.float64)
    if data.shape != (WINDOW_SAMPLES, 3):
        raise ValueError(
            f"Expected waveform shape ({WINDOW_SAMPLES}, 3), got {data.shape}"
        )

    start = UTCDateTime(trace_start_time)
    _, channels = _select_response_channels(
        inventory, network_code, station_code, receiver_type, start
    )
    orientation = _orientation_matrix(channels)
    sensor_data = orientation @ data.T

    traces = []
    for samples, channel in zip(sensor_data, channels):
        traces.append(
            Trace(
                data=samples.copy(),
                header={
                    "network": network_code,
                    "station": station_code,
                    "location": channel.location_code,
                    "channel": channel.code,
                    "starttime": start,
                    "sampling_rate": SAMPLE_RATE_HZ,
                },
            )
        )

    stream = Stream(traces)
    stream.remove_response(
        inventory=inventory,
        output="VEL",
        pre_filt=RESPONSE_PREFILTER_HZ,
        water_level=60,
        zero_mean=True,
        taper=True,
        taper_fraction=0.05,
    )
    stream.detrend("demean")
    stream.detrend("linear")
    stream.filter("bandpass", freqmin=0.5, freqmax=20.0)

    sensor_velocity = np.stack([trace.data for trace in stream])
    enu_velocity = np.linalg.solve(orientation, sensor_velocity).T
    if not np.isfinite(enu_velocity).all():
        raise ValueError(
            f"Response removal produced non-finite values for "
            f"{network_code}.{station_code} at {start}"
        )
    return enu_velocity.astype(np.float32)


def _minimum_snr(value):
    matches = re.findall(r"\d+.\d*", str(value))
    if not matches:
        raise ValueError(f"Could not parse SNR values: {value!r}")
    return min(map(float, matches))


def _load_trace_rows(csv_path, source_ids):
    rows = pd.read_csv(csv_path, usecols=CSV_COLUMNS, low_memory=False)
    rows = rows[
        (rows["trace_category"] == "earthquake_local")
        & rows["source_id"].astype(str).isin(source_ids)
    ].copy()
    rows = rows[rows["snr_db"].map(_minimum_snr) >= 10.0]
    rows = rows.drop_duplicates(
        subset=["receiver_latitude", "receiver_longitude", "source_id"]
    )
    rows["source_id_key"] = rows["source_id"].astype(str)
    rows["trace_start_time"] = pd.to_datetime(
        rows["trace_start_time"], format="mixed"
    )
    rows["source_origin_time"] = pd.to_datetime(
        rows["source_origin_time"], format="mixed"
    )
    rows["ecef"] = rows.apply(
        lambda row: geodetic_to_ecef(
            row["receiver_latitude"],
            row["receiver_longitude"],
            row["receiver_elevation_m"],
        ),
        axis=1,
    )

    positions = {}
    for _, row in rows.iterrows():
        key = (
            row["source_id_key"],
            tuple(float(value) for value in row["ecef"]),
        )
        if key in positions:
            raise ValueError(f"Duplicate station position while mapping raw traces: {key}")
        positions[key] = row

    found_ids = set(rows["source_id_key"])
    if found_ids != source_ids:
        missing = sorted(source_ids - found_ids)
        raise ValueError(f"Saved splits have no eligible CSV traces for events: {missing[:10]}")
    return rows, positions


def _rows_for_graph(graph, position_lookup):
    rows = []
    for position in graph.pos.detach().cpu().numpy():
        key = (str(graph.source_id), tuple(float(value) for value in position))
        row = position_lookup.get(key)
        if row is None:
            raise ValueError(
                f"Could not map graph node to a raw trace: "
                f"event={graph.source_id}, position={key[1]}"
            )
        rows.append(row)
    return rows


def _inventory_cache_path(cache_dir, group_key, rows, provider_name):
    starts = pd.to_datetime(rows["trace_start_time"], format="mixed")
    key = "|".join(
        (
            *map(str, group_key),
            starts.min().isoformat(),
            (starts.max() + pd.Timedelta(seconds=60)).isoformat(),
            provider_name,
        )
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.xml"


def _inventory_covers_rows(inventory, group_key, rows):
    network_code, station_code, receiver_type = map(str, group_key)
    for _, row in rows.iterrows():
        try:
            _select_response_channels(
                inventory,
                network_code,
                station_code,
                receiver_type,
                row["trace_start_time"],
            )
        except ResponseCoverageError:
            return False
    return True


def _get_inventory(group_key, rows, cache_dir):
    network_code, station_code, receiver_type = map(str, group_key)
    cache_dir.mkdir(parents=True, exist_ok=True)
    starts = pd.to_datetime(rows["trace_start_time"], format="mixed")
    query_start = UTCDateTime(starts.min().to_pydatetime()) - 1
    query_end = UTCDateTime(starts.max().to_pydatetime()) + 61
    errors = []

    for provider, provider_name in PROVIDERS:
        cache_path = _inventory_cache_path(
            cache_dir, group_key, rows, provider_name
        )
        if cache_path.exists():
            inventory = read_inventory(str(cache_path))
        else:
            try:
                inventory = Client(provider, timeout=60).get_stations(
                    network=network_code,
                    station=station_code,
                    starttime=query_start,
                    endtime=query_end,
                    location="*",
                    channel="*",
                    level="response",
                )
            except FDSNException as exc:
                errors.append(f"{provider_name}: {exc}")
                continue

        if not _inventory_covers_rows(inventory, group_key, rows):
            errors.append(f"{provider_name}: response epochs do not cover every trace")
            continue

        if not cache_path.exists():
            inventory.write(str(cache_path), format="STATIONXML")
        return inventory, provider_name

    raise RuntimeError(
        f"Could not obtain complete response metadata for "
        f"{network_code}.{station_code}.{receiver_type}: {'; '.join(errors)}"
    )


def _align_event_waves(waves, rows):
    offsets_seconds = []
    origin_times = []
    for row in rows:
        start = pd.to_datetime(row["trace_start_time"], format="mixed")
        origin = pd.to_datetime(row["source_origin_time"], format="mixed")
        origin_times.append(origin)
        offsets_seconds.append((start - origin).total_seconds())
    if not origin_times or any(origin != origin_times[0] for origin in origin_times):
        raise ValueError("An event must have one consistent source origin time")
    return align_waveforms_to_reference(
        waves,
        offsets_seconds,
        window_samples=WINDOW_SAMPLES,
        sample_rate_hz=SAMPLE_RATE_HZ,
    )


def _output_paths(output_tag):
    paths = []
    for split in SPLITS:
        raw_path = Path(f"data/{split}_seismic_graphs_{output_tag}.pt")
        processed_path = Path(
            f"data/{split}_seismic_graphs_{output_tag}_processed.pt"
        )
        paths.extend((raw_path, processed_path))
    paths.append(Path(f"data/{output_tag}_conversion_manifest.json"))
    return paths


def convert_saved_splits(
    csv_path,
    hdf5_path,
    cache_dir,
    output_tag="velocity",
    overwrite=False,
):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", output_tag):
        raise ValueError("output_tag may contain only letters, numbers, '_' and '-'")

    output_paths = _output_paths(output_tag)
    existing = [str(path) for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Conversion outputs already exist; pass --overwrite to replace them: "
            + ", ".join(existing)
        )

    source_ids = set()
    graph_counts = {}
    for split in SPLITS:
        split_graphs = torch.load(
            f"data/{split}_seismic_graphs.pt",
            map_location="cpu",
            weights_only=False,
        )
        graph_counts[split] = len(split_graphs)
        source_ids.update(str(graph.source_id) for graph in split_graphs)
        del split_graphs
    rows, position_lookup = _load_trace_rows(csv_path, source_ids)

    response_inventories = {}
    response_providers = {}
    grouped_rows = rows.groupby(
        ["network_code", "receiver_code", "receiver_type"], sort=True
    )
    for group_key, group_rows in tqdm(
        grouped_rows, total=grouped_rows.ngroups, desc="Fetching station responses"
    ):
        inventory, provider = _get_inventory(
            group_key, group_rows, Path(cache_dir)
        )
        response_inventories[tuple(map(str, group_key))] = inventory
        response_providers[".".join(map(str, group_key))] = provider

    temp_outputs = []
    staged_paths = []
    try:
        with h5py.File(hdf5_path, "r") as hdf5_file:
            for split in SPLITS:
                raw_graphs = torch.load(
                    f"data/{split}_seismic_graphs.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                processed_graphs = torch.load(
                    f"data/{split}_seismic_graphs_processed.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                if len(raw_graphs) != len(processed_graphs):
                    raise ValueError(f"{split} raw/processed graph counts differ")

                converted_graphs = []
                converted_processed_graphs = []
                for graph, old_processed in tqdm(
                    zip(raw_graphs, processed_graphs),
                    total=len(raw_graphs),
                    desc=f"Converting {split}",
                ):
                    if str(graph.source_id) != str(old_processed.source_id):
                        raise ValueError(
                            f"{split} raw/processed event order differs at "
                            f"{graph.source_id}"
                        )
                    trace_rows = _rows_for_graph(graph, position_lookup)
                    waves = []
                    for row in trace_rows:
                        dataset = hdf5_file.get(f"data/{row['trace_name']}")
                        if dataset is None:
                            raise KeyError(
                                f"Missing HDF5 waveform: {row['trace_name']}"
                            )
                        raw_data = np.asarray(dataset, dtype=np.float32)
                        start_time = dataset.attrs["trace_start_time"]
                        network_code = str(row["network_code"])
                        station_code = str(row["receiver_code"])
                        receiver_type = str(row["receiver_type"])
                        group_key = (network_code, station_code, receiver_type)
                        wave = convert_counts_to_velocity(
                            raw_data,
                            response_inventories[group_key],
                            network_code,
                            station_code,
                            receiver_type,
                            start_time,
                        )
                        waves.append(wave)

                    graph.x = torch.from_numpy(_align_event_waves(waves, trace_rows))
                    if not torch.isfinite(graph.x).all():
                        raise ValueError(
                            f"Non-finite converted waveform in event {graph.source_id}"
                        )
                    converted_graphs.append(graph)

                    normalized = normalize_event_graph(graph)
                    if not hasattr(old_processed, "target_mask"):
                        raise ValueError(
                            f"Processed {split} graph {graph.source_id} has no target mask"
                        )
                    old_target_mask = old_processed.target_mask
                    converted_processed_graphs.append(
                        apply_node_masking(
                            normalized,
                            num_mask=1,
                            target_mask=old_target_mask,
                        )
                    )

                raw_out = Path(f"data/{split}_seismic_graphs_{output_tag}.pt")
                processed_out = Path(
                    f"data/{split}_seismic_graphs_{output_tag}_processed.pt"
                )
                raw_temp = raw_out.with_name(raw_out.name + ".tmp")
                processed_temp = processed_out.with_name(processed_out.name + ".tmp")
                temp_outputs.extend((raw_temp, processed_temp))
                torch.save(converted_graphs, raw_temp)
                torch.save(converted_processed_graphs, processed_temp)
                staged_paths.extend(((raw_temp, raw_out), (processed_temp, processed_out)))

                del (
                    raw_graphs,
                    processed_graphs,
                    converted_graphs,
                    converted_processed_graphs,
                )

        manifest_path = Path(f"data/{output_tag}_conversion_manifest.json")
        manifest_temp = manifest_path.with_name(manifest_path.name + ".tmp")
        temp_outputs.append(manifest_temp)
        manifest = {
            "output_tag": output_tag,
            "velocity_units": "m/s",
            "response_prefilter_hz": list(RESPONSE_PREFILTER_HZ),
            "bandpass_hz": [0.5, 20.0],
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "time_reference": "source_origin_time",
            "event_splits_preserved": True,
            "processed_masks_preserved": True,
            "graph_count": sum(graph_counts.values()),
            "converted_station_traces": len(rows),
            "response_providers": response_providers,
        }
        with manifest_temp.open("w", encoding="utf-8") as manifest_file:
            json.dump(manifest, manifest_file, indent=2)
            manifest_file.write("\n")
        staged_paths.append((manifest_temp, manifest_path))

        for temp_path, output_path in staged_paths:
            temp_path.replace(output_path)
            temp_outputs.remove(temp_path)
    finally:
        for temp_path in temp_outputs:
            if temp_path.exists():
                temp_path.unlink()

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Convert the checked-in event splits from STEAD counts to velocity."
    )
    parser.add_argument("--csv", default="raw_data/chunk2.csv")
    parser.add_argument("--hdf5", default="raw_data/chunk2.hdf5")
    parser.add_argument("--cache-dir", default="data/response_cache")
    parser.add_argument("--output-tag", default="velocity")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = convert_saved_splits(
        args.csv,
        args.hdf5,
        args.cache_dir,
        output_tag=args.output_tag,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
