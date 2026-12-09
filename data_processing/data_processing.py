import pandas as pd
import h5py
import re
import torch
from tqdm import tqdm
import random
from pathlib import Path

from data_utils import *


def main():
    """
    Build or update raw and processed seismic graph datasets from STEAD metadata and HDF5 traces.
    """
    file_name = "raw_data/chunk2.hdf5"
    csv_file = "raw_data/chunk2.csv"
    split_names = ("train", "val", "test")
    split_paths = {
        split: Path(f"data/{split}_seismic_graphs.pt") for split in split_names
    }
    existing_split_ids = None
    existing_positions = {}
    present_split_paths = [path.exists() for path in split_paths.values()]
    if any(present_split_paths) and not all(present_split_paths):
        raise FileNotFoundError("Cannot preserve splits: one or more saved split files are missing")
    # Load existing split assignments and station ordering so regenerated graphs preserve them.
    if all(present_split_paths):
        existing_split_ids = {}
        seen_ids = set()
        for split, path in split_paths.items():
            graphs = torch.load(path, map_location="cpu", weights_only=False)
            split_ids = set()
            for graph in graphs:
                source_id = str(graph.source_id)
                if source_id in seen_ids:
                    raise ValueError(f"Event {source_id} appears in multiple saved splits")
                seen_ids.add(source_id)
                split_ids.add(source_id)
                existing_positions[source_id] = graph.pos.clone()
            existing_split_ids[split] = split_ids
            del graphs

    # Read raw metadata and filter to local earthquakes with sufficient SNR and station counts
    df = pd.read_csv(csv_file)

    df_eq = df[df["trace_category"] == "earthquake_local"]
    temp = df["snr_db"][0]
    temp.split("[")[1].split("]")[0].split(" ")

    df_eq = df_eq[df_eq["snr_db"].apply(lambda s: min(map(float, re.findall(r"\d+.\d*", s)))) >= 10.0]
    print(len(df_eq))

    # Deduplicate station/event records and filter to events with at least five stations
    df_eq = df_eq.drop_duplicates(subset=["receiver_latitude", "receiver_longitude", "source_id"])

    event_counts = df_eq.groupby("source_id").size()
    valid_events = event_counts[event_counts >= 5].index
    filtered_df_eq = df_eq[df_eq["source_id"].isin(valid_events)]

    # Filter out events whose station start times span more than 60 seconds
    filtered_df_eq["trace_start_time"] = pd.to_datetime(filtered_df_eq["trace_start_time"], format='mixed')
    filtered_df_eq["source_origin_time"] = pd.to_datetime(
        filtered_df_eq["source_origin_time"], format="mixed"
    )

    grouped_filtered_df_eq = filtered_df_eq.groupby("source_id").agg(list)

    def valid_time_span(times, max_span_sec=60):
        return (max(times) - min(times)).total_seconds() <= max_span_sec

    valid_events_mask = grouped_filtered_df_eq["trace_start_time"].apply(valid_time_span)
    grouped_filtered_df_eq = grouped_filtered_df_eq[valid_events_mask].copy()
    eligible_event_ids = {str(event_id) for event_id in grouped_filtered_df_eq.index}

    if existing_split_ids is not None:
        saved_event_ids = set.union(*existing_split_ids.values())
        if eligible_event_ids != saved_event_ids:
            missing = sorted(saved_event_ids - eligible_event_ids)
            new = sorted(eligible_event_ids - saved_event_ids)
            raise ValueError(
                "Origin-time regeneration would change saved event membership; "
                f"missing={missing[:10]}, new={new[:10]}"
            )

    def process_row_coords(row):
        return geodetic_to_ecef(
            lat=row["receiver_latitude"],
            lon=row["receiver_longitude"],
            elevation_m=row["receiver_elevation_m"]
        )

    # Convert station coordinates to 3D ECEF and load processed HDF5 waveforms
    filtered_df_eq = filtered_df_eq[
        filtered_df_eq["source_id"].astype(str).isin(eligible_event_ids)
    ].copy()

    filtered_df_eq["station_coords_ecef"] = filtered_df_eq.apply(process_row_coords, axis=1)

    dtf2 = h5py.File(file_name, 'r')

    processed_waves = []
    for i, row in tqdm(filtered_df_eq.iterrows()):
        processed_wave = process_stead_trace(dtf2, row["trace_name"])
        processed_waves.append(processed_wave)
    filtered_df_eq["processed_waves"] = processed_waves

    # Align waveforms and arrival times to each event's catalog origin time
    grouped_filtered_df_eq = filtered_df_eq.groupby("source_id").agg(list)

    def offsets_from_origin(row):
        origin_times = row["source_origin_time"]
        origin_time = origin_times[0]
        # Every trace in an event must share a single non-null catalog origin time.
        if pd.isna(origin_time) or any(value != origin_time for value in origin_times):
            raise ValueError(f"Event {row.name} has missing or inconsistent origin times")
        return [start_time - origin_time for start_time in row["trace_start_time"]]

    grouped_filtered_df_eq["time_offsets_from_origin"] = grouped_filtered_df_eq.apply(
        offsets_from_origin, axis=1
    )

    grouped_filtered_df_eq["aligned_waves"] = grouped_filtered_df_eq.apply(align_processed_waves, axis=1)

    grouped_filtered_df_eq = grouped_filtered_df_eq.apply(align_arrival_times, axis=1)

    # Build station graphs and edge attributes, then drop isolated events
    edges_and_attrs = grouped_filtered_df_eq.apply(build_event_edges, axis=1)

    grouped_filtered_df_eq["edge_index"] = [item[0] for item in edges_and_attrs]
    grouped_filtered_df_eq["edge_attr"] = [item[1] for item in edges_and_attrs]

    has_edges = grouped_filtered_df_eq["edge_index"].apply(lambda e: e.shape[1] > 0)
    grouped_filtered_df_eq = grouped_filtered_df_eq[has_edges]
    grouped_filtered_df_eq["edge_index"]

    # Create 70/15/15 event-level splits and save raw PyG graph datasets
    pyg_dataset = [row_to_pyg_data(row, aux_targets=True) for _, row in grouped_filtered_df_eq.iterrows()]
    num_events = len(pyg_dataset)

    if existing_split_ids is not None:
        for graph in pyg_dataset:
            source_id = str(graph.source_id)
            if not torch.equal(graph.pos, existing_positions[source_id]):
                raise ValueError(
                    f"Station order changed for event {source_id}; refusing to reuse its mask"
                )
        train_event_ids = existing_split_ids["train"]
        val_event_ids = existing_split_ids["val"]
        test_event_ids = existing_split_ids["test"]
    else:
        unique_events = list(set([data.source_id for data in pyg_dataset]))
        random.seed(42)
        random.shuffle(unique_events)
        num_events = len(unique_events)
        train_cutoff = int(0.70 * num_events)
        val_cutoff = int(0.85 * num_events)
        train_event_ids = set(unique_events[:train_cutoff])
        val_event_ids = set(unique_events[train_cutoff:val_cutoff])
        test_event_ids = set(unique_events[val_cutoff:])

    train_dataset = [d for d in pyg_dataset if d.source_id in train_event_ids]
    val_dataset = [d for d in pyg_dataset if d.source_id in val_event_ids]
    test_dataset = [d for d in pyg_dataset if d.source_id in test_event_ids]

    print(f"Total Events: {num_events}")
    print(f"Train Graphs: {len(train_dataset)}")
    print(f"Val Graphs:   {len(val_dataset)}")
    print(f"Test Graphs:  {len(test_dataset)}")

    torch.save(train_dataset, "data/train_seismic_graphs.pt")
    torch.save(val_dataset, "data/val_seismic_graphs.pt")
    torch.save(test_dataset, "data/test_seismic_graphs.pt")

    # Normalize and mask each split, reusing prior target masks when available
    for split, dataset in {"train":train_dataset, "val":val_dataset, "test":test_dataset}.items():
        dataset_path = f"data/{split}_seismic_graphs.pt"
        processed_path = dataset_path.split(".")[0] + "_processed.pt"
        previous_masks = None

        if Path(processed_path).exists():
            previous_dataset = torch.load(processed_path, weights_only=False)
            if len(dataset) != len(previous_dataset):
                raise ValueError(f"Raw/processed graph counts differ for {dataset_path}")
            previous_masks = []
            for raw_graph, processed_graph in zip(dataset, previous_dataset):
                if str(raw_graph.source_id) != str(processed_graph.source_id):
                    raise ValueError(
                        f"Raw/processed event order differs at {raw_graph.source_id}"
                    )
                if not hasattr(processed_graph, "target_mask"):
                    raise ValueError(
                        f"Processed graph {processed_graph.source_id} has no target mask"
                    )
                previous_masks.append(processed_graph.target_mask)

        normalized_dataset = [normalize_event_graph(data) for data in tqdm(dataset)]
        if previous_masks is None:
            masked_dataset = [
                apply_node_masking(data, num_mask=1)
                for data in tqdm(normalized_dataset)
            ]
        else:
            masked_dataset = [
                apply_node_masking(data, num_mask=1, target_mask=target_mask)
                for data, target_mask in tqdm(zip(normalized_dataset, previous_masks))
            ]

        torch.save(masked_dataset, processed_path)

if __name__ == "__main__":
    main()