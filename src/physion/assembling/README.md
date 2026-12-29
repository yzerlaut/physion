# Assembling & Datasets

## how-to assemble a processed recording folder into a  NWB file 

```
python -m physion.assembling.nwb ~/DATA/physion_Demo-Datasets/PV-WT/processed/2024_12_11/15-50-46
```
## how-to assemble a *whole dataset* folder into a set of NWB files

```
python -m physion.assembling.nwb ~/DATA/physion_Demo-Datasets/PV-WT/DataTable.xlsx
```
N.B.

the folder structure should be:
```
DataTable.xlsx
processed/
    2025_01_01/
        10-10-10/
        10-40-30/
    2025_01_02/
        11-12-13/
NWBs/
```

## how-to build a `DataTable.xlsx` file from a set of processed recordings

```
python -m physion.assembling.dataset build-DataTable ~/DATA/physion_Demo-Datasets/PV-WT/processed
```

N.B. this will create `DataTable0.xlsx` in the parent folder of the `processed` folder (in the day folder itself for Neuropixels recordings, see the [ephys documentation](../ephys/README.md)). Rename it `DataTable.xlsx` for later use.

The same steps are available in the GUI, in the `Assembling` menu (`Build DataTable`, `Build NWBs from DataTable`).

## Options of the NWB assembling

See all the options with:
```
python -m physion.assembling.nwb --help
```
e.g. `-M` to choose the modalities, `--force_to_visualStimTimestamps` to use the protocol timing instead of the photodiode realignment, `--exclude_episodes`, `--stim_onset_shift_ms`, ...

When building from a `DataTable.xlsx`, these columns of the `Recordings` sheet set the options of each recording (an empty cell: the default):
- `force_to_visualStimTimestamps` (`Yes`/`No`): protocol timing instead of the photodiode realignment (e.g. no photodiode)
- `exclude_episodes` (e.g. `27,32` or `3-5`): episodes of the protocol left out, e.g. without photodiode pulse (otherwise the realignment shifts all the next ones)
- `max_episode`: only the episodes before this index of the protocol
- `stim_onset_shift_ms`: constant shift (ms) of all the episode onsets, applied after the realignment

The visual stimulation is realigned from the photodiode signal. The log of the stimulus presentation (`visual-stim-frames.npy`, see the [visual stimulation documentation](../visual_stim/README.md#3c-the-presentation-log)) is also stored in the NWB file (`Visual-Stim-Frames`, `Visual-Stim-Flags`, `Visual-Stim-Square`).

## Window imaging: FOV coordinates on the window image

When the NWB files are built from a `DataTable.xlsx`, the intrinsic imaging session of the mouse (window images, retinotopic maps, visual areas) and the zero landmark clicked in the window image are added as a `window` module (`add_window.py`), so that the 2P field of view can be shown on the window image and on the visual areas.

The zero is clicked in the GUI (`Assembling` menu → `FOV coordinates`). To add (or with `--force`, replace) the `window` module in existing NWB files:
```
python -m physion.assembling.add_window path/to/DataTable.xlsx [--force]
```

See the full procedure (segmentation, zero, DataTable columns, rig calibration) in the [imaging documentation](../imaging/README.md#set-the-fov-coordinates-on-the-window-image).

## Fill the "Analysis" sheet of the `DataTable.xlsx` file

```
python -m physion.assembling.dataset fill-analysis /path/to/datafolder/DataTable.xlsx
```


