# Calcium imaging

## Block ripping from `.RAW` Bruker files 

- use the image block ripping utility from Bruker to convert the raw data to tiff files. Download the program from your Prairie version, see [https://pvupdate.blogspot.com/](https://pvupdate.blogspot.com/) (e.g. Prairie 5.5 at the [following link](https://www.brukersupport.com/File/?id=61188&folderid=44665)).

The command line arguments of the executable are the following:
```
Image-Block-Ripping.exe -KeepRaw -DoNotRipToInputDirectory -IncludeSubFolders -AddRawFileWithSubFolders $datafolder -Convert
```

To use on linux:

- get the `Image-Block-Ripping.exe` and the `daq_int.dll` files from the Bruker install
- install `wine` (>=0.9, e.g. the latest `winehq`, see [the winehq install instructions](https://gitlab.winehq.org/wine/wine/-/wikis/Download))
- install Visual C++ components (either get the dlls directly, or install them through `winetricks`: `sudo apt-get install winetricks`, then `winetricks vcrun2015`).

Then you can use the following code to automatize block-ripping:

```
datafolder=$HOME'/UNPROCESSED/'
# go to the folder where you have the executable (renamed `Run.exe`) and the `daq_int.dll` file:
cd $HOME/Block-Ripping-tools/Prairie-5.5
echo " -------------------------------- "
echo "    --> starting block ripping "
# run the Image-Block-Ripping-Utility from Prairie through wine:
exec wine "Run.exe" "-KeepRaw" "-IncludeSubFolders" "-AddRawFileWithSubFolders" "$datafolder" "-Convert"
# if you need to run wine with sudo: echo "<password>" | exec sudo -S wine "Run.exe" "-IncludeSubFolders" "-AddRawFileWithSubFolders" "$datafolder" "-Convert"  &
# monitor advancement by tracking the disappearance of *RAW* files
while :
do
	check=$(find $datafolder/* -name "*RAW*" -print)
	echo $check
	if [ "$check" = "" ]
	then
		break
	fi
	echo "  still block-ripping [...] "
	sleep 10s
done
echo " -------------------------------- "
echo "    --> Block Ripping done ! "
# --> do something else, e.g. suite2p pre-processing
```

## Raw data transfer and conversion to tiff files

- use `rsync` to transfer the raw data via `ssh`

## Registration and Cell detection with [Suite2P](https://github.com/MouseLand/suite2p)

The pipeline relies on [Suite2P](https://github.com/MouseLand/suite2p). Read the documentation at [http://mouseland.github.io/suite2p](http://mouseland.github.io/suite2p).

A minimal interface allow to launch the [Suite2P](https://github.com/MouseLand/suite2p) in the background with presets:

<p align="center">
  <img src="../../../docs/imaging/preprocessing.png"/>
</p>

Those settings are set by modifying the default options of suite2p using:
1) the properties of the acquisition metadata (extracted from the Bruker `xml` file with [xml_parser.py file](./bruker/xml_parser.py)) 
2) a set of presets defined in the [suite2p/presets.py file](./suite2p/presets.py) where we modify the suite2p options with a dictionary of the form:
    ```
    presets = {
        "cellpose-Interneurons":{
            "registration":{"nimg_init": 2000, "maxregshift": 0.15,
                            "nonrigid":False, "batch_size":200},
            "detection":{"algorithm": "cellpose", "denoise":False,
                         "cellpose_settings":{"connected":True},
                         "threshold_scaling":1.0}
        },
        ...
    }
    ```
    Each entry is a preset setting appearing in the GUI (current presets: `sourcery-thy1-Taddy`, `cellpose-Interneurons`, `hsyn-pyramidal`, `hsyn-Ventricle-inj`, `SomasOnly-zoomed`, `Interneurons`, `hsyn-Cibele`, `Test Pyramidal 3`).

N.B. we extract the available information from the `xml` Bruker file (see [bruker/xml_parser.py](./bruker/xml_parser.py)).

## Testing preprocessing settings

To run/test a given preprocessing setting (e.g. `Interneurons` here) in a `TSeries-folder`, run:
```
python -m physion.imaging.suite2p.preprocessing -cf path-to/TSeries-folder -sk Interneurons # --remove_previous
# (presets organised in sections -- "registration", "detection", ... -- are suite2p >= 1.0 presets,
#  run with "--settings"; cell diameter 20um if not in the preset, as in the GUI)
```

You can view the available settings and script options with:
```
python -m physion.imaging.suite2p.preprocessing --help
```


## Notes on `suite2p`

- pay attention to `batch_size` for the registration process, it can easily saturate the memory of our computers
- doing simultaneous registration saturates the memory, delay them by some time...
- [15/01/2023] rigid-registration has a bug, only non-rigid works

## Preprocessing and analysis

The fluorescence variations "dF/F0" were computed as follows. "dF" was the raw fluorescence corrected by the neuropil. "F0" was the sliding raw fluorescence (not corrected by the neuropil): this setting prevents the few ROIs with weak intrinsic signals and high neuropil signal from getting a F0 close to 0, and thus potentially high "dF/F0" values. This setting leads to relatively low values for the "dF/F0" variations (compared to the setting where "F0" also has the neuropil subtraction).

The preprocessing step and some analysis are illustrated in the [demo notebooks](../../../notebooks) (e.g. [Calcium-Signal-Preprocessing.py](../../../notebooks/Calcium-Signal-Preprocessing.py)).

## Set the FOV coordinates on the window image

The position of the 2P field of view (FOV) can be shown on the window image of the mouse and on its visual areas:

| | column 1 | column 2 | column 3 |
|---|---|---|---|
| **top row** | window image + zero (yellow cross) + 2P FOV (square) | window image + visual areas + 2P FOV | – |
| **bottom row** | 2P mean image | 2P max projection | 2P mean image + ROIs |

(figure `figs/<recording>-FOV.svg` of the **Field of View** section of the recording pages, built by `Build-Notebook-Dataviz-for-All.py`, outside physion). The 2P images in the bottom row are rotated by 180°, so that they have the same orientation as the window image.

**Everything is read from the NWB file.** The plots are in [physion/dataviz/window.py](../dataviz/window.py), and the [Window-and-FOV.py](../../../notebooks/Window-and-FOV.py) notebook shows how to use them.

### Where the information comes from

| What | In the NWB | Who provides it |
|---|---|---|
| FOV position (µm, relative to the zero) | `imaging_plane.location` = `coords from 0-ref: (x=..., y=...)` (Bruker stage position) | automatic |
| FOV depth and size | `imaging_plane.description`, 2P image size × `grid_spacing` | automatic |
| Window images, retinotopic maps | `window` module, from the intrinsic session folder | automatic |
| Scale of the window image (µm/pixel) | `window` module, from `Height-of-Microscope-Camera-Image-in-mm` in the intrinsic `metadata.json` (default 2.7 mm) | automatic |
| Visual areas | `window` module, from `segmentation.npy` | **you: segmentation (step 1)** |
| Zero position in the window image | `window` module, from `reference-points.json` | **you: click it (step 2)** |

In the NWB, the window images are stored at half the camera resolution (`image_subsampling` = 2),
and all the pixel positions of the `window` module are in those stored images.

### What to do for each new mouse

#### 1. Segment the visual areas (once per intrinsic session)

In the [Retinotopic-Maps.py](../../../notebooks/Retinotopic-Maps.py) notebook:

1. Set `dataFolder` to the intrinsic session (`<dataset>/Processed/intrinsic_img/<day>/<time>`).
2. Adjust `segmentation_params` until the areas look right.
3. Optional: give names to the areas in `AREA_NAMES` (e.g. `{'patch02': 'V1'}`).
4. Run the **Save the segmentation** cell → `segmentation.npy` (and `segmentation.png` from the summary plot) in the session folder.

The intrinsic analysis GUI also saves `segmentation.npy` (its **save** button, after the segmentation, in the session folder where the segmentation was done).

#### 2. Click the zero (once per mouse, and each time the zero is set again)

`python -m physion` → **Assembling → FOV coordinates**:

1. **load intrinsic session**: the same session folder.
2. **load 2P zero image** (optional): a recording folder of that day. The 2P image of the zero
   (the subfolder containing `zero`, e.g. `SingleImage-...-zero227`) is shown on the right, to match the vessels.
   The day of this recording becomes the date of the new points.
3. **Left click** on the zero in the window image (right click: remove the nearest point).
   The points are named `1`, `2`, ...; names and dates can be changed in the table.
   All the points of a session are placed on the same window image: the points are saved relative to the image on which they were clicked.
4. **save** → `reference-points.json` in the session folder.

If the zero was set again later, add a new point with the date of that day:
each recording uses the **latest point dated on or before its day** (otherwise the first point).

#### 3. DataTable (optional columns)

| Sheet | Column | Example | When needed |
|---|---|---|---|
| `Subjects` | `intrinsic_session` | `2026_11_02/17-28-23` | when the mouse has several intrinsic sessions (otherwise found from the subject in `metadata.json`) |
| `Subjects` | `window-image` | `vasculature` | to use another image than the one of `reference-points.json` |
| `Recordings` | `reference_point` | `2` | to force another point than the one chosen by date |

The old `zero_px_x` / `zero_px_y` columns still work when there is no `reference-points.json`.
To convert them once: `python -m physion.assembling.add_window path\DataTable.xlsx --export-points`.

#### 4. Build the NWB files

- **New NWB files** built from the DataTable get the `window` module automatically.
- **Existing NWB files**, or after a new segmentation / new point:

  ```
  python -m physion.assembling.add_window path\DataTable.xlsx            # adds it where missing
  python -m physion.assembling.add_window path\DataTable.xlsx --force    # replaces it
  ```
  (each `--force` adds ~3 MB to the file: HDF5 does not free the replaced data, a rebuild does)

#### 5. Plot

See the [Window-and-FOV.py](../../../notebooks/Window-and-FOV.py) notebook, or build the dataviz notebook of the dataset with `Build-Notebook-Dataviz-for-All.py` (set `folder` to the dataset folder).

### In your own analysis

```python
from physion.analysis.read_NWB import Data
from physion.dataviz.window import show_window_with_FOV, show_window_with_areas

data = Data('...nwb')
window = data.load_window()   # dict: 'images', 'zero_px', 'um_per_px', 'maps', 'areas', 'areas_table', ...
show_window_with_areas(data, with_names=True)
```

### Calibration of the rig (once)

The square is placed correctly only if all of these are right:

| What | Setting | Status |
|---|---|---|
| Square size | from the NWB | reliable |
| Scale of the window image | `Height-of-Microscope-Camera-Image-in-mm` in the intrinsic `metadata.json` (default 2.7 mm) | **to check** |
| Zero position | your click (step 2) | depends on the click |
| Directions of the stage axes in the image | `STAGE_X_SIGN`, `STAGE_Y_SIGN` (+1 or −1) | **to check** |
| Rotation of the stage axes in the image | `STAGE_ANGLE_DEG` | **to check** (0 for now) |

These constants are at the top of [physion/dataviz/window.py](../dataviz/window.py). They are applied when plotting, so changing them needs no NWB rebuild.

How to check:

- **Blood vessels**: the large surface vessels must be at the same place in the 2P image and in the window image under the square.
  - The vessels are too big or too small: the scale (2.7 mm) is wrong.
  - The vessels are shifted: the zero point is wrong.
  - The vessels are mirrored or rotated: `STAGE_X_SIGN` / `STAGE_Y_SIGN` / `STAGE_ANGLE_DEG` are wrong.
  - Check first with the 2P image of the zero (at the surface, so the vessels are clear), then with a shallow recording far from the zero.
- **Directions of the axes**: move the stage by +500 µm in X, then in Y, and take one image each time.
  The image must move in the same direction as the square in the figure.
  The 2P images are displayed rotated by 180°: if the square is mirrored around the cross, try `STAGE_X_SIGN = STAGE_Y_SIGN = -1`.
- **Scale of the window image**: take one picture of a micrometer slide or a ruler with the intrinsic camera,
  and compare the real height of the image with the 2.7 mm of `metadata.json`.
- **Consistency**: recordings of the same mouse at different positions must put their squares on the vessels seen in their 2P images.

### Messages and what they mean

| Message | What to do |
|---|---|
| `no window imaging in the NWB file` | run `python -m physion.assembling.add_window path\DataTable.xlsx` |
| `no reference point (FOV coordinates GUI)` | click the zero (step 2), then `add_window ... --force` |
| `no segmentation (Retinotopic-Maps notebook)` | segment (step 1), then `add_window ... --force` |
| `no FOV coordinates in NWB` | old NWB without the stage position: rebuild the NWB with the current physion |
| `several intrinsic sessions ...` (when building) | set `intrinsic_session` in the `Subjects` sheet |
| `maps (...) and window image (...) have different aspect ratios` | the window image is not from the same camera as the maps: use a `vasculature*.tif` of the segmented session |
