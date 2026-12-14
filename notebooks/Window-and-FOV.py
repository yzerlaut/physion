# %% [markdown]
# # Window Imaging and 2P Field of View
#
# Position of the 2P field of view (FOV) on the window image of the mouse, on its retinotopic
# maps and on its visual areas (`physion.dataviz.window`).
#
# Everything is read from the NWB file:
#
# - the **"window" module**: window images, retinotopic maps, visual areas (segmentation) and the
#   reference point ("zero") of the stage coordinates, from the intrinsic imaging session of the
#   mouse. It is added to existing NWB files with:
#   ```
#   python -m physion.assembling.add_window path/to/DataTable.xlsx
#   ```
#   (see `physion/assembling/add_window.py` for the files and the DataTable columns it uses)
# - the **imaging plane** (written by `add_ophys`): FOV position in stage coordinates relative to
#   the zero, depth and pixel size
#
# Files without a window module (or without a reference point / FOV coordinates) are plotted with
# a message instead of failing.

# %%
# general python modules for scientific analysis
import sys, os
import numpy as np

sys.path += ['../src'] # add src code directory for physion
import physion.utils.plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles
import physion.dataviz.window as win
from physion.dataviz.window import show_window_with_FOV, show_window_with_areas,\
        draw_FOV, get_FOV_position, get_FOV_depth, get_FOV_size

# %%
# a datafile with a "window" module
folder = os.path.join(os.path.expanduser('~'), 'DATA', 'physion_Demo-Datasets',
                      'SST-WT-opto', 'NWBs')
filename = os.path.join(folder,'2026_11_18-12-18-45.nwb')

data = Data(filename, verbose=False)

# %% [markdown]
# ## Content of the window module
#
# `data.load_window()` returns a dictionary (`None` if the file has no window module).
# All positions are in pixels of the stored window images (subsampled from the camera images by
# `image_subsampling`), `um_per_px` converts them to microns.

# %%
window = data.load_window()

for key in ['intrinsic_session', 'reference_image', 'reference_point', 'zero_px',
            'um_per_px', 'image_height_mm', 'image_subsampling']:
    print('%20s : %s' % (key, window[key]))
print('%20s : %s' % ('images', {k: v.shape for k, v in window['images'].items()}))
print('%20s : %s' % ('maps', list(window['maps'])))
print('%20s : %s' % ('areas', None if window['areas_table'] is None else\
                                list(window['areas_table']['area_name'])))
print('\nreference points of the session:')
print(window['reference_points'])

# %% [markdown]
# The FOV itself is described by the imaging plane of the 2P recording:

# %%
print('FOV position (um, stage coordinates relative to the zero):', get_FOV_position(data))
print('FOV depth (um):', get_FOV_depth(data))
print('FOV size (um, width x height): %.0f x %.0f' % get_FOV_size(data))

# %% [markdown]
# ## FOV on the window image and on the visual areas
#
# - yellow cross: reference point (zero of the stage coordinates)
# - green square: FOV outline, at its stage position and with its size in microns
# - right: visual areas of the segmentation (red / blue: visual field sign), if the intrinsic
#   session was segmented (Retinotopic-Maps notebook), otherwise a message in the title

# %%
fig, AX = pt.figure(axes=(2,1), ax_scale=(2,2.5), wspace=0.3)

show_window_with_FOV(data, ax=AX[0])
show_window_with_areas(data, ax=AX[1], with_names=True)

# %% [markdown]
# ### Display options
#
# `color`, `lw`: FOV outline, `with_zero`: reference point, `with_FOV`, `with_title`,
# and for the areas: `alpha` (fill), `with_names` (area names at their center)

# %%
fig, AX = pt.figure(axes=(3,1), ax_scale=(1.6,2), wspace=0.2)

show_window_with_FOV(data, ax=AX[0], color='tab:orange', lw=3)
show_window_with_FOV(data, ax=AX[1], with_zero=False, with_title=False)
show_window_with_FOV(data, ax=AX[2], with_FOV=False)
for ax, label in zip(AX, ['color, lw', 'no zero, no title', 'no FOV']):
    ax.annotate(label, (0.5, -0.05), xycoords='axes fraction', ha='center', va='top', fontsize=7)

# %% [markdown]
# ## FOV on the retinotopic maps
#
# The maps cover the window image at a lower resolution: they are stretched over the window image
# pixels (`extent`), so that the FOV outline can be drawn on top of them.

# %%
H, W = window['images'][window['reference_image']].shape[:2]
extent = [-0.5, W-0.5, H-0.5, -0.5]

maps = [m for m in ['azimuth-retinotopy', 'altitude-retinotopy',
                    'azimuth-power', 'altitude-power'] if m in window['maps']]
fig, AX = pt.figure(axes=(len(maps),1), ax_scale=(1.4,1.8), wspace=0.4)

for ax, name in zip(np.atleast_1d(AX), maps):
    im = ax.imshow(window['maps'][name], extent=extent,
                   cmap='hsv' if 'retinotopy' in name else 'viridis')
    draw_FOV(data, window, ax, color='k')
    fig.colorbar(im, ax=ax, shrink=0.6)
    ax.set_title(name, fontsize=7)
    ax.axis('off')

# %% [markdown]
# ## All the recordings of a mouse on its window image
#
# The FOVs of all the recordings of a folder, one window image per mouse
# (recordings without window module or without FOV coordinates are listed and skipped).

# %%
DATA = [Data(f, verbose=False)\
            for f in scan_folder_for_NWBfiles(folder, add_filenames_on_script=False)['files']]

subjects = {}
for d in DATA:
    if (d.load_window() is None) or (get_FOV_position(d) is None):
        print(' [!!] %s: no window module or no FOV coordinates, skipped' % d.filename)
        continue
    subjects.setdefault(d.nwbfile.subject.subject_id, []).append(d)

fig, AX = pt.figure(axes=(len(subjects),1), ax_scale=(2,2.5), wspace=0.3)

for ax, (subject, data_s) in zip(np.atleast_1d(AX), subjects.items()):
    show_window_with_FOV(data_s[0], ax=ax, with_FOV=False, with_title=False)
    for i, d in enumerate(data_s):
        color = pt.plt.cm.tab10(i)
        draw_FOV(d, d.load_window(), ax, color=color, with_zero=(i==0))
        depth = get_FOV_depth(d)
        ax.annotate(i*'\n'+'%s (z=%s um)' % (os.path.basename(d.filename).replace('.nwb', ''),
                                             '%.0f' % depth if depth is not None else '?'),
                    (1.02, 1.), xycoords='axes fraction', va='top', fontsize=6, color=color)
    ax.set_title('mouse %s' % subject, fontsize=8)

# %% [markdown]
# ## Rig calibration: stage axes -> window image axes
#
# The FOV is placed with `stage_to_image`, using three rig constants of `physion.dataviz.window`:
#
# - `STAGE_X_SIGN`, `STAGE_Y_SIGN`: direction of the stage +X / +Y axes in the window image
# - `STAGE_ANGLE_DEG`: rotation between the stage axes and the image axes
#
# To calibrate: image a landmark (e.g. a blood vessel junction) at two stage positions along +X
# (then +Y), and check in which direction it moves in the window image. The panels below show
# where the FOV would be drawn with each combination of signs, for the recording whose FOV is the
# farthest from the zero (the effect of the signs grows with the distance to the zero).
# A combination that puts the FOV outside the window image (no FOV visible) can be excluded.

# %%
d = max([d for data_s in subjects.values() for d in data_s],
        key=lambda d: np.hypot(*get_FOV_position(d)))
print('%s, FOV at (x=%.0f, y=%.0f) um' % ((os.path.basename(d.filename),)+get_FOV_position(d)))

fig, AX = pt.figure(axes=(4,1), ax_scale=(1.4,1.8), wspace=0.15)

defaults = (win.STAGE_X_SIGN, win.STAGE_Y_SIGN, win.STAGE_ANGLE_DEG)
try:
    for ax, (sx, sy) in zip(AX, [(1, 1), (-1, 1), (1, -1), (-1, -1)]):
        win.STAGE_X_SIGN, win.STAGE_Y_SIGN = sx, sy
        show_window_with_FOV(d, ax=ax, with_title=False)
        ax.set_title('X sign=%+i, Y sign=%+i%s' % (sx, sy,
                     '\n(current)' if (sx, sy)==defaults[:2] else ''), fontsize=7)
finally:
    win.STAGE_X_SIGN, win.STAGE_Y_SIGN, win.STAGE_ANGLE_DEG = defaults

# %%
