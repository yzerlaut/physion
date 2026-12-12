"""
2P field of view on the window image and on the visual areas

everything comes from the NWB file:
    - window image, reference point (zero), scale, visual areas: "window" module
            (physion.assembling.add_window, read with `data.load_window()`)
    - FOV position (stage coordinates relative to the zero), depth, pixel size: imaging plane
            (physion.assembling.add_ophys)

    usage:
        from physion.dataviz.window import show_window_with_FOV, show_window_with_areas
        show_window_with_FOV(data, ax=AX[0])
        show_window_with_areas(data, ax=AX[1])
"""
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# --- rig calibration (TO CALIBRATE: move the stage along +X and +Y and check in the image) ---
#   stage axes -> window image axes
STAGE_X_SIGN = 1
STAGE_Y_SIGN = 1
STAGE_ANGLE_DEG = 0.

# colors of the visual areas by visual field sign (as in the segmentation figures)
AREA_COLORS = {1: 'tab:red', -1: 'tab:blue', 0: 'grey'}

# size of the window image in the figures (keeps the .svg small; positions are not affected)
DISPLAY_MAX_PX = 600


#####################################################
###       FOV position and size (imaging plane)   ###
#####################################################

def get_FOV_position(data):
    """
    stage position of the FOV relative to the zero landmark, in um
        -> (x, y), None if not stored in the file (older files: location='V1')
    """
    for plane in data.nwbfile.imaging_planes.values():
        m = re.search(r'x=\s*([-\d.eE+]+)\s*,\s*y=\s*([-\d.eE+]+)', plane.location)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None


def get_FOV_depth(data):
    """ depth of the imaging plane (um), None if not found """
    for plane in data.nwbfile.imaging_planes.values():
        m = re.search(r'Depth=\s*([-\d.]+)', plane.description)
        if m:
            return float(m.group(1))
    return None


def get_FOV_size(data, key='meanImg'):
    """ size of the FOV in um: (width, height) """
    img = data.nwbfile.processing['ophys'].data_interfaces['Backgrounds_0'].images[key][:]
    plane = list(data.nwbfile.imaging_planes.values())[0]
    # grid_spacing = (um/px along Y, um/px along X)
    dy, dx = np.array(plane.grid_spacing[:2], dtype=float)
    return img.shape[1]*dx, img.shape[0]*dy


def stage_to_image(xy_um, zero_px, um_per_px,
                   x_sign=None, y_sign=None, angle_deg=None):
    """ stage coordinates (um, relative to the zero) -> window image pixels """
    x_sign = STAGE_X_SIGN if x_sign is None else x_sign
    y_sign = STAGE_Y_SIGN if y_sign is None else y_sign
    angle = np.deg2rad(STAGE_ANGLE_DEG if angle_deg is None else angle_deg)
    xy = np.atleast_2d(xy_um).astype(float)*[x_sign, y_sign]
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]])
    return np.array(zero_px)+(xy@R.T)/um_per_px


#####################################################
###       plots                                    ###
#####################################################

def normalize_image(img, percentiles=(1, 99.5)):
    """ greyscale image in [0,1], contrast from the percentiles """
    img = np.asarray(img, dtype=float)
    if img.ndim==3:
        img = img[:, :, :3].mean(axis=2)
    vmin, vmax = np.percentile(img, percentiles)
    return np.clip((img-vmin)/max(vmax-vmin, 1e-12), 0, 1)


def imshow_window(ax, img, max_px=DISPLAY_MAX_PX):
    """
    window image, subsampled for display, in the pixel coordinates of the stored image
        (so that the zero, the FOV and the areas stay at the right place)
    """
    img = normalize_image(img)
    H, W = img.shape
    f = max(1, int(np.ceil(max(H, W)/max_px)))
    ax.imshow(img[::f, ::f], cmap='gray', vmin=0, vmax=1, interpolation='none',
              extent=[-0.5, W-0.5, H-0.5, -0.5])
    ax.set_xlim(-0.5, W-0.5); ax.set_ylim(H-0.5, -0.5)


def _window_or_message(data, ax):
    """ window dict of the file, or a message on the axis (and None) """
    window = data.load_window()
    if window is None:
        ax.annotate('no window imaging in the NWB file\n(python -m physion.assembling.add_window)',
                    (0.5, 0.5), ha='center', va='center', xycoords='axes fraction', fontsize=7)
        ax.axis('off')
    return window


def draw_FOV(data, window, ax, color='green', lw=1.5, with_zero=True):
    """
    FOV outline (and zero landmark) on an axis showing the window image
        -> returns a text for the title
    """
    if window['zero_px'] is None:
        return '\nno reference point (FOV coordinates GUI)'
    fov_xy = get_FOV_position(data)
    if fov_xy is None:
        return '\nno FOV coordinates in NWB'
    if with_zero:
        ax.plot(*window['zero_px'], '+', color='yellow', ms=8, mew=1.5)
    w, h = get_FOV_size(data)
    corners = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]])+fov_xy
    ax.add_patch(Polygon(stage_to_image(corners, window['zero_px'], window['um_per_px']),
                         closed=True, fill=False, edgecolor=color, lw=lw))
    depth = get_FOV_depth(data)
    z = ', z=%.0f' % depth if depth is not None else ''
    return '\nFOV\n (x=%.0f, y=%.0f%s)um' % (fov_xy[0], fov_xy[1], z)


def show_window_with_FOV(data, ax=None, color='green', lw=1.5,
                         with_zero=True, with_FOV=True, with_title=True):
    """
    window image of the mouse with the FOV outline (and the zero landmark)
        -> returns the window dict (None if not in the file)
    """
    if ax is None:
        fig, ax = plt.subplots(1)
    window = _window_or_message(data, ax)
    if window is None:
        return None

    imshow_window(ax, window['images'][window['reference_image']])
    ax.axis('off')
    title = ''
    if with_FOV:
        title += draw_FOV(data, window, ax, color=color, lw=lw, with_zero=with_zero)
    if with_title:
        ax.set_title(title, fontsize=7)
    return window


def show_window_with_areas(data, ax=None, color='green', lw=1.5,
                           alpha=0.3, with_names=False,
                           with_zero=True, with_FOV=True, with_title=True):
    """
    window image with the visual areas, and the FOV outline on top
        -> returns the window dict (None if not in the file)
    """
    if ax is None:
        fig, ax = plt.subplots(1)
    window = _window_or_message(data, ax)
    if window is None:
        return None

    img = window['images'][window['reference_image']]
    imshow_window(ax, img)
    ax.axis('off')
    title = 'map\n (%s)' % window['intrinsic_session']

    if window['areas'] is None:
        title += '\nno segmentation (Retinotopic-Maps notebook)'
    else:
        H, W = img.shape[:2]
        # the maps cover the window image, at a lower resolution -> stretched over it
        extent = [-0.5, W-0.5, H-0.5, -0.5]
        labels = window['areas']
        Hm, Wm = labels.shape
        if abs(Hm/Wm-H/W)>0.02*H/W:
            print(' [!!] maps (%ix%i) and window image (%ix%i) have different aspect ratios [!!]' %\
                    (Hm, Wm, H, W))
        for _, area in window['areas_table'].iterrows():
            mask = np.array(labels==area['label'], dtype=float)
            c = AREA_COLORS.get(int(area['sign']), 'grey')
            # vector fill (not an image layer: stays visible in the .svg)
            ax.contourf(mask, levels=[0.5, 1.5], colors=[c], alpha=alpha,
                        extent=extent, origin='upper')
            ax.contour(mask, levels=[0.5], colors=[c], linewidths=0.8,
                       extent=extent, origin='upper')
            if with_names and mask.sum()>0:
                iy, ix = np.argwhere(mask>0).mean(axis=0)
                ax.annotate(area['area_name'], ((ix+0.5)*W/Wm-0.5, (iy+0.5)*H/Hm-0.5),
                            color='w', fontsize=6, ha='center', va='center')
        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])

    if with_FOV:
        draw_FOV(data, window, ax, color=color, lw=lw, with_zero=with_zero)
    if with_title:
        ax.set_title(title, fontsize=7)
    return window
