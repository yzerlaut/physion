# general modules
import pynwb, os, sys, pathlib, itertools, warnings
import numpy as np
import matplotlib.pylab as plt

from physion.dataviz import tools as dv_tools
from physion.dataviz.imaging import *
from physion.dataviz.ephys import *

import matplotlib.patches as patches

def add_photodiode(data, tlim, ax,
                   fig_fraction_start=0., fig_fraction=1.,
                   subsampling=10,
                   color='#808080',
                   name='photodiode'):

    i1, i2 = dv_tools.convert_times_to_indices(*tlim, data.nwbfile.acquisition['Photodiode-Signal'])

    t = dv_tools.convert_index_to_time(range(i1,i2),
            data.nwbfile.acquisition['Photodiode-Signal'])[::subsampling]

    y = data.nwbfile.acquisition['Photodiode-Signal'].data[i1:i2][::subsampling]

    dv_tools.plot_scaled_signal(data,ax, t, y, tlim, 1e-5,
                                ax_fraction_extent=fig_fraction,
                                ax_fraction_start=fig_fraction_start,
                                color=color, scale_unit_string=' a.u.')

    dv_tools.add_name_annotation(data, ax, name, tlim,
            fig_fraction, fig_fraction_start, color=color)


def add_running(data, tlim, ax,
                   fig_fraction_start=0., fig_fraction=1., subsampling=2,
                   speed_scale_bar=1, # cm/s
                   scale_side='left',
                   color='#1f77b4', 
                   name='run. speed'):

    if not hasattr(data, 'running'):
        data.build_running()

    i1, i2 = dv_tools.convert_times_to_indices(*tlim,
                data.nwbfile.acquisition['Running-Speed'])

    x, y = data.t_running[i1:i2][::subsampling], data.running[i1:i2][::subsampling]

    dv_tools.plot_scaled_signal(data, ax, x, y,
                                tlim, speed_scale_bar,
                                ax_fraction_extent=fig_fraction,
                                ax_fraction_start=fig_fraction_start,
                                scale_side=scale_side,
                                color=color, scale_unit_string='%icm/s')

    dv_tools.add_name_annotation(data, ax, name, tlim,
            fig_fraction, fig_fraction_start, color=color)


def add_pupil(data, tlim, ax,
              fig_fraction_start=0., 
              fig_fraction=1., 
              subsampling=2,
              pupil_scale_bar = 0.2, # scale bar in mm
              scale_side='left',
              color='red', 
              name='pupil diam.'):

    i1, i2 = dv_tools.convert_times_to_indices(*tlim,
            data.nwbfile.processing['Pupil'].data_interfaces['cx'])

    if not hasattr(data, 'pupil_diameter'):
        data.build_pupil()

    x, y = data.t_pupil[i1:i2][::subsampling], data.pupil[i1:i2][::subsampling]

    dv_tools.plot_scaled_signal(data,ax, x, y, tlim, pupil_scale_bar,
                                ax_fraction_extent=fig_fraction,
                                ax_fraction_start=fig_fraction_start,
                                scale_side=scale_side,
                                color=color, scale_unit_string='%.1fmm')

    dv_tools.add_name_annotation(data, ax, name, tlim,
            fig_fraction, fig_fraction_start, color=color)


def add_gaze(data, tlim, ax,
            fig_fraction_start=0., 
            fig_fraction=1., 
            subsampling=2,
            gaze_scale_bar = 0.1, # scale bar in mm
            scale_side='left',
            color='#ff7f0e', name='gaze mov.'):

    if not hasattr(data, 'gaze'):
        data.build_gaze()

    i1, i2 = dv_tools.convert_times_to_indices(*tlim,
            data.nwbfile.processing['Pupil'].data_interfaces['cx'])

    x, y = data.t_gaze[i1:i2][::subsampling], data.gaze[i1:i2][::subsampling]

    dv_tools.plot_scaled_signal(data,ax, x, y, tlim, gaze_scale_bar,
                                ax_fraction_extent=fig_fraction,
                                ax_fraction_start=fig_fraction_start,
                                scale_side=scale_side,
                                color=color, scale_unit_string='%.1fmm')

    dv_tools.add_name_annotation(data, ax, name, tlim,
            fig_fraction, fig_fraction_start, color=color)


def add_facemotion(data, tlim, ax,
                   scale_side='left',
                   fig_fraction_start=0., fig_fraction=1., subsampling=2, 
                   color='#9467bd', 
                   name='facemotion'):

    if not hasattr(data, 'facemotion'):
        data.build_facemotion()

    i1, i2 = dv_tools.convert_times_to_indices(*tlim,
            data.nwbfile.processing['FaceMotion'].data_interfaces['face-motion'])

    x, y = data.t_facemotion[i1:i2][::subsampling], data.facemotion[i1:i2][::subsampling]

    dv_tools.plot_scaled_signal(data, ax, x, y, tlim, 1.,
                                ax_fraction_extent=fig_fraction,
                                ax_fraction_start=fig_fraction_start,
                                scale_side=scale_side,
                                color=color, scale_unit_string=' a.u.')

    dv_tools.add_name_annotation(data, ax, name, tlim,
            fig_fraction, fig_fraction_start, color=color)

def add_opto(data, tlim, ax,
             color='blue', alpha=0.1,
             name=None,
             **kwargs):
    """
    overlay of the periods of optogenetic stimulation over the whole plot
        (from the bottom to the top, no panel of its own, as add_visual_stim)
        periods: when the LED signal is on (see data.opto_periods)

    name: label at the top right (None: no label)
    kwargs: ignored (fig_fraction, subsampling, ... of older settings)
    """
    t_on, t_off = data.opto_periods()
    visible = (t_off>=tlim[0]) & (t_on<=tlim[1])

    for t0, t1 in zip(t_on[visible], t_off[visible]):
        ax.axvspan(max([t0, tlim[0]]), min([t1, tlim[1]]), ymin=0, ymax=1,
                   lw=0, alpha=alpha, color=color, zorder=0)

    if name is not None:
        ax.annotate(' '+name, (tlim[1], 1.), color=color, xycoords='data')


def add_intervals(data, tlim, ax,
                  tlims=[],
                  labels=None,
                  colors='tab:orange',
                  alphas=0.2,
                  fontsize=6,
                  label_y=1.06,
                  color=None, alpha=None,
                  **kwargs):
    """
    overlay of arbitrary time intervals over the whole plot
        (from the bottom to the top, no panel of its own, as add_opto)

        settings['intervals'] = {
            'tlims': [[10,20], [30,40], [50,60]],
            'labels': ['interval 1', 'interval 2', 'interval 3'],
            'colors': 'tab:orange',  # or a list: one color per interval
            'alphas': 0.5,           # or a list: one alpha per interval
        }

    tlims: list of [start, stop] times (s)
    labels: list of labels (one per interval, None or '' for no label),
            written above the plot, centered on the intervals (None: no labels)
    label_y: height of the labels (1: top of the plot)
    colors, alphas: a single value for all intervals or a list (one per interval)
    color, alpha: same as colors, alphas (single value)
    kwargs: ignored (e.g. fig_fraction)
    """
    n = len(tlims)

    def per_interval(value):
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value)!=n:
                raise ValueError(' %i values for %i intervals: %s' % (len(value), n, value))
            return list(value)
        return [value]*n

    colors = per_interval(colors if color is None else color)
    alphas = per_interval(alphas if alpha is None else alpha)
    labels = per_interval(labels)

    for (t0, t1), c, a, label in zip(tlims, colors, alphas, labels):
        if (t1>=tlim[0]) and (t0<=tlim[1]):
            t0, t1 = max([t0, tlim[0]]), min([t1, tlim[1]])
            ax.axvspan(t0, t1, ymin=0, ymax=1,
                       lw=0, alpha=a, color=c, zorder=0)
            if label:
                ax.annotate(label, (.5*(t0+t1), label_y), xycoords='data',
                            color=c, va='bottom', ha='center', fontsize=fontsize,
                            annotation_clip=False)


def add_visual_stim(data, tlim, ax,
                   size=0.1,
                   with_screen_inset=True,
                   color=None, alpha=0.1,
                   name=None,
                   fig_fraction_start=None, fig_fraction=None):
    """
    overlay of the periods of visual stimulation over the whole plot
        (from the bottom to the top, no panel of its own),
        and the stimulus pictures above the plot (with_screen_inset)

    name: label at the top right (None: no label)
    fig_fraction_start, fig_fraction: ignored (kept for older settings)
    """
    if color is None:
        color = dv_tools.default_color()

    if with_screen_inset and (data.visual_stim is None):
        try:
            data.build_visual_stim()
        except Exception as be:
            # e.g. protocol files not found --> only the stim intervals
            print(be)
            print(' [!!] visual stim could not be built, no stim pictures [!!]')
            with_screen_inset = False

    # cond = (data.nwbfile.stimulus['time_start_realigned'].data[:]>tlim[0]) &\
        # (data.nwbfile.stimulus['time_stop_realigned'].data[:]<tlim[1])

    cond = (data.nwbfile.stimulus['time_start_realigned'].data[:,0]<tlim[1]) &\
        (data.nwbfile.stimulus['time_stop_realigned'].data[:,0]>tlim[0])

    for i in np.arange(data.nwbfile.stimulus['time_start_realigned'].num_samples)[cond]:

        tstart = max([tlim[0], data.nwbfile.stimulus['time_start_realigned'].data[i,0]])
        tstop = min([tlim[1], data.nwbfile.stimulus['time_stop_realigned'].data[i,0]])
        ax.axvspan(tstart, tstop, ymin=0, ymax=1,
                   lw=0, alpha=alpha, color=color, zorder=0)

        if with_screen_inset:
            axi = ax.inset_axes([tstart, 1.01, (tstop-tstart), size],\
                                transform=ax.transData)
            axi.axis('equal')
            try:
                data.visual_stim.plot_stim_picture(i, ax=axi)
            except Exception as be:
                # e.g. stimulus images neither on disk nor in the NWB file
                #   --> no stim pictures, only the stim intervals
                axi.remove()
                warnings.warn(' stim picture could not be drawn, no stim pictures:\n%s' % be)
                with_screen_inset = False

    if name is not None:
        ax.annotate(' '+name, (tlim[1], 1.), color=color, xycoords='data')


def show_visual_stim(data, tlim,
                    Npanels=8):

    if data.visual_stim is None:
        data.init_visual_stim()

    fig, AX = plt.subplots(Npanels,1)

    label={'degree':20,
           'shift_factor':0.03,
           'lw':0.5, 'fontsize':7}

    for i, ti in enumerate(np.linspace(*tlim, Npanels)):
        iEp = data.find_episode_from_time(ti)
        tEp = data.nwbfile.stimulus['time_start_realigned'].data[iEp,0]
        if iEp>=0:
            data.visual_stim.show_frame(iEp, ax=AX[i],
                                        time_from_episode_start=ti-tEp,
                                        label=label)
        AX[i].set_title('%.1fs' % ti, fontsize=6)
        AX[i].axis('off')
        label=None

    return fig, AX


default_options = {
    'photodiode':{
        'color':'grey', 
        'fig_fraction':0.5, 
        'subsampling':100,
        },
    'opto':{ # overlay over the whole plot: no fig_fraction
        'color':'blue', 
        },
    'running':{
        'color':'#1f77b4',
        'fig_fraction':1, 
        'subsampling':10,
        },
    'facemotion':{
        'color':'purple',
        'fig_fraction':1, 
        'subsampling':10,
        },
    'gaze':{
        'color':'#ff7f0e',
        'fig_fraction':0.5, 
        'subsampling':10,
        },
    'pupil':{
        'color':'#d62728',
        'fig_fraction':1.4, 
        'subsampling':10,
        },
    'dFoF':{
        'color':'#2ca02c',
        'fig_fraction':4, 
        'subsampling':5,
        },
    'spikes':{
        'color':None, # default color of the style
        'fig_fraction':2, 
        },
    'rate':{
        'color':None, # same as the spikes: default color of the style
        'fig_fraction':1, 
        'smoothing':50e-3, # (s) gaussian smoothing of the rate
        },
    'LFP':{
        'color':'#2ca02c',
        'fig_fraction':2, 
        'subsampling':10,
        },
    'MUA':{
        'color':'#3b48cc',
        'fig_fraction':2, 
        'subsampling':10,
        },
    'pLFP':{ # not a modality: in the default settings if data.pLFP is built
        'color':'tab:brown',
        'fig_fraction':2, 
        'subsampling':10,
        },
    'spectrogram':{ # not a modality: in the default settings if LFP
        'key':'LFP',
        'channels':None, # None: all (selected) channels
        'freqs':np.linspace(0.5, 20, 20),
        'cmap':None,
        'smoothing':0, # (s) gaussian smoothing along time
        'fig_fraction':2, # as the spikes
        },
    'visual_stim':{ # overlay over the whole plot: no fig_fraction
        'color':None, # default color of the style
        },
}


# keys drawn over the whole plot (no panel of their own)
OVERLAYS = ['visual_stim', 'opto', 'intervals']


def find_default_plot_settings(data, 
                               keys=None,
                               subsampling_factor=1,
                               Nmax=7):
    """
    default plot settings (for plot) of the modalities of the datafile

    keys: list of the quantities to plot, e.g.
            ['LFP', 'pLFP', 'MUA', 'spikes', 'running', 'pupil'],
          None: all the modalities of the file (+ pLFP if built),
                with both the raster ("spikes") and the rate ("rate"),
                and the spectrogram of the LFP (just below the LFP)
        -- panels in the order of the list: first one at the top,
           "spikes": raster of the spikes, "rate": mean firing rate of the units,
           quantities not available in the file are skipped --
          None: panels in the default order (MODALITIES, from the bottom)
    subsampling_factor: multiplies the default "subsampling" of all the keys
        (e.g. 0.1: 10 times more points, 5: lighter plots of long recordings),
        rounded to an integer >= 1 (1 = all points)
    returns the settings for plot: first key = top panel
    """
    settings = {}

    available = data.available_modalities()
    if keys is not None:
        units = ('spikes' in keys) or ('rate' in keys)
        if units and data.has_spikes() and\
                ('firing' not in available):
            available.append('firing')
        for key in keys:
            if (key not in available) and\
                    (key not in ['spikes', 'rate', 'pLFP', 'spectrogram']):
                print(' [!!] "%s" not available, not plotted [!!]' % key)
        # (the single units, "firing" modality, give "spikes" and "rate")
        available = [key for key in available if\
                        (key in keys) or (key=='firing' and units)]

    for key in available:

        if key=='firing':
            # single units: raster of the spikes and mean firing rate
            #   (add_spikes and add_rate read the spike times in the file,
            #    nothing to build -- data.firing is not used)
            if (keys is None) or ('spikes' in keys):
                settings['spikes'] = dict(default_options['spikes'])
            if (keys is None) or ('rate' in keys):
                settings['rate'] = dict(default_options['rate'])
            continue

        if key not in default_options and\
                key not in ['rawFluo', 'neuropil', 'dFoF']:
            # no plotting function for this modality (yet)
            continue

        if not hasattr(data, key):
            getattr(data, 'build_%s' % key)()

        if key not in ['rawFluo', 'neuropil', 'dFoF']:

            # generic default plot options
            #   (a copy: plot() modifies the settings)
            settings[key] = dict(default_options[key])

        elif key=='dFoF':
            # 
            settings['CaImaging'] = dict(fig_fraction=4, 
                                        subsampling=1, 
                                        subquantity='dFoF', color='#2ca02c',
                                        roiIndices=np.sort(np.random.choice(np.arange(data.nROIs),
                                            np.min([Nmax, data.nROIs]), replace=False)))

            settings['CaImagingRaster'] = dict(fig_fraction=3, 
                                           subsampling=1, 
                                           roiIndices='all',
                                           normalization='per-line',
                                           subquantity='dF/F')

    # pLFP (not a modality of the file): if requested or if built
    if (keys is None and hasattr(data, 'pLFP')) or\
            (keys is not None and 'pLFP' in keys):
        if not data.has_LFP():
            print(' [!!] "pLFP" not available (no LFP), not plotted [!!]')
        else:
            if not hasattr(data, 'pLFP'):
                data.build_pLFP()
            # just after the LFP
            order = list(settings.keys())
            i = order.index('LFP')+1 if 'LFP' in order else len(order)
            order.insert(i, 'pLFP')
            settings['pLFP'] = dict(default_options['pLFP'])
            settings = {k:settings[k] for k in order}

    # spectrogram of the LFP (not a modality of the file):
    #    if requested, or by default (just below the LFP)
    if (keys is None) or ('spectrogram' in keys):
        if data.has_LFP():
            order = list(settings.keys())
            i = order.index('LFP') if 'LFP' in order else len(order)
            order.insert(i, 'spectrogram')
            settings['spectrogram'] = dict(default_options['spectrogram'])
            settings = {k:settings[k] for k in order}
        elif keys is not None:
            print(' [!!] "spectrogram" not available (no LFP), not plotted [!!]')

    if keys is not None:
        # order of the list (first key = top panel)
        panels = {'dFoF':['CaImaging', 'CaImagingRaster']}
        order = []
        for key in keys:
            for panel in panels.get(key, [key]):
                if (panel in settings) and (panel not in order):
                    order.append(panel)
        settings = {k:settings[k] for k in order}
    else:
        # built from the bottom panel up (MODALITIES order) -> top first
        settings = dict(reversed(list(settings.items())))

    # subsampling: integer >= 1 (None: automatic, e.g. spectrogram)
    for key in settings:
        if settings[key].get('subsampling', None) is not None:
            settings[key]['subsampling'] = \
                max([1, int(round(settings[key]['subsampling']*subsampling_factor))])

    return settings


def panels_layout(settings, bottom_up=False):
    """
    copy of the settings with the vertical position of the panels
        ("fig_fraction_start" and "fig_fraction", in fraction of the plot height)

    panels: all keys but the overlays (OVERLAYS), stacked from the top
        (first key = top panel, bottom_up=True: first key = bottom panel),
        with the default size of the key if no "fig_fraction" is given
        (sizes relative to each other)
    """
    settings = {key:dict(settings[key]) for key in settings}

    panels = [key for key in settings if key not in OVERLAYS]
    if not bottom_up:
        panels = panels[::-1] # (positions computed from the bottom)
    for key in panels:
        if 'fig_fraction' not in settings[key]:
            settings[key]['fig_fraction'] = \
                default_options[key]['fig_fraction'] if key in default_options else 1

    fig_fraction_full, fstart = \
            np.sum([settings[key]['fig_fraction'] for key in panels]), 0

    for key in panels:
        settings[key]['fig_fraction_start'] = fstart
        settings[key]['fig_fraction'] = settings[key]['fig_fraction']/fig_fraction_full
        fstart += settings[key]['fig_fraction']

    return settings


def split_axes(ax, durations, wspace=0.02):
    """
    replaces the axes "ax" by axes side by side, of widths proportional
        to "durations" (same time scale), separated by "wspace"
        (in fraction of the width of "ax")
    """
    fig, pos = ax.figure, ax.get_position()
    ax.remove()
    space = wspace*pos.width
    width = pos.width-space*(len(durations)-1)
    AX, x = [], pos.x0
    for duration in durations:
        w = width*duration/np.sum(durations)
        AX.append(fig.add_axes([x, pos.y0, w, pos.height]))
        x += w+space
    return AX


def plot_window(data, tlim, ax, settings, scales=None):
    """
    draws the quantities of the settings (positioned with panels_layout)
        over the time window "tlim" in the axes "ax":
        calls add_<key>(data, tlim, ax, **settings[key]) for each key

    scales: shared scales (see dv_tools.shared_scales), None: not shared
    """
    for key in settings:
        if scales is not None:
            scales.set_panel(key)
        globals()['add_%s' % key](data=data, tlim=tlim, ax=ax, **settings[key])


def add_time_bar(ax, tlim, Tbar):
    """ time scale bar, at the top left of the plot """
    color = dv_tools.default_color()
    ax.plot([dv_tools.shifted_start(tlim), dv_tools.shifted_start(tlim)+Tbar],
            [1.,1.], lw=1, color=color)
    ax.annotate((' %is' % Tbar if Tbar>=1 else  '%.1fs' % Tbar) ,
                [dv_tools.shifted_start(tlim), 1.02], color=color)


def plot(data,
         tlim=[0,100],
         settings = {},
         fig_args=dict(ax_scale=(2.5,4),right=2.,bottom=.5,left=.5),
         Tbar=0., zoom_area=None,
         ax=None, 
         grey=False, 
         black=False, 
         grey_co=[], 
         black_co=[],
         bottom_up=False,
         wspace=0.02):
    """
    raw data plot: one panel per key of "settings" (see default_options)
        panels stacked from the top: the first key of the settings is the top panel
        (bottom_up=True: the first key is the bottom panel, former convention)
        overlays (OVERLAYS: "visual_stim", "opto", "intervals") have no panel

    tlim: a time window [t0, t1]
          or a list of time windows [[t0, t1], [t2, t3], ...]:
            plotted from left to right, as many plots side by side,
            with the same scales for all the quantities:
              - same time scale: widths proportional to the durations
              - same amplitude scales (min and max over all the windows,
                see dv_tools.shared_scales) and color ranges
              - scale bars and labels on the left of the first window
                and on the right of the last one, time bar on the first one
    ax: axes (a list of axes, one per window, or one axes split between the windows)
    wspace: space between the windows (in fraction of the full width)
    Tbar: time scale bar (s), 0: about 1/30 of the full duration

    returns fig, ax  (fig, AX: the list of axes, for a list of windows)
    """
    several = (np.ndim(tlim)==2)
    TLIMS = [list(t) for t in tlim] if several else [list(tlim)]

    # figure and axes (one per window)
    if ax is None:
        fig, ax = pt.figure(**fig_args)
    else:
        fig = None
    if isinstance(ax, (list, tuple, np.ndarray)):
        AX = list(ax)
        if len(AX)!=len(TLIMS):
            raise ValueError(' %i axes for %i time windows ' % (len(AX), len(TLIMS)))
    elif len(TLIMS)>1:
        AX = split_axes(ax, [t[1]-t[0] for t in TLIMS], wspace=wspace)
    else:
        AX = [ax]

    settings = panels_layout(settings, bottom_up=bottom_up)

    if len(TLIMS)==1:
        plot_window(data, TLIMS[0], AX[0], settings)
    else:
        with dv_tools.shared_scales() as scales:
            for tlim, ax in zip(TLIMS, AX):
                plot_window(data, tlim, ax, settings, scales=scales)
            scales.flush()
        # scale bars and labels only on the sides of the whole plot
        for i, (tlim, ax) in enumerate(zip(TLIMS, AX)):
            if i>0:
                dv_tools.remove_side_elements(ax, tlim, 'left')
            if i<len(TLIMS)-1:
                dv_tools.remove_side_elements(ax, tlim, 'right')

    # time scale bar (on the first window)
    if Tbar==0.:
        Tbar = np.max([int(np.sum([t[1]-t[0] for t in TLIMS])/30.), 1])
    add_time_bar(AX[0], TLIMS[0], Tbar)

    for tlim, ax in zip(TLIMS, AX):

        ax.axis('off')
        ax.set_xlim([dv_tools.shifted_start(tlim)-0.01*(tlim[1]-tlim[0]),
                     tlim[1]+0.01*(tlim[1]-tlim[0])])
        ax.set_ylim([-0.05,1.05])

        if black:
            ax.axvspan(black_co[0], black_co[1], color='gray', zorder=1)

        if grey:
            ax.axvspan(grey_co[0], grey_co[1], color='lightgrey', zorder=1)

        if zoom_area is not None:
            #outline is more clear
            if isinstance(zoom_area[0], (list, tuple)):  # multiple regions
                zoom_regions = zoom_area
            else:  # single region
                zoom_regions = [zoom_area]

            for zr in zoom_regions:
                rect = patches.Rectangle((zr[0], 0),    # bottom-left corner (x,y)
                                        zr[1]-zr[0], # width
                                        1,                  # height
                                        linewidth=1.5,
                                        edgecolor='white',#edgecolor='black',
                                        facecolor='none', 
                                        zorder=3)
                ax.add_patch(rect)

    return fig, (AX if several else AX[0])
