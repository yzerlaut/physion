import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

import physion.utils.plot_tools as pt
from physion.dataviz import tools as dv_tools
from physion.utils.wavelet import my_cwt, Morlet_Wavelet_Decay

def contact_position(data, i):
    """ position of the contact on the probe (um), "x", "y" in former files """
    elecs = data.nwbfile.electrodes
    if 'rel_y' in elecs.colnames:
        return elecs['rel_x'][i], elecs['rel_y'][i]
    else:
        return elecs['x'][i], elecs['y'][i]

def find_center_channel(data, unit_id):
    return np.argmax(np.std(data.spikeWaveforms[:,:,unit_id],axis=0))

def show_waveforms(data, 
                  unit_id=0,
                  channels_around=5,
                  x_shift_factor=3,
                  y_shift_factor=.4,
                  ax=None,
                  ax_scale=(1.,2.5),
                  color=None):
    """
    deals with the fact that you can have dead channels
    it uses the x,y of good channels to plot the waveforms

    use the shift_factors to move the panels in x and y
    """
    n = find_center_channel(data, unit_id)

    x0, y0 = contact_position(data, n)

    if ax is None:
        fig, ax = pt.figure(ax_scale=ax_scale)
    else:
        fig = None
    ax.axis('off')
    for i in np.clip(\
            np.arange(n-channels_around, n+channels_around-1),
            0, len(data.nwbfile.electrodes)-1):

        x, y = contact_position(data, i)

        t = (x-x0)*x_shift_factor+\
            np.arange(data.spikeWaveforms.shape[0])
        wf = data.spikeWaveforms[:,i,unit_id]+\
            (y-y0)*y_shift_factor
        pt.plot(t, wf, ax=ax, no_set=True, color=color)
        pt.annotate(ax, 'ch.%i' % i,
                    ((x-x0)*x_shift_factor,
                        (y-y0)*y_shift_factor),
                    xycoords='data',
                    ha='right', fontsize=4,
                    color=color)

    pt.draw_bar_scales(ax,
                       loc='top-right',
                    Xbar=30, Xbar_label='1ms',
                    Ybar=2, Ybar_label='2$\\mu$V',
                    color=color)
    return fig, ax 

def add_spikes(data, tlim, ax,
            fig_fraction_start=0., fig_fraction=1., color=None,
            ms=0.2,
            name='spikes'):
    """
    raster of the spikes of the selected units (data.selected_units),
        units ordered by depth (top of the probe at the top)
        if the depths are available (spike waveforms), by unit index otherwise

    the raster is rasterized (for light vector graphics with many spikes)
    """
    if color is None:
        color = dv_tools.default_color()

    units = data.selected_units

    if not hasattr(data, 'depth_units'):
        data.build_depth_units()
    if data.depth_units is not None:
        order = np.argsort(np.argsort(data.depth_units)) # rank of the depth
    else:
        order = np.arange(len(units))

    T, Y = [], []
    for i, unit in enumerate(units):
        spikes = np.array(data.nwbfile.units['spike_times'][unit])
        spikes = spikes[(spikes>=tlim[0]) & (spikes<=tlim[1])]
        T.append(spikes)
        # top unit (shallowest) at the top
        Y.append(np.ones(len(spikes))*(len(units)-1-order[i]))
    T, Y = np.concatenate(T), np.concatenate(Y)

    ax.plot(T, fig_fraction_start+(Y+.5)*fig_fraction/len(units),
            'o', ms=ms, mew=0, color=color, rasterized=True)

    ax.annotate('%i units' % len(units),
                (dv_tools.shifted_start(tlim), fig_fraction_start+fig_fraction/2.),
                xycoords='data', color=color, va='center', ha='right',
                rotation=90, fontsize=7)

    dv_tools.add_name_annotation(data, ax, name, tlim,
            fig_fraction, fig_fraction_start, color=color)


def add_rate(data, tlim, ax,
               fig_fraction_start=0., fig_fraction=1.,
               dt=10e-3,
               smoothing=50e-3,
               scale=2,
               color=None,
               scale_side='left',
               name='rate'):
    """
    mean firing rate (Hz) over the selected units (data.selected_units)
        (not data.firing: computed from the spike times, within tlim)

    from the spike times of the file: histogram in bins of "dt" (s),
        gaussian smoothing of width "smoothing" (s, 0: none)
    scale: scale bar (in Hz)
    """
    if color is None:
        color = dv_tools.default_color()

    units = data.selected_units
    edges = np.arange(tlim[0], tlim[1]+dt, dt)
    t = .5*(edges[1:]+edges[:-1])

    counts = np.zeros(len(t))
    for unit in units:
        spikes = np.array(data.nwbfile.units['spike_times'][unit])
        counts += np.histogram(spikes, bins=edges)[0]
    rate = counts/max([len(units), 1])/dt # Hz, mean over units

    if smoothing>0:
        rate = gaussian_filter1d(rate, smoothing/dt, mode='nearest')

    dv_tools.plot_scaled_signal(data, ax, t, rate, tlim, scale,
                                ax_fraction_extent=fig_fraction,
                                ax_fraction_start=fig_fraction_start,
                                color=color,
                                scale_side=scale_side,
                                scale_unit_string='%.0fHz')

    # name on the right (as "spikes"): the panel is too thin
    #   for a rotated name next to the scale bar
    dv_tools.add_name_annotation(data, ax, name,
            tlim, fig_fraction, fig_fraction_start, color=color)


def plot_depth_bands(data, ax, t, signals, rows, depths, tlim, name,
                     fig_fraction_start=0., fig_fraction=1.,
                     vicinity_factor=1.2,
                     smoothing=5,
                     scale=20,
                     color='tab:blue',
                     nTraces=4,
                     scale_side='left'):
    """
    signals (time, channels) of the channels at "rows" of the electrodes table,
        averaged over "nTraces" groups of neighboring channels
        (ordered by depth, top of the probe at the top)

    depths: depth of the channels (um), None if not available
    smoothing: Gaussian smoothing (in samples)
    scale: scale bar (in uV)
    """
    if depths is not None:
        order = np.argsort(depths)
        signals, rows, depths = signals[:,order], rows[order], depths[order]

    groups = np.array_split(np.arange(len(rows)), nTraces)

    for n, group in enumerate(groups):

        # first group (top) at the top
        ypos = (nTraces-1-n)*fig_fraction/nTraces+\
                fig_fraction_start # bottom position

        y = gaussian_filter1d(signals[:,group].mean(axis=-1),
                              smoothing+1e-6)

        dv_tools.plot_scaled_signal(data, ax, t, y, tlim, scale,
                            ax_fraction_extent=vicinity_factor*fig_fraction/nTraces,
                            ax_fraction_start=ypos,
                            color=color,
                            scale_side=scale_side,
                            scale_unit_string=('%.0f$\\mu$V' if (n==nTraces-1) else ' '))

        # depth range of the group (or channel rows)
        if depths is not None:
            label = '%.0f-%.0f$\\mu$m' % (depths[group[0]], depths[group[-1]])
        else:
            label = 'ch.%i-%i' % (rows[group[0]], rows[group[-1]])
        ax.annotate(' '+label, (tlim[1], ypos+fig_fraction/nTraces/2.),
                    xycoords='data', color=color, va='center', fontsize=6)

    # (trailing new line: the rotated name away from the scale bars)
    dv_tools.add_name_annotation(data, ax, name+'\n',
            tlim, fig_fraction, fig_fraction_start, color=color,
            rotation=90, side='left')


def add_electrical_series(data, key, tlim, ax,
                          fig_fraction_start=0., fig_fraction=1., 
                          vicinity_factor=1.2, 
                          smoothing=5,
                          subsampling=2, 
                          scale=20,
                          color='tab:blue',
                          nTraces=4,
                          scale_side='left',
                          name=None):
    """
    electrical series "key" ("LFP" or "MUA") of the selected channels, 
        averaged over "nTraces" groups of neighboring channels 
        (ordered by depth, top of the probe at the top)

    read from the file (does not need data.LFP / data.MUA to be built)

    smoothing: Gaussian smoothing (in samples, after subsampling)
    scale: scale bar (in uV)
    """
    series = data.nwbfile.processing[key].data_interfaces[key]

    i1, i2 = dv_tools.convert_times_to_indices(*tlim, series)

    t = dv_tools.convert_index_to_time(range(i1,i2), series)[::subsampling]

    # channels of the selection
    indices, rows = data.selected_series_channels(key)
    depths = data.depth_of_electrodes(rows, key)

    # subsampled reading of all the channels (h5 file), then the selected ones
    signals = series.data[i1:i2:subsampling][:,indices]

    plot_depth_bands(data, ax, t, signals, rows, depths, tlim,
                     key if name is None else name,
                     fig_fraction_start=fig_fraction_start,
                     fig_fraction=fig_fraction,
                     vicinity_factor=vicinity_factor,
                     smoothing=smoothing, scale=scale, color=color,
                     nTraces=nTraces, scale_side=scale_side)


def add_MUA(data, tlim, ax,
            fig_fraction_start=0., fig_fraction=1., 
            vicinity_factor=1.2, 
            smoothing=5,
            subsampling=2, 
            scale=20,
            color='#3b48cc',
            nTraces=4,
            scale_side='left',
            name='MUA'):
    """ MUA in depth bands (see add_electrical_series) """
    add_electrical_series(data, 'MUA', tlim, ax,
                          fig_fraction_start=fig_fraction_start, 
                          fig_fraction=fig_fraction, 
                          vicinity_factor=vicinity_factor, 
                          smoothing=smoothing, subsampling=subsampling, 
                          scale=scale, color=color, nTraces=nTraces, 
                          scale_side=scale_side, name=name)


def add_LFP(data, tlim, ax,
            fig_fraction_start=0., fig_fraction=1., 
            vicinity_factor=1.2, 
            smoothing=5,
            subsampling=10, 
            scale=500,
            color=None,
            nTraces=4,
            scale_side='left',
            annotation_side='right',
            name='LFP'):
    """ LFP in depth bands (see add_electrical_series) """
    add_electrical_series(data, 'LFP', tlim, ax,
                          fig_fraction_start=fig_fraction_start, 
                          fig_fraction=fig_fraction, 
                          vicinity_factor=vicinity_factor, 
                          smoothing=smoothing, subsampling=subsampling, 
                          scale=scale, color=color, nTraces=nTraces, 
                          scale_side=scale_side, name=name)


def add_pLFP(data, tlim, ax,
             fig_fraction_start=0., fig_fraction=1., 
             vicinity_factor=1.2, 
             smoothing=5,
             subsampling=10, 
             scale=50,
             color='tab:brown',
             nTraces=4,
             scale_side='left',
             name='pLFP'):
    """
    pLFP in depth bands (see plot_depth_bands)

    uses data.pLFP (built with data.build_pLFP(), with its default
        parameters if not built yet): its frequency band and smoothing
    """
    if not hasattr(data, 'pLFP'):
        data.build_pLFP()

    i1, i2 = np.searchsorted(data.t_pLFP, tlim)
    t = data.t_pLFP[i1:i2:subsampling]
    signals = data.pLFP[:,i1:i2:subsampling].T

    plot_depth_bands(data, ax, t, signals,
                     np.asarray(data.channels_pLFP),
                     None if data.depth_pLFP is None else np.asarray(data.depth_pLFP),
                     tlim, name,
                     fig_fraction_start=fig_fraction_start,
                     fig_fraction=fig_fraction,
                     vicinity_factor=vicinity_factor,
                     smoothing=smoothing, scale=scale, color=color,
                     nTraces=nTraces, scale_side=scale_side)


def add_spectrogram(data, tlim, ax,
                    key='LFP',
                    channels=None,
                    freqs=np.linspace(0.5, 20, 20),
                    cmap=None,
                    normalization=None,
                    smoothing=0,
                    subsampling=None,
                    colorbar=True,
                    bar_inset_start=0.01, bar_inset_width=0.008,
                    bar_height=0.64,
                    fig_fraction_start=0., fig_fraction=1.,
                    color=None,
                    name=None):
    """
    time-frequency representation of the signal "key" over tlim:
        modulus of its wavelet transform (Morlet, physion.utils.wavelet.my_cwt),
        averaged over the channels

    key: "LFP", "MUA" (read in the file) or a quantity built in data
            with the same shape (channels, time), e.g. "pLFP"
    channels: indices among the selected channels of "key"
            (data.selected_series_channels, i.e. the rows of data.<key>),
            None: all of them
    freqs: frequencies (Hz), one row of the image each (equally spaced rows)
    normalization: None (amplitude, in the units of the signal)
                   or "per-freq" (each frequency divided by its mean over tlim,
                                  over all the episodes if several, see plot)
    smoothing: width (s) of the gaussian smoothing of the spectrogram
            along time (0: none)
    colorbar: color scale bar of the amplitude, on the right of the plot,
            from its min to its max (bar_inset_start, bar_inset_width:
            position and width, in fraction of tlim, after tlim[1],
            bar_height: in fraction of the panel, centered)
    subsampling: of the signal before the wavelet transform
            (block averages), None: to ~8 samples per period of max(freqs)
    the signal is read beyond tlim (by the decay of the slowest wavelet)
        to avoid edge effects
    """
    if color is None:
        color = dv_tools.default_color()
    freqs = np.asarray(freqs, dtype=float)

    # padding to avoid the edge effects of the wavelet transform
    pad = Morlet_Wavelet_Decay(freqs.min())

    if (key in data.nwbfile.processing) and\
            (key in data.nwbfile.processing[key].data_interfaces):
        series = data.nwbfile.processing[key].data_interfaces[key]
        if series.timestamps is not None:
            t_all = series.timestamps[:]
        else:
            t_all = series.starting_time+np.arange(series.data.shape[0])/series.rate
        indices, _ = data.selected_series_channels(key)
        if channels is not None:
            indices = indices[np.asarray(channels)]
        i1, i2 = np.searchsorted(t_all, [tlim[0]-pad, tlim[1]+pad])
        signals = series.data[i1:i2][:,indices] # (time, channels)
    else:
        # quantity built in data, e.g. "pLFP"
        if not hasattr(data, key):
            getattr(data, 'build_%s' % key)()
        t_all = getattr(data, 't_%s' % key)
        Y = getattr(data, key)
        if channels is not None:
            Y = Y[np.asarray(channels),:]
        i1, i2 = np.searchsorted(t_all, [tlim[0]-pad, tlim[1]+pad])
        signals = Y[:,i1:i2].T
    t = t_all[i1:i2]

    dt = np.median(np.diff(t))
    if subsampling is None:
        subsampling = max([1, int(1./(8.*freqs.max()*dt))])
    if subsampling>1:
        # block averages (simple anti-aliasing)
        n = (len(t)//subsampling)*subsampling
        signals = signals[:n].reshape(n//subsampling, subsampling, -1).mean(axis=1)
        t = t[:n].reshape(n//subsampling, subsampling).mean(axis=1)
        dt *= subsampling

    # modulus of the wavelet transform, averaged over channels
    amplitude = np.zeros((len(freqs), len(t)))
    for i in range(signals.shape[1]):
        amplitude += np.abs(my_cwt(signals[:,i], freqs, dt))
    amplitude /= max([signals.shape[1], 1])

    # temporal smoothing (before restricting to tlim: no edge effect)
    if smoothing>0:
        amplitude = gaussian_filter1d(amplitude, smoothing/dt,
                                      axis=1, mode='nearest')

    # restricted to tlim
    cond = (t>=tlim[0]) & (t<=tlim[1])
    t, amplitude = t[cond], amplitude[:,cond]

    # drawn with a common scale over the episodes (if shared, see plot)
    dv_tools.draw_with_shared_scales(_draw_spectrograms,
            dict(ax=ax, tlim=tlim, t=t, dt=dt, amplitude=amplitude,
                 freqs=freqs, key=key, cmap=cmap, normalization=normalization,
                 colorbar=colorbar, bar_inset_start=bar_inset_start,
                 bar_inset_width=bar_inset_width, bar_height=bar_height,
                 fig_fraction_start=fig_fraction_start,
                 fig_fraction=fig_fraction,
                 color=color, name=name))


def _draw_spectrograms(items):
    """
    spectrograms of add_spectrogram (one per episode), with a common scale:
        normalization ("per-freq": by the mean over all the episodes)
        and color range (min and max over all the episodes)
    """
    it0 = items[0]
    amplitudes = [it['amplitude'] for it in items]
    if it0['normalization']=='per-freq':
        mean = np.concatenate(amplitudes, axis=1).mean(axis=1, keepdims=True)
        amplitudes = [a/mean for a in amplitudes]
    vmin = np.min([a.min() for a in amplitudes if a.size>0])
    vmax = np.max([a.max() for a in amplitudes if a.size>0])
    unit = 'x' if it0['normalization']=='per-freq' else '$\\mu$V'

    for it, amplitude in zip(items, amplitudes):

        ax, tlim, t, dt, freqs = it['ax'], it['tlim'], it['t'], it['dt'], it['freqs']
        fig_fraction_start, fig_fraction = it['fig_fraction_start'], it['fig_fraction']
        color = it['color']

        # one row per frequency, low frequencies at the bottom
        y = fig_fraction_start+fig_fraction*np.arange(len(freqs)+1)/len(freqs)
        im = ax.pcolormesh(np.concatenate([t-dt/2., [t[-1]+dt/2.]]), y, amplitude,
                           cmap=it['cmap'], vmin=vmin, vmax=vmax,
                           shading='flat', rasterized=True)

        T = tlim[1]-tlim[0]
        if it['colorbar']:
            # (data coordinates: follows the final limits of the plot)
            axb = ax.inset_axes([tlim[1]+it['bar_inset_start']*T,
                                 fig_fraction_start+(1-it['bar_height'])/2.*fig_fraction,
                                 it['bar_inset_width']*T, it['bar_height']*fig_fraction],
                                transform=ax.transData)
            dv_tools.tag_side(axb, 'right')
            cb = plt.colorbar(im, cax=axb)
            cb.set_ticks([])
            cb.outline.set_visible(False)
            # min and max values above and below the bar (as add_CaImagingRaster)
            axb.annotate('%.3g%s' % (vmax, unit), (0.5, 1.02),
                         xycoords='axes fraction', ha='center', va='bottom',
                         fontsize=5, color=color)
            axb.annotate('%.3g%s' % (vmin, unit), (0.5, -0.02),
                         xycoords='axes fraction', ha='center', va='top',
                         fontsize=5, color=color)

        # frequency range
        for f, ypos, va in zip([freqs[0], freqs[-1]], [y[0], y[-1]], ['bottom', 'top']):
            ax.annotate('%gHz ' % float('%.2g' % f), (dv_tools.shifted_start(tlim), ypos),
                        xycoords='data', color=color, ha='right', va=va, fontsize=6)

        # name on the right (after the colorbar)
        name = '%s spectro.' % it['key'] if it['name'] is None else it['name']
        if it['colorbar']:
            ax.annotate(' '+name,
                        (tlim[1]+(it['bar_inset_start']+it['bar_inset_width'])*T,
                         fig_fraction_start+fig_fraction/2.),
                        xycoords='data', color=color, va='center',
                        annotation_clip=False)
        else:
            dv_tools.add_name_annotation(None, ax, name,
                    tlim, fig_fraction, fig_fraction_start, color=color)
