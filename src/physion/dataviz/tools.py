import os, sys, pathlib, contextlib
import numpy as np
import matplotlib as mpl
import matplotlib.pylab as plt

def default_color():
    """ foreground color of the current style (black, or light grey with 'dark') """
    return plt.rcParams['text.color']

#############################################
##           Matplotlib Display      ########
#############################################

def add_name_annotation(data,
                        ax,
                        name,
                        tlim, ax_fraction_extent, ax_fraction_start,
                        color=None, rotation=0, side='right'):
    if color is None:
        color = default_color()
    if side=='right':
        ax.annotate(' '+name,
                (tlim[1], ax_fraction_extent/2.+ax_fraction_start),
                xycoords='data', color=color, va='center', rotation=rotation)
    else:
        ax.annotate(name+' ',
                (tlim[0], ax_fraction_extent/2.+ax_fraction_start),
                xycoords='data', color=color, va='center', ha='right', rotation=rotation)


def shifted_start(tlim, frac_shift=0.01):
    return tlim[0]-frac_shift*(tlim[1]-tlim[0])

def shifted_stop(tlim, frac_shift=0.01):
    return tlim[1]+frac_shift*(tlim[1]-tlim[0])


#############################################
##   shared scales over several episodes  ###
#############################################

class SharedScales:
    """
    deferred drawing, to share the scales of the plots of several episodes
        (time windows plotted next to each other, see dataviz.raw.plot)

    the drawing functions (e.g. plot_scaled_signal) register their elements
        instead of drawing them, then "flush" draws all of them at once,
        with scales computed over all the episodes

    an element is identified by its panel (set_panel), its drawing function
        and its order of drawing within the panel: the same settings
        draw the same elements, in the same order, for each episode
    """
    def __init__(self):
        self.groups, self.panel, self.counts = {}, None, {}

    def set_panel(self, key):
        self.panel, self.counts = key, {}

    def register(self, draw_function, item):
        name = draw_function.__name__
        i = self.counts.get(name, 0)
        self.counts[name] = i+1
        self.groups.setdefault((self.panel, name, i),
                               (draw_function, []))[1].append(item)

    def flush(self):
        for draw_function, items in self.groups.values():
            draw_function(items)
        self.groups = {}


SHARED_SCALES = None # active SharedScales (see shared_scales)

@contextlib.contextmanager
def shared_scales():
    """
    context in which the scales are shared:

        with shared_scales() as scales:
            for tlim, ax in zip(TLIMS, AX):
                scales.set_panel(key) ; add_<key>(data, tlim, ax, ...)
            scales.flush()
    """
    global SHARED_SCALES
    SHARED_SCALES = SharedScales()
    try:
        yield SHARED_SCALES
    finally:
        SHARED_SCALES = None


def draw_with_shared_scales(draw_function, item):
    """
    draw_function(items) draws a list of items with a common scale:
        now (a single item) or at the flush of the shared scales (if active)
    """
    if SHARED_SCALES is None:
        draw_function([item])
    else:
        SHARED_SCALES.register(draw_function, item)


def tag_side(obj, side, parent=None):
    """
    tags an element drawn on the side ('left' or 'right') of a plot
        (e.g. an inset axes: colorbar), see remove_side_elements
    parent: the axes of the plot (for axes added to the figure)
    """
    obj._physion_side = side
    obj._physion_parent = parent
    return obj


def remove_side_elements(ax, tlim, side):
    """
    removes the elements drawn on one side of the time window
        (scale bars, labels, colorbars), for episodes plotted next to each other:
        - texts and lines entirely before tlim[0] ('left') or after tlim[1] ('right')
        - axes tagged with this side (tag_side)
    """
    def outside(x):
        x = np.asarray(x, dtype=float)
        return (x<=tlim[0]).all() if side=='left' else (x>=tlim[1]).all()

    for text in list(ax.texts):
        if isinstance(text, mpl.text.Annotation):
            if text.xycoords!='data':
                continue
            x = text.xy[0]
        elif text.get_transform()==ax.transData:
            x = text.get_position()[0]
        else:
            continue
        if outside(x):
            text.remove()

    for line in list(ax.lines):
        if len(line.get_xdata())>0 and outside(line.get_xdata()):
            line.remove()

    for axes in list(ax.child_axes)+list(ax.figure.axes):
        if (getattr(axes, '_physion_side', None)==side) and\
                (axes in ax.child_axes or getattr(axes, '_physion_parent', None) is ax):
            axes.remove()


#############################################
##           scaled signals          ########
#############################################

def plot_scaled_signal(data, 
                       ax, t, signal,
                       tlim, scale_bar,
                       scale_side='left',
                       ax_fraction_extent=1, ax_fraction_start=0,
                       color='#1f77b4', scale_unit_string='%.1f',
                       lw=0.5):
    """
    # generic function to add scaled signal

    the signal spans "ax_fraction_extent" from "ax_fraction_start":
        from its min to its max over tlim (at least 1.1*scale_bar),
        over all the episodes when the scales are shared (see shared_scales)
    """
    draw_with_shared_scales(_draw_scaled_signals,
                            dict(ax=ax, t=t, signal=np.asarray(signal),
                                 tlim=tlim, scale_bar=scale_bar,
                                 scale_side=scale_side,
                                 ax_fraction_extent=ax_fraction_extent,
                                 ax_fraction_start=ax_fraction_start,
                                 color=color,
                                 scale_unit_string=scale_unit_string,
                                 lw=lw))


def _draw_scaled_signals(items):
    """ signals of plot_scaled_signal, drawn with a common scale """

    signals = [it['signal'] for it in items if it['signal'].size>0]
    scale_bar = items[0]['scale_bar']
    if len(signals)>0:
        min_signal = np.min([np.nanmin(s) for s in signals])
        max_signal = np.max([np.nanmax(s) for s in signals])
        scale_range = np.max([max_signal-min_signal, 1.1*scale_bar])
    else:
        scale_range, min_signal = scale_bar, 0

    for it in items:

        ax, tlim = it['ax'], it['tlim']
        extent, start = it['ax_fraction_extent'], it['ax_fraction_start']
        color, scale_side = it['color'], it['scale_side']
        scale_unit_string = it['scale_unit_string']

        ax.plot(it['t'],
                start+(it['signal']-min_signal)*extent/scale_range,
                color=color, lw=it['lw'])

        if scale_side=='left':
            tscale, side = shifted_start(tlim), 'right'
        if scale_side=='right':
            tscale, side = shifted_stop(tlim), 'left'

        # add scale bar
        if scale_side!='':
            ax.plot(tscale*np.ones(2),
                    start+scale_bar*np.arange(2)*extent/scale_range,
                    color=color, lw=1)

        # add annotation
        if '%' in scale_unit_string:
            ax.annotate(str(' '+scale_unit_string+' ') % scale_bar,
                    (tscale, start),
                    ha=side, color=color, xycoords='data', fontsize=7)
        elif scale_unit_string!='':
            ax.annotate(scale_unit_string,
                    (tscale, start),
                    ha=side, color=color, xycoords='data', fontsize=7)


def add_bar_annotations(ax,
                        Xbar=0, Xbar_label='',
                        Ybar=0, Ybar_label='',
                        lw=2, fontsize=10):

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.plot(xlim[0]+Xbar*np.arange(2), ylim[1]*np.ones(2), 'k-', lw=lw)
    ax.annotate(Xbar_label, (xlim[0], ylim[1]), fontsize=fontsize)
    ax.plot(xlim[0]*np.ones(2), ylim[1]-Ybar*np.arange(2), 'k-', lw=lw)
    ax.annotate(Ybar_label, (xlim[0], ylim[1]), 
            fontsize=fontsize, ha='right', va='top', rotation=90)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    
#######################################
##           Pyqt Display      ########
#######################################

def scale_and_position(self, y,
                       value=None, 
                       iHeight=1):
    

    if value is None:
        value = y

    ymin, ymax = y.min(), y.max()

    if ymin<ymax:
        y = self.iplot+iHeight*(value-ymin)/(ymax-ymin)
    else:
        y = self.iplot+iHeight*value

    self.iplot += iHeight

    return y


def shift(self, i):
    return settings['blank-space']*i+\
        np.sum(np.power(settings['increase-factor'], np.arange(i)))


def convert_time_to_index(time, nwb_quantity, axis=0):
    if nwb_quantity.timestamps is not None:
        cond = nwb_quantity.timestamps[:]>=time
        if np.sum(cond)>0:
            return np.arange(nwb_quantity.timestamps.shape[0])[cond][0]
        else:
            return nwb_quantity.timestamps.shape[0]-1
    elif nwb_quantity.starting_time is not None:
        t = time-nwb_quantity.starting_time
        dt = 1./nwb_quantity.rate
        imax = nwb_quantity.data.shape[axis]-1 # maybe shift to -1 to handle images
        return max([1, min([int(t/dt), imax-1])]) # then we add +1 / -1 in the visualization
    else:
        return 0


def convert_times_to_indices(t1, t2, nwb_quantity, axis=0):
    if nwb_quantity.timestamps is not None:
        cond = (nwb_quantity.timestamps[:]>=t1) & (nwb_quantity.timestamps[:]<=t2)
        if np.sum(cond)>0:
            return np.arange(nwb_quantity.timestamps.shape[0])[cond][np.array([0,-1])]
        else:
            return (0, nwb_quantity.timestamps.shape[axis]-1)
    elif nwb_quantity.starting_time is not None:
        T1, T2 = t1-nwb_quantity.starting_time, t2-nwb_quantity.starting_time
        dt = 1./nwb_quantity.rate
        imax = nwb_quantity.data.shape[axis]-1 # maybe shift to -1 to handle images
        return (max([1, min([int(T1/dt), imax-1])]), max([1, min([int(T2/dt), imax-1])]))
    else:
        return (0, imax)


def extract_from_times(t1, t2, nwb_quantity, axis=0):
    
    imax = nwb_quantity.data.shape[axis]-1
    
    if nwb_quantity.timestamps is not None:
        
        cond = (nwb_quantity.timestamps[:]>=t1) & (nwb_quantity.timestamps[:]<=t2)
        if np.sum(cond)>0:
            indices = np.arange(nwb_quantity.timestamps.shape[axis])[cond]
            times = nwb_quantity.timestamps[cond]
        else:
            ii, indices = np.argmin((nwb_quantity.timestamps[:]-t1)**2), [ii]
            times = [nwb_quantity.timestamps[ii]]
            
    elif nwb_quantity.starting_time is not None:
        
        dt = 1./nwb_quantity.rate
        i1, i2 = int((t1-nwb_quantity.starting_time)/dt), int((t2-nwb_quantity.starting_time)/dt)
        indices = np.arange(imax+1)[max([0, min([i1, imax])]):max([0, min([i2, imax])])]
        times = nwb_quantity.starting_time+dt*indices
        
    else:
        
        indices = [0]
        times = [0]
    
    return indices, times
    

def convert_index_to_time(index, nwb_quantity):
    """ index can be an array """
    if nwb_quantity.timestamps is not None:
        return nwb_quantity.timestamps[index]
    else:
        return nwb_quantity.starting_time+index/nwb_quantity.rate



#############################################
##             Others                ########
#############################################

def format_key_value(key, value):
    if key in ['angle','direction']:
        return '$\\theta$=%.0f$^{o}$' % value
    elif key=='x-center':
        return '$x$=%.0f$^{o}$' % value
    elif key=='y-center':
        return '$y$=%.0f$^{o}$' % value
    elif key=='radius':
        return '$r$=%.0f$^{o}$' % value
    elif key=='size':
        return '$s$=%.0f$^{o}$' % value
    elif key=='contrast':
        return '$c$=%.2f' % value 
    elif key=='repeat':
        return 'trial #%i' % (value+1)
    elif key=='center-time':
        return '$t_0$:%.1fs' % value
    elif key=='Image-ID':
        return 'im#%i' % value
    elif key=='VSE-seed':
        return 'vse#%i' % value
    elif key=='light-level':
        if value==0:
            return 'grey'
        elif value==1:
            return 'white'
        else:
            return 'lum.=%.1f' % value
    elif key=='dotcolor':
        if value==-1:
            return 'black dot'
        elif value==0:
            return 'grey dot'
        elif value==1:
            return 'white dot'
        else:
            return 'dot=%.1f' % value
    elif key=='color':
        if value==-1:
            return 'black'
        elif value==0:
            return 'grey'
        elif value==1:
            return 'white'
        else:
            return 'color=%.1f' % value
    elif key=='speed':
        return 'v=%.0f$^{o}$/s' % value
    elif key=='protocol_id':
        return 'p.#%i' % (value+1)
    else:
        return '%s=%.2f' % (key, value)


settings = {
    'window_size':(1000,600),
    # raw data plot settings
    # so "Calcium" is twice "Electrophy", that is twice "Pupil",..  "Locomotion"
    'increase-factor':2, 
    'blank-space':0.1, 
    'colors':{'Screen':(100, 100, 100, 255),#'grey',
              'Locomotion':(255,255,255,255),#'white',
              'FaceMotion':(255,0,255,255),#'purple',
              'Pupil':(255,0,0,255),#'red',
              'Gaze':(200,100,0,255),#'orange',
              'LFP':(100,100,255,255),#'blue',
              'MUA':(255,255,255,255),#'blue',
              'spikes':(255,255,255,255),#'blue',
              'rawFluo':(0,255,0,255),#'green'},
              'neuropil':(255,30,30,255), #'darkred'
              'Opto':(30,144,255,70)}, # transparent blue (overlay when opto is on)
    # general settings
    'Npoints':500}


