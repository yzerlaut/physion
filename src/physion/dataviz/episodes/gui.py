import numpy as np
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg
from matplotlib import cm
from scipy.ndimage import gaussian_filter1d

from physion.analysis.episodes.build import EpisodeData
from physion.gui.window import Window

NMAX_PARAMS=7 # max number of parameters varied

# quantities that EpisodeData can build (see physion.analysis.read_NWB.MODALITIES)
EPISODE_QUANTITIES = ['dFoF', 'rawFluo', 'neuropil', 'pupil', 'facemotion',
                      'running', 'photodiode', 'firing', 'LFP', 'MUA']

# what the rows of the multi-dimensional quantities are (for the status bar)
ELEMENT_NAMES = {'dFoF':'ROI', 'rawFluo':'ROI', 'neuropil':'ROI',
                 'firing':'unit', 'LFP':'channel', 'MUA':'channel'}


def format_value(x):
    """ compact string of a parameter value (e.g. 0.5, 90, 1e-05) """
    try:
        return '%g' % x
    except TypeError:
        return str(x)


def build_colors_from_array(array,
                            # discretization=10,
                            cmap='gray'):

    # if discretization<len(array):
        # discretization = len(array)
    # Niter = int(len(array)/discretization)
    # colors = (array%discretization)/discretization +\
        # (array/discretization).astype(int)/discretization**2

    colors = np.linspace(0.2, 1, len(array))

    return np.array(255*getattr(cm , cmap)(colors)).astype(int)


class TrialAveragingWindow(Window):

    name = 'trial_averaging'

    def __init__(self, main,
                        box_width=250,
                        tab_id=2):

        if main.data is None:
            main.statusBar.showMessage(' [!!] need to load a NWB file first [!!] ')
            return

        super().__init__(main, tab_id)
        tab = self.tab
        self.roiIndices, self.CaImaging_key = [0], 'rawFluo'
        self.EPISODES, self.l = None, None



        ##########################################################
        ####### GUI settings
        ##########################################################

        # ========================================================
        #------------------- SIDE PANELS FIRST -------------------
    
        # # -- protocol X
        self.add_side_widget(QtWidgets.QLabel('Protocol: '))
        self.pbox = QtWidgets.QComboBox(self.main)
        self.pbox.addItem('')
        self.pbox.addItems(self.data.protocols)
        self.pbox.activated.connect(self.update_protocol_TA)
        self.add_side_widget(self.pbox)

        # # -- quantity
        self.add_side_widget(QtWidgets.QLabel('Quantity: '))
        self.qbox = QtWidgets.QComboBox(self.main)
        self.qbox.addItem('')
        self.qbox.addItems([q for q in self.data.available_modalities()\
                                        if q in EPISODE_QUANTITIES])
        self.qbox.activated.connect(lambda i: self.update_quantity_TA())
        self.add_side_widget(self.qbox)

        if self.data.has_ophys() and not hasattr(self.data, 'nROIs'):
            self.data.initialize_ROIs()

        # # -- element of the quantity (ROI, unit, channel), minimum -> all
        self.roiBox = QtWidgets.QSpinBox(self.main)
        self.roiBox.setMaximumWidth(box_width)
        self.roiBox.setKeyboardTracking(False)
        self.roiBox.valueChanged.connect(self.select_ROI_TA)
        self.add_side_widget(self.roiBox)
        self.update_quantity_TA()

        self.prevBtn = QtWidgets.QPushButton('[P]rev', self.main)
        self.add_side_widget(self.prevBtn, 'small-left')
        self.prevBtn.clicked.connect(self.prev_ROI_TA)
        self.nextBtn = QtWidgets.QPushButton('[N]ext', self.main)
        self.nextBtn.clicked.connect(self.next_ROI_TA)
        self.add_side_widget(self.nextBtn, 'large-right')
    
        self.computeBtn = QtWidgets.QPushButton('[C]ompute episodes', self.main)
        self.computeBtn.setMaximumWidth(box_width)
        self.computeBtn.clicked.connect(self.compute_episodes)
        self.add_side_widget(self.computeBtn)

        # # then parameters
        self.add_side_widget(QtWidgets.QLabel(\
                7*'-'+' Display options '+7*'-', self.main))

        for i in range(NMAX_PARAMS): 
            setattr(self, "box%i"%i, QtWidgets.QComboBox(self.main))
            getattr(self, "box%i"%i).setMaximumWidth(box_width)

            self.add_side_widget(getattr(self, "box%i"%i))

        self.refreshBtn = QtWidgets.QPushButton('[R]efresh plots', self.main)
        self.refreshBtn.setMaximumWidth(box_width)
        self.refreshBtn.clicked.connect(self.refresh_TA)
        self.add_side_widget(self.refreshBtn)
    
        self.allBtn = QtWidgets.QPushButton('[F]=[N]+[C]+[R]', self.main)
        self.allBtn.setMaximumWidth(box_width)
        self.allBtn.clicked.connect(self.next_and_plot_TA)
        self.add_side_widget(self.allBtn)

        self.samplingBox = QtWidgets.QDoubleSpinBox(self.main)
        self.samplingBox.setMaximumWidth(box_width)
        self.samplingBox.setValue(10)
        self.samplingBox.setMaximum(500)
        self.samplingBox.setMinimum(0.1)
        self.samplingBox.setSuffix(' (ms) sampling')
        self.add_side_widget(self.samplingBox)

        # # -- Gaussian smoothing of the single-trial responses (sigma in points)
        self.smoothingCheck = QtWidgets.QCheckBox('smooth', self.main)
        self.add_side_widget(self.smoothingCheck, 'small-left')
        self.smoothingBox = QtWidgets.QSpinBox(self.main)
        self.smoothingBox.setRange(1, 1000)
        self.smoothingBox.setValue(3)
        self.smoothingBox.setSuffix(' pts')
        self.add_side_widget(self.smoothingBox, 'large-right')

        self.plots = pg.GraphicsLayoutWidget()
        self.plots.setMaximumWidth(3000)
        tab.layout.addWidget(self.plots,
                             0, self.side_wdgt_length,
                             self.nWidgetRow, 
                             self.nWidgetCol-self.side_wdgt_length)

        self.statusBar.showMessage('[F]=[N]+[C]+[R]')

        self.refresh_tab()

        self.show()

    def update_protocol_TA(self):
        # only the parameters of the protocol (no quantity needed)
        EPISODES = EpisodeData(self.data,
                               protocol_id=self.pbox.currentIndex()-1,
                               quantities=[],
                               dt_sampling=100)
        for i in range(NMAX_PARAMS):
            getattr(self, "box%i"%i).clear()
        for i, key in enumerate(EPISODES.varied_parameters.keys()):
            for k in ['(merge)', '(color-code)', '(row)', '(column)']:
                getattr(self, "box%i"%i).addItem(key+((30-len(k)-len(key))*' ')+k)

    # ----------------------------------------------------------
    #   elements of the quantity: ROIs (ophys), units or channels (ephys)
    # ----------------------------------------------------------

    def element_name(self):
        return ELEMENT_NAMES.get(self.qbox.currentText(), 'element')

    def n_elements(self):
        """ number of rows of the current quantity (1 for 1D quantities) """
        q = self.qbox.currentText()
        if (self.EPISODES is not None) and (q in self.EPISODES.quantities):
            resp = getattr(self.EPISODES, q)
            return resp.shape[1] if len(resp.shape)>2 else 1
        if q in ['dFoF', 'rawFluo', 'neuropil'] and hasattr(self.data, 'nROIs'):
            return self.data.nROIs
        if hasattr(self.data, q) and len(getattr(self.data, q).shape)>1:
            return getattr(self.data, q).shape[0]
        if q=='firing' and hasattr(self.data, 'selected_units'):
            return len(self.data.selected_units)
        return 1

    def update_quantity_TA(self, value=None):
        """ prefix and range of the element box from the current quantity
                (value -1 -> all elements, averaged)
            by default: all units/channels for ephys, the first ROI for ophys """
        name, n = self.element_name(), self.n_elements()
        if value is None:
            value = -1 if name in ['unit', 'channel'] else 0
        self.roiBox.blockSignals(True)
        self.roiBox.setEnabled(self.qbox.currentText() in ELEMENT_NAMES)
        self.roiBox.setPrefix('%s #' % name)
        self.roiBox.setSuffix('  (/%i)' % n)
        self.roiBox.setSpecialValueText('all %ss (mean)' % name)
        self.roiBox.setRange(-1, max([0, n-1]))
        self.roiBox.setValue(min([value, n-1]))
        self.roiBox.blockSignals(False)
        self.select_ROI_TA()

    def prev_ROI_TA(self):
        self.roiBox.setValue(max([0, self.roiBox.value()-1]))

    def next_ROI_TA(self):
        self.roiBox.setValue(self.roiBox.value()+1) # (bounded by the box range)

    def select_ROI_TA(self):
        if self.roiBox.value()<0:
            self.roiIndices = np.arange(self.n_elements())
        else:
            self.roiIndices = [self.roiBox.value()]

    def episode_settings(self):
        return (self.pbox.currentIndex(), self.qbox.currentText(),
                self.samplingBox.value())

    def compute_episodes(self):
        if (self.qbox.currentIndex()>0) and (self.pbox.currentIndex()>0):
            self.cQ = self.qbox.currentText() # CURRENT QUANTITY
            self.EPISODES = EpisodeData(self.data,
                                        protocol_id=self.pbox.currentIndex()-1,
                                        quantities=[self.cQ],
                                        dt_sampling=self.samplingBox.value(), # ms
                                        verbose=True)
            self.computed_settings = self.episode_settings()
            if self.cQ not in self.EPISODES.quantities:
                self.EPISODES = None
                self.statusBar.showMessage('[!!] could not build "%s" [!!]' % self.cQ)
            # the number of elements is now known
            self.update_quantity_TA(value=self.roiBox.value())
        else:
            self.statusBar.showMessage(' [!!] Pick a protocol and a quantity [!!]')

    def refresh_TA(self):
        self.plots.clear()
        if self.l is not None:
            self.l.setParent(None) # this is how you remove a layout
            self.l = None
        if (self.EPISODES is None) or (len(self.EPISODES.t)==0) or\
                (getattr(self.EPISODES, self.cQ).shape[0]==0):
            self.statusBar.showMessage(' [!!] no episodes to plot: [C]ompute episodes first [!!]')
            return
        self.plot_row_column_of_quantity()

    def next_and_plot_TA(self):
        self.next_ROI_TA()
        # the episodes hold all the elements: recomputed only if the settings changed
        if (self.EPISODES is None) or\
                (getattr(self, 'computed_settings', None)!=self.episode_settings()):
            self.compute_episodes()
        self.refresh_TA()

    def smooth(self, signal):
        """ Gaussian smoothing along time of single-trial responses """
        if self.smoothingCheck.isChecked():
            return gaussian_filter1d(signal, self.smoothingBox.value(),
                                     axis=-1, mode='nearest')
        return signal

    def plot_row_column_of_quantity(self):

        COL_CONDS = self.build_column_conditions()
        ROW_CONDS = self.build_row_conditions()
        COLOR_CONDS = self.build_color_conditions()

        if len(COLOR_CONDS)>1:
            COLORS = build_colors_from_array(np.arange(len(COLOR_CONDS)),
                cmap=('hsv' if self.color_condition=='repeat' else 'autumn'))
        else:
            COLORS = [(255,255,255,255)]

        self.l = self.plots.addLayout(rowspan=len(ROW_CONDS),
                                      colspan=len(COL_CONDS),
                                      border=(0,0,0))
        self.l.setContentsMargins(4, 4, 4, 4)
        self.l.layout.setSpacing(2.)            

        # re-adding stuff
        self.AX, ylim = [], [np.inf, -np.inf]
        for irow, row_cond in enumerate(ROW_CONDS[::-1]): # we reverse it, to have start at bottom !
            self.AX.append([])
            for icol, col_cond in enumerate(COL_CONDS):
                self.AX[irow].append(self.l.addPlot())
                for icolor, color_cond in enumerate(COLOR_CONDS):
                    ep_cond = col_cond & row_cond & color_cond
                    pen = pg.mkPen(color=COLORS[icolor], width=2)
                    if getattr(self.EPISODES, self.cQ)[ep_cond,:].shape[0]>0:
                        if len(getattr(self.EPISODES, self.cQ).shape)>2:
                            # meaning
                            signal = getattr(self.EPISODES, self.cQ)[:,self.roiIndices,:][ep_cond, :, :]
                            if len(signal.shape)>2:
                                signal = signal.mean(axis=1)
                        else:
                            signal = getattr(self.EPISODES, self.cQ)[ep_cond,:]
                        signal = self.smooth(signal)
                        my = signal.mean(axis=0)
                        if np.sum(ep_cond)>1:
                            spen = pg.mkPen(color=(0,0,0,0), width=0)
                            spenbrush = pg.mkBrush(color=(*COLORS[icolor][:3], 100))
                            sy = signal.std(axis=0)
                            phigh = pg.PlotCurveItem(self.EPISODES.t, my+sy, pen = spen)
                            plow = pg.PlotCurveItem(self.EPISODES.t, my-sy, pen = spen)
                            pfill = pg.FillBetweenItem(phigh, plow, brush=spenbrush)
                            self.AX[irow][icol].addItem(phigh)
                            self.AX[irow][icol].addItem(plow)
                            self.AX[irow][icol].addItem(pfill)
                            ylim[0] = np.min([np.min(my-sy), ylim[0]])
                            ylim[1] = np.max([np.max(my+sy), ylim[1]])
                        else:
                            ylim[0] = np.min([np.min(my), ylim[0]])
                            ylim[1] = np.max([np.max(my), ylim[1]])
                        self.AX[irow][icol].plot(self.EPISODES.t, my, pen = pen)
                    else:
                        print(' [!!] Problem with episode (%i, %i, %i)' % (irow, icol, icolor))
                # labels of the parameter values: columns on top, rows on the right
                if irow==0 and self.labels_column[icol]:
                    self.AX[irow][icol].setTitle(self.labels_column[icol], size='9pt')
                if icol>0:
                    self.AX[irow][icol].hideAxis('left')
                if irow<(len(ROW_CONDS)-1):
                    self.AX[irow][icol].hideAxis('bottom')
                self.AX[irow][icol].setYLink(self.AX[0][0]) # locking axis together
                self.AX[irow][icol].setXLink(self.AX[0][0])
            if self.labels_row[::-1][irow]:
                self.l.addLabel(self.labels_row[::-1][irow], size='9pt')
            self.l.nextRow()
        if np.isfinite(ylim).all():
            self.AX[0][0].setRange(xRange=[self.EPISODES.t[0], self.EPISODES.t[-1]], yRange=ylim, padding=0.0)
        self.statusBar.showMessage('"%s", %s' % (self.cQ, self.roiBox.text()))

    def build_conditions(self, option):
        """
        episode conditions for the parameters set to "(option)" in the
        display boxes, from the parameters of the episodes of self.EPISODES
        (some episodes of the protocol can be missing, e.g. outside the recording)
        """
        K = [key for i, key in enumerate(self.EPISODES.varied_parameters.keys())
                if getattr(self, 'box%i'%i).currentText().endswith('(%s)' % option)]
        labels_key = 'labels_%s' % option.replace('-', '_')
        if len(K)==0:
            setattr(self, labels_key, [''])
            return [np.ones(len(self.EPISODES.time_start), dtype=bool)]
        if option=='color-code':
            self.color_condition = K[-1]
        CONDS, LABELS = [], []
        XK = np.meshgrid(*[self.EPISODES.varied_parameters[k] for k in K])
        for i in range(len(XK[0].flatten())): # looping over joint conditions
            cond = np.ones(len(self.EPISODES.time_start), dtype=bool)
            for k, xk in zip(K, XK):
                cond = cond & (getattr(self.EPISODES, k)==xk.flatten()[i])
            CONDS.append(cond)
            LABELS.append(', '.join(['%s=%s' % (k, format_value(xk.flatten()[i]))
                                        for k, xk in zip(K, XK)]))
        setattr(self, labels_key, LABELS) # e.g. self.labels_column
        return CONDS

    def build_column_conditions(self):
        return self.build_conditions('column')

    def build_row_conditions(self):
        return self.build_conditions('row')

    def build_color_conditions(self):
        return self.build_conditions('color-code')

    # ----------------------------------------------------------
    #   keyboard shortcuts (see physion.gui.window)
    # ----------------------------------------------------------
    on_refresh = refresh_TA
    on_process = prev_ROI_TA
    on_next = next_ROI_TA
    on_fit = next_and_plot_TA
