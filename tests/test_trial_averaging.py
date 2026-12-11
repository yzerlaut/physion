"""
trial-averaging window
"""
import os, glob, types
import numpy as np
from scipy.ndimage import gaussian_filter1d
import pytest

from physion.dataviz.episodes.gui import TrialAveragingWindow


def test_conditions_follow_the_built_episodes():
    """ episodes can be missing (e.g. outside the recording): the conditions
        are built from the parameters of the episodes that were built """
    angles = np.array([0., 90., 0., 90., 0., 90.])
    kept = np.array([0, 1, 3, 4, 5])            # episode 2 is missing
    EPISODES = types.SimpleNamespace(time_start=np.arange(6)[kept], angle=angles[kept],
                                     varied_parameters={'angle': np.array([0., 90.])})
    box = types.SimpleNamespace(currentText=lambda: 'angle         (column)')
    window = types.SimpleNamespace(EPISODES=EPISODES, box0=box)
    window.build_conditions = lambda option: TrialAveragingWindow.build_conditions(window, option)

    columns = TrialAveragingWindow.build_column_conditions(window)
    np.testing.assert_array_equal(columns[0], angles[kept]==0.)
    np.testing.assert_array_equal(columns[1], angles[kept]==90.)
    assert window.labels_column==['angle=0', 'angle=90']
    # no parameter set to "(row)" -> a single row with all the episodes
    rows = TrialAveragingWindow.build_row_conditions(window)
    assert len(rows)==1 and rows[0].all()
    assert window.labels_row==['']


NWB = os.environ.get('PHYSION_TEST_NWB_TUNING',
        (sorted(glob.glob(os.path.expanduser(
            '~/DATA/Taddy/PN_shGrid1-2026/NWBs/Orientation-Contrast/*.nwb')))+[''])[0])


@pytest.mark.skipif(not os.path.isfile(NWB), reason='no orientation-tuning NWB file')
def test_trial_averaging_window(gui):
    from physion.analysis.read_NWB import Data
    gui.data = Data(NWB, verbose=False)
    window = gui.trial_averaging()
    quantities = [window.qbox.itemText(i) for i in range(window.qbox.count())]
    assert 'dFoF' in quantities

    window.pbox.setCurrentIndex(2)             # "tuning-low-contrast"
    window.update_protocol_TA()
    window.qbox.setCurrentIndex(quantities.index('dFoF'))
    window.box0.setCurrentIndex(3)             # angle -> (column)
    window.roiBox.setValue(3)
    window.compute_episodes()
    gui.refresh()                              # [R]

    ep = window.EPISODES
    for i, angle in enumerate(ep.varied_parameters['angle']):
        plotted = window.AX[0][i].listDataItems()[-1].getData()[1]
        np.testing.assert_allclose(plotted, ep.dFoF[ep.angle==angle][:, 3, :].mean(axis=0))
    gui.fit()                                  # [F]
    assert gui.slot_errors == []


NWB_EPHYS = os.environ.get('PHYSION_TEST_NWB_EPHYS',
        (sorted(glob.glob(os.path.expanduser(
            '~/DATA/Sally/NWB_npx_SST_2026/*.nwb')))+[''])[0])


@pytest.mark.skipif(not os.path.isfile(NWB_EPHYS), reason='no ephys NWB file')
def test_trial_averaging_window_ephys(gui):
    """ ephys quantities: (units|channels, time) -> browsed like the ROIs
        (the frame-level stimulus series are not episode parameters) """
    from physion.analysis.read_NWB import Data
    gui.data = Data(NWB_EPHYS, verbose=False)
    window = gui.trial_averaging()
    quantities = [window.qbox.itemText(i) for i in range(window.qbox.count())]

    window.pbox.setCurrentIndex(1)
    window.update_protocol_TA()
    for q in ['firing', 'MUA']:
        assert q in quantities
        window.qbox.setCurrentIndex(quantities.index(q))
        window.update_quantity_TA()
        window.roiBox.setValue(-1)            # all units/channels
        window.box0.setCurrentIndex(3)         # 1st varied parameter -> (column)
        window.compute_episodes()
        n = getattr(window.EPISODES, q).shape[1]
        assert len(window.roiIndices)==n
        gui.refresh()                          # [R]
        # labels of the parameter values: columns on top, rows on the right
        key = list(window.EPISODES.varied_parameters.keys())[0]
        values = window.EPISODES.varied_parameters[key]
        assert window.AX[0][0].titleLabel.text.startswith('%s=%g' % (key, values[0]))
        window.box0.setCurrentIndex(0)         # back to (merge)
        gui.refresh()
        plotted = window.AX[0][0].listDataItems()[-1].getData()[1]
        np.testing.assert_allclose(plotted,
                                   getattr(window.EPISODES, q).mean(axis=1).mean(axis=0))
        assert window.roiBox.text().startswith('all')
        window.roiBox.setValue(n-1)
        assert window.roiBox.text().startswith(window.element_name()+' #')
        window.next_ROI_TA()                   # stays within the units/channels
        assert window.roiIndices==[n-1]
        window.smoothingCheck.setChecked(True) # smoothing of the single trials
        gui.refresh()
        plotted = window.AX[0][0].listDataItems()[-1].getData()[1]
        np.testing.assert_allclose(plotted, gaussian_filter1d(
            getattr(window.EPISODES, q)[:, n-1, :], window.smoothingBox.value(),
            axis=-1, mode='nearest').mean(axis=0))
        window.smoothingCheck.setChecked(False)
    assert gui.slot_errors == []
