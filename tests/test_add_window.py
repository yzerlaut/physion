"""
window imaging in the NWB files (physion.assembling.add_window):
    synthetic intrinsic session -> "window" module -> NWB file -> read_window
"""
import os, json, datetime
import numpy as np
import pytest
import pynwb
from PIL import Image

from physion.assembling.add_window import build_window_module,\
        build_window_module_from_DataTable, add_window, read_window,\
        write_window_to_nwb, choose_reference_point, save_reference_points,\
        load_reference_points, subsample_image, to_subsampled_px, WINDOW_MODULE


H, W = 40, 60 # camera image (pixels)
MAP_SHAPE = (10, 15) # retinotopic maps: subsampled field of view


def make_session(directory, subject='16', day='2026_11_02', time='17-28-23',
                 points=None, segmentation=True, maps=True):
    folder = os.path.join(directory, 'Processed', 'intrinsic_img', day, time)
    os.makedirs(folder)
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 2**16, (H, W), dtype=np.uint16)).save(\
            os.path.join(folder, 'vasculature.tif'))
    Image.fromarray(rng.integers(0, 2**16, (H, W), dtype=np.uint16)).save(\
            os.path.join(folder, 'fluorescence.tif'))
    with open(os.path.join(folder, 'metadata.json'), 'w') as f:
        json.dump({'subject': subject,
                   'Height-of-Microscope-Camera-Image-in-mm': 2.0}, f)
    if maps:
        np.save(os.path.join(folder, 'raw-maps.npy'),
                {'altitude-retinotopy': rng.normal(size=MAP_SHAPE),
                 'azimuth-retinotopy': rng.normal(size=MAP_SHAPE)})
    if segmentation:
        m1, m2 = np.zeros(MAP_SHAPE, dtype=np.uint8), np.zeros(MAP_SHAPE, dtype=np.uint8)
        m1[:5], m2[6:] = 1, 1
        np.save(os.path.join(folder, 'segmentation.npy'),
                {'patches': {'patch01': {'mask': m1, 'sign': 1, 'name': 'V1'},
                             'patch02': {'mask': m2, 'sign': -1, 'name': 'LM'}},
                 'map_shape': MAP_SHAPE})
    if points is not None:
        save_reference_points(folder, points, 'vasculature.tif')
    return folder


def empty_nwb(filename):
    nwbfile = pynwb.NWBFile(session_description='test', identifier='test',
            session_start_time=datetime.datetime(2026, 11, 3, tzinfo=datetime.timezone.utc))
    with pynwb.NWBHDF5IO(filename, 'w') as io:
        io.write(nwbfile)


POINTS = [{'name': '1', 'x_px': 10, 'y_px': 20, 'date': '2026_11_01'},
          {'name': '2', 'x_px': 30, 'y_px': 5, 'date': '2026_11_05'}]


def test_choose_reference_point():
    assert choose_reference_point(POINTS, day='2026_11_03')['name']=='1'
    assert choose_reference_point(POINTS, day='2026_11_05')['name']=='2'
    assert choose_reference_point(POINTS, day='2026_10_01')['name']=='1' # before all: first
    assert choose_reference_point(POINTS, name='2')['name']=='2'
    assert choose_reference_point([], day='2026_11_03') is None
    with pytest.raises(ValueError):
        choose_reference_point(POINTS, name='3')


def test_reference_points_file(tmp_path):
    folder = make_session(str(tmp_path), points=POINTS)
    ref = load_reference_points(folder)
    assert ref['image']=='vasculature.tif' and ref['image_shape']==[H, W]
    assert [p['name'] for p in ref['points']]==['1', '2']
    with pytest.raises(ValueError): # same names
        save_reference_points(folder, POINTS+[POINTS[0]], 'vasculature.tif')


def test_subsampling():
    img = np.arange(5*7, dtype=np.uint16).reshape(5, 7)
    s = subsample_image(img, 2)
    assert s.shape==(2, 3) and s.dtype==img.dtype
    assert s[0, 0]==int(np.mean(img[:2, :2]))
    # pixel centers: camera pixels 0,1 -> stored pixel 0 (center at 0.5 camera pixel)
    assert to_subsampled_px(0.5, 2)==0.
    assert to_subsampled_px(10, 1)==10.


@pytest.mark.parametrize('subsampling', [1, 2])
def test_window_module_in_NWB(tmp_path, subsampling):
    folder = make_session(str(tmp_path), points=POINTS)
    module = build_window_module(folder, day='2026_11_03', subsampling=subsampling,
                                 verbose=False)
    fn = str(tmp_path/'rec.nwb')
    empty_nwb(fn)
    assert write_window_to_nwb(fn, module)

    with pynwb.NWBHDF5IO(fn, 'r') as io:
        window = read_window(io.read())
        assert window['intrinsic_session']=='2026_11_02/17-28-23'
        assert window['reference_image']=='vasculature'
        assert set(window['images'])=={'vasculature', 'fluorescence'}
        assert window['images']['vasculature'].shape==(H//subsampling, W//subsampling)
        assert window['image_subsampling']==subsampling
        # 2mm over H camera pixels
        assert np.isclose(window['um_per_px'], 2e3/H*subsampling)
        # point "1": latest point set on or before the recording day
        assert window['reference_point']=='1'
        assert np.allclose(window['zero_px'], [to_subsampled_px(10, subsampling),
                                               to_subsampled_px(20, subsampling)])
        assert list(window['reference_points']['used'])==[True, False]
        assert set(window['maps'])=={'altitude-retinotopy', 'azimuth-retinotopy'}
        assert window['areas'].shape==MAP_SHAPE
        assert list(window['areas_table']['area_name'])==['V1', 'LM']
        assert (window['areas']==1).sum()==5*MAP_SHAPE[1]


def test_no_window_module(tmp_path):
    fn = str(tmp_path/'rec.nwb')
    empty_nwb(fn)
    with pynwb.NWBHDF5IO(fn, 'r') as io:
        assert read_window(io.read()) is None


def test_force_replaces_module(tmp_path):
    folder = make_session(str(tmp_path), points=POINTS)
    fn = str(tmp_path/'rec.nwb')
    empty_nwb(fn)
    assert write_window_to_nwb(fn, build_window_module(folder, day='2026_11_03', verbose=False))
    # already there -> skipped without --force
    assert not write_window_to_nwb(fn, build_window_module(folder, day='2026_11_05', verbose=False))
    assert write_window_to_nwb(fn, build_window_module(folder, day='2026_11_05', verbose=False),
                               force=True)
    with pynwb.NWBHDF5IO(fn, 'r') as io:
        assert read_window(io.read())['reference_point']=='2'


def test_session_without_points_maps_segmentation(tmp_path):
    folder = make_session(str(tmp_path), segmentation=False, maps=False)
    fn = str(tmp_path/'rec.nwb')
    empty_nwb(fn)
    write_window_to_nwb(fn, build_window_module(folder, verbose=False))
    with pynwb.NWBHDF5IO(fn, 'r') as io:
        window = read_window(io.read())
        assert window['zero_px'] is None and window['reference_points'] is None
        assert window['maps']=={} and window['areas'] is None
        assert window['reference_image']=='vasculature'


def test_from_DataTable(tmp_path):
    directory = str(tmp_path)
    make_session(directory, subject='16', points=POINTS)
    recording = {'day': '2026_11_06', 'time': '10-00-00', 'subject': 16.0}

    # session found from the subject of metadata.json ("16" == 16.0)
    module = build_window_module_from_DataTable(directory, {'subject': 16.0}, recording,
                                                verbose=False)
    props = module['properties'].to_dataframe().iloc[0]
    assert props['reference_point']=='2'

    # reference point named in the "Recordings" sheet
    module = build_window_module_from_DataTable(directory, {'subject': 16.0},
                                                dict(recording, reference_point='1'), verbose=False)
    assert module['properties'].to_dataframe().iloc[0]['reference_point']=='1'

    # zero_px of the recording replaces the points
    module = build_window_module_from_DataTable(directory, {'subject': 16.0},
                                                dict(recording, zero_px_x=4., zero_px_y=6.),
                                                verbose=False)
    props = module['properties'].to_dataframe().iloc[0]
    assert props['reference_point']=='DataTable'
    assert np.isclose(props['x_px'], to_subsampled_px(4., 2))

    # zero_px of the "Subjects" sheet: replaced by reference-points.json
    module = build_window_module_from_DataTable(directory,
                                                {'subject': 16.0, 'zero_px_x': 4., 'zero_px_y': 6.},
                                                recording, verbose=False)
    assert module['properties'].to_dataframe().iloc[0]['reference_point']=='2'

    # unknown subject -> no module
    assert build_window_module_from_DataTable(directory, {'subject': 17}, recording,
                                              verbose=False) is None


def test_add_window_never_stops_the_build(tmp_path, capsys):
    """ errors (here: a non-existing intrinsic session) do not stop the NWB build """
    nwbfile = pynwb.NWBFile(session_description='test', identifier='test',
            session_start_time=datetime.datetime(2026, 11, 3, tzinfo=datetime.timezone.utc))
    make_session(str(tmp_path), points=POINTS)
    os.remove(os.path.join(str(tmp_path), 'Processed', 'intrinsic_img',
                           '2026_11_02', '17-28-23', 'vasculature.tif'))
    os.remove(os.path.join(str(tmp_path), 'Processed', 'intrinsic_img',
                           '2026_11_02', '17-28-23', 'fluorescence.tif'))
    add_window(nwbfile, str(tmp_path), {'subject': '16'},
               {'day': '2026_11_03'}, verbose=False)
    assert WINDOW_MODULE not in nwbfile.processing


def test_window_plots(tmp_path):
    """ dataviz.window plots from the "window" module (no FOV coordinates in this file) """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from physion.dataviz.window import show_window_with_FOV, show_window_with_areas

    folder = make_session(str(tmp_path), points=POINTS)
    fn = str(tmp_path/'rec.nwb')
    empty_nwb(fn)
    write_window_to_nwb(fn, build_window_module(folder, day='2026_11_03', verbose=False))

    class FakeData: # what the plots use from physion.analysis.read_NWB.Data
        def __init__(self, nwbfile):
            self.nwbfile = nwbfile
        def load_window(self):
            return read_window(self.nwbfile)

    with pynwb.NWBHDF5IO(fn, 'r') as io:
        data = FakeData(io.read())
        fig, AX = plt.subplots(1, 2)
        assert show_window_with_FOV(data, ax=AX[0]) is not None
        assert 'no FOV coordinates' in AX[0].get_title()
        assert show_window_with_areas(data, ax=AX[1], with_names=True) is not None
        plt.close(fig)
