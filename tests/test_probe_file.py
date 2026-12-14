"""
probe information from a file ("probe-file" column of the DataTable),
    when it is missing in the settings.xml of the Open Ephys recording
"""
import numpy as np
import pandas as pd
import pytest

si = pytest.importorskip('spikeinterface.full')
pi = pytest.importorskip('probeinterface')
import spikeinterface.extractors

from physion.ephys.spike_sorting import probe_file_from_table, read_recording

N = 384

def write_probe(fn, n_connected=N):
    """
    a two-shank probe (2x 400 contacts), as saved by Open Ephys (probeinterface json):
        all contacts, the unconnected ones with device_channel_index=-1,
        channels alternating between shanks by blocks of 48 (as NP2014)
    """
    probe = pi.generate_multi_shank(num_shank=2, shank_pitch=[250, 0],
                    num_columns=2, num_contact_per_column=200,
                    xpitch=32, ypitch=15, contact_shapes='square',
                    contact_shape_params={'width':12})
    probe.annotate(model_name='NP2014', description='Neuropixels 2.0 - Multishank')
    indices = -np.ones(probe.get_contact_count(), dtype=int)
    for channel in range(n_connected):
        block, k = divmod(channel, 48)
        shank, depth_block = block%2, block//2
        indices[shank*400 + depth_block*48 + k] = channel
    probe.set_device_channel_indices(indices)
    pi.write_probeinterface(fn, probe)
    return probe


@pytest.fixture
def recording(monkeypatch):
    """ an Open Ephys recording without probe information """
    rec = si.NumpyRecording([np.zeros((100, N), dtype='int16')], 30000.,
                    channel_ids=np.array(['CH%i' % (i+1) for i in range(N)]))
    monkeypatch.setattr(spikeinterface.extractors, 'read_openephys',
                        lambda folder, stream_name: rec)
    return rec


def test_probe_from_json(tmp_path, recording):
    fn = str(tmp_path/'probe.json')
    probe = write_probe(fn)
    rec = read_recording('folder', 'stream', probe_file=fn)

    # channels unchanged
    assert list(rec.get_channel_ids())==list(recording.get_channel_ids())
    # channel i at the position of the contact connected to channel i
    for channel in [0, 47, 48, 96, 383]:
        contact = np.flatnonzero(probe.device_channel_indices==channel)[0]
        assert np.allclose(rec.get_channel_locations()[channel],
                           probe.contact_positions[contact])
    # one group per shank
    assert list(rec.get_channel_groups()[[0, 48, 96]])==[0, 1, 0]
    assert rec.get_annotation('probes_info')[0]['model_name']=='NP2014'


def test_wrong_number_of_channels(tmp_path, recording):
    fn = str(tmp_path/'probe.json')
    write_probe(fn, n_connected=192)
    with pytest.raises(ValueError, match='192 connected contacts'):
        read_recording('folder', 'stream', probe_file=fn)


def test_missing_probe_file(recording):
    with pytest.raises(FileNotFoundError):
        read_recording('folder', 'stream', probe_file='/no/such/probe.json')


def test_probe_file_column(tmp_path):
    # no column: no probe file
    assert probe_file_from_table(pd.DataFrame({'Npx-Folder':['rec']}), 0, 'dir') is None
    # empty cells (read as NaN) or placeholder: no probe file
    dataset = pd.DataFrame({'probe-file':[np.nan, '----', 'probes/probe.json']})
    assert probe_file_from_table(dataset, 0, 'dir') is None
    assert probe_file_from_table(dataset, 1, 'dir') is None
    # relative to the DataTable folder
    assert probe_file_from_table(dataset, 2, 'dir')=='dir/probes/probe.json'
