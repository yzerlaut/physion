# %%
import sys, os, shutil
import numpy as np
import pandas as pd

from physion.assembling.dataset import read_spreadsheet


#######################################################
# ── Probe information from a file ───────────────────────
#######################################################
#
#   when the probe information is missing (or wrong) in the settings.xml
#       of the Open Ephys recording, e.g. not saved at the start of the recording,
#       it can be given in the "probe-file" column of the DataTable:
#       path (relative to the DataTable folder) of the probe saved from the
#       Neuropix-PXI plugin of Open Ephys:
#           - probeinterface ".json" (recommended)
#           - SpikeGLX ".imro" (not read by recent probeinterface versions for
#                 the NP2014 probes, use the ".json" in that case)
#   [!!] the probe configuration has to be the one used during the recording

def probe_file_from_table(dataset, i, directory):
    """ path of the probe file of recording "i" in the DataTable (None if not given) """
    if 'probe-file' not in dataset:
        return None
    value = dataset['probe-file'][i]
    if type(value) not in [str, np.str_] or value.strip() in ['', '----']:
        return None # (empty cells are read as NaN)
    return os.path.join(directory, value.strip())


def load_probe_file(probe_file, n_channels=None):
    """
    reads the probe of a ".json" (probeinterface) or ".imro" (SpikeGLX) file,
        keeping only the contacts connected to a recording channel
    """
    import probeinterface as pi

    if not os.path.isfile(probe_file):
        raise FileNotFoundError('probe file not found: %s' % probe_file)

    if probe_file.lower().endswith('.imro'):
        try:
            probe = pi.read_imro(probe_file)
        except ValueError as e:
            raise ValueError('could not read the IMRO file %s (%s)\n'  % (probe_file, e)+\
                    '   -> use the probeinterface ".json" file of the probe instead') from e
    else:
        probes = pi.read_probeinterface(probe_file).probes
        if n_channels is not None and len(probes)>1:
            # several probes: the one with the right number of connected contacts
            probes = [p for p in probes if np.sum(p.device_channel_indices>=0)==n_channels]
        if len(probes)!=1:
            raise ValueError('could not determine the probe to use in %s' % probe_file)
        probe = probes[0]

    if probe.device_channel_indices is None:
        raise ValueError('no channel <-> contact mapping in the probe file %s' % probe_file)
    probe = probe.get_slice(np.flatnonzero(probe.device_channel_indices>=0))

    if n_channels is not None and probe.get_contact_count()!=n_channels:
        raise ValueError('the probe of %s has %i connected contacts, the recording has %i channels' % (
                            probe_file, probe.get_contact_count(), n_channels))
    return probe


def read_recording(npx_path, stream_name, probe_file=None):
    """
    reads the Open Ephys recording (spikeinterface),
        with the probe of "probe_file" if given (instead of the one of the settings.xml)
    """
    from spikeinterface.extractors import read_openephys

    rec = read_openephys(npx_path, stream_name=stream_name)

    if probe_file is not None:
        print("         -> probe information from: %s" % probe_file)
        probe = load_probe_file(probe_file, n_channels=rec.get_num_channels())
        channel_ids = rec.get_channel_ids()
        new_rec = rec.set_probe(probe, group_mode='by_shank')
        if new_rec is not None: # (spikeinterface<0.106 returns a new recording)
            rec = new_rec
        if not np.array_equal(rec.get_channel_ids(), channel_ids):
            # (same channels, in the same order, as the probe channels follow the recording ones)
            rec = rec.rename_channels(channel_ids)
        # probe metadata (model_name, description), not kept by all spikeinterface versions
        info = dict(probe.annotations)
        info.setdefault('model_name', 'unknown probe')
        info.setdefault('description', info['model_name'])
        rec.annotate(probes_info=[info])

    return rec


def run_spike_sorting(self,
                      datatable=None):
    """   
    """
    try: # optional dependency (only needed here)
        import spikeinterface.full as si
        import spikeinterface.sorters as ss
    except ImportError as e:
        raise ImportError('the ephys dependencies are missing -> pip install "physion[ephys]"') from e

    if not os.path.isfile(datatable):
        datatable = self.DataTable_file

    print()
    print(' launching spike sorting for the %s ' % datatable)
    print()

    dataset, _, _ = read_spreadsheet(datatable)
    folder  = os.path.dirname(datatable)

    # --- extract information from the DataTable :
    #    (we extract them from the first protocol, they should be fixed for all)
    rec_name = dataset['Npx-Folder'][0] # the OpenEphys recording folder
    electrode_range = dataset['electrode-range'][0]
    bad_channels = dataset['bad-channels'][0]
    probe_file = probe_file_from_table(dataset, 0, folder)
    npx_path = os.path.join(folder, rec_name)

    print("Reading Open Ephys from:", npx_path)

    # Get Ephys Folder
    rec = read_recording(npx_path,
                         stream_name='Record Node 101#OneBox-100.ProbeA',
                         probe_file=probe_file)
    if not rec.has_probe():
        raise ValueError('no probe information found in the settings.xml of %s\n' % npx_path+\
            '   -> give the probe file (saved from Open Ephys) in the "probe-file" column of the DataTable')

    print("         -> restricting to electrode range %s [...]" % electrode_range)
    e0, e1 = [int(e) for e in electrode_range.split('-')]
    rec = rec.select_channels(rec.get_channel_ids()[e0:e1])

    if type(bad_channels) in [str, np.str_]:
        print("         -> removing n=%i bad channels [...]" % len(bad_channels.split(',')))
        rec = rec.remove_channels(bad_channels.split(','))

    print(" Final number of selected channels:", rec.get_num_channels())

    # Run Sorter
    ks_folder=os.path.join(folder, 'kilosort4_output')
    if os.path.isdir(ks_folder):

        if hasattr(self, 'delBox') and self.delBox.isChecked():
            y = 'yes'
        else:
            y = input(' folder "%s" already exists ! \n Do you want to delete it ? y/[n]' % ks_folder)

        if y in ['y', 'yes']:
            shutil.rmtree(ks_folder)

    if not os.path.isdir(ks_folder):
        print()
        print(' Launching Spike Sorting (through spikeinterface)')
        print()
        sorting = ss.run_sorter(sorter_name='kilosort4', 
                                recording=rec,
                                verbose=True,
                                folder=ks_folder,
                                delete_recording_dat=False)
    else:
        print()
        print(' folder "%s" still exists ! ' % ks_folder)
        print('             remove it manually... ')
        print(' == spike sorting *NOT* launched == ')

# %%

def read_kilosort_output(df):
    """ 
    """
    data = {}

    # ---    raw kilosort output   --- #
    for key in [f for f in os.listdir(df) if '.npy' in f]:
        data[key.replace('.npy','')] = np.load(os.path.join(df, key), allow_pickle=True)

    # ---  tsv files edited by Phy --- #
    for key in [f for f in os.listdir(df) if '.tsv' in f]:
        rd = pd.read_csv(open(os.path.join(df, key)), sep = '\t')
        keys = list(rd.keys())
        for k in keys:
            data[key.replace('.tsv','')+'_'+k] = rd[k]

    # ---    phy output (useless) --- #
    # if os.path.isdir(os.path.join(df, '.phy')):
    #     with open(os.path.join(df, '.phy', 'new_cluster_id.json')) as f:
    #         data['new_cluster_id'] = json.load(f)
    #     with open(os.path.join(df, '.phy', 'state.json')) as f:
    #         data['phy_state'] = json.load(f)

    return data

def find_template_of_cluster(cluster_id, data):
    """ 
    using:
        spike_templates.npy --> template ID for every detected spike (not rewritten by Phy)
        spike_clusters.npy  --> cluster ID for every detected spike (**rewritten** by Phy)

    returns the template waveform (time, channel) of the cluster

    a cluster merged in Phy gathers spikes from several kilosort templates:
        -> we return the spike-count-weighted average of those templates
    """
    values, counts =  np.unique(
        data['spike_templates'][\
            data['spike_clusters']==cluster_id],
        return_counts=True)
    if len(values)>1:
        print('   [i] cluster %i is a merge of templates %s (spike counts: %s)'\
                % (cluster_id, values, counts),
              '--> using their spike-count-weighted average')
    return np.average(data['templates'][values, :, :],
                      axis=0, weights=counts)


def fetch_good_units(data):

    # units manually selected as good in Phy:
    good_units = data['cluster_info_group']=='good'

    cluster_ids = data['cluster_info_cluster_id'][good_units]

    spike_time_indices, templates = [], []
    
    for cluster_id in cluster_ids:

        # getting indices from kilosort:
        spk_time_indices = data['spike_times'][\
                        data['spike_clusters']==cluster_id]

        # put in storage lists:
        spike_time_indices.append(spk_time_indices)
        # we find its spike template:
        templates.append(find_template_of_cluster(cluster_id, data))

    templates = np.array(templates)

    return spike_time_indices, templates


if __name__=='__main__':

    run_spike_sorting(None, 
                      datatable=sys.argv[-1])

# %%
if False:
    import sys
    from physion.ephys.spike_sorting import read_kilosort_output, fetch_good_units
    data = read_kilosort_output(\
                os.path.join('/media/user/DATA2/2026_08_04/',
                        'kilosort4_output', 'sorter_output'))
    #indices, templates = fetch_good_units(data)
    
    print(find_template_of_cluster(152, data))        
# %%
