import os
import numpy as np
import pandas as pd
from scipy import signal

from pynwb.ecephys import (
    ElectricalSeries,
    FeatureExtraction,
    SpikeEventSeries,
)
from hdmf.common import DynamicTable
from physion.ephys.spike_sorting\
      import read_kilosort_output, fetch_good_units,\
             probe_file_from_table, read_recording

def build_args_for_ephys(args, dataset, i, directory):
    args.NPX_folder = os.path.join(directory, dataset['Npx-Folder'][i])
    args.NPX_rec = dataset['Npx-Rec'][i]
    args.LFP, args.MUA, args.Spikes =\
          dataset['LFP'][i], dataset['MUA'][i], dataset['Spikes'][i]
    args.electrode_range, args.electrode_subsampling = dataset['electrode-range'][i], dataset['electrode-subsampling'][i]
    args.bad_channels = dataset['bad-channels'][i]
    args.nStart, args.nStop = dataset['nStart'][i], dataset['nStop'][i]
    # probe information when missing in the settings.xml (optional "probe-file" column)
    args.probe_file = probe_file_from_table(dataset, i, directory)
    args.kilosort_folder = os.path.join(directory,
                              'kilosort4_output', 'sorter_output')
   # to update, hard-coded for now ...
    args.stream_name='Record Node 101#OneBox-100.ProbeA'


def ephys_end_time(args, NIdaq_data):
    """
    if the ephys recording stopped before the end of the NIdaq recording,
        returns the time (in the NIdaq time frame) of the last ephys sample
        (same NIdaq <-> ephys relationship than in "add_ephys")
    otherwise (or if it can not be determined) returns None
    """
    if (NIdaq_data is None) or not hasattr(args, 'nStop'):
        return None
    try:
        from spikeinterface.extractors import read_openephys
        n_samples = read_openephys(args.NPX_folder,
                                   stream_name=args.stream_name).get_num_samples()
    except Exception as e:
        print(' [!!] could not read the ephys recording length (%s) [!!]' % e)
        return None

    if n_samples>=args.nStop:
        return None
    else:
        tstop_NIdaq = len(NIdaq_data['analog'][0])*NIdaq_data['dt']
        # timestamps = np.linspace(0, tstop_NIdaq, nStop-nStart), see "add_ephys"
        return (n_samples-1-args.nStart)*tstop_NIdaq/(args.nStop-args.nStart-1)


#######################################################
# ── Electrode table and landmarks ───────────────────────
#######################################################
#
#   - brain region of each electrode: "location" column (Allen CCF acronyms,
#           e.g. VISp, SUB), "unknown" at the assembling (NWB requires a value),
#           written in a later stage
#   - position of the contacts on the probe (um): "rel_x", "rel_y"
#   - "probe_channel": channel index on the probe (the channel unit used
#           for the "electrode-range" and for the landmarks)
#   - "channel_name": channel id in the recording
#
#   landmarks (e.g. the layer 4 channel): "Landmarks" table in the
#       "Landmarks" processing module, one row per landmark,
#       channel=-1 until it is determined (written in a later stage)

LANDMARKS = ['L4']

def add_electrode_table(nwbfile, device, probe,
                        channel_ids, probe_channels,
                        contact_positions=None,
                        pitch=25.):
    """
    returns the electrode group and the table region of all electrodes

    channel_ids      : channel ids of the kept channels (recording)
    probe_channels   : their index on the probe
    contact_positions: dict with "x" and "y" arrays in um (e.g. the
                       "contact_vector" property of spikeinterface)
    """
    electrode_group = nwbfile.create_electrode_group(
        name        = probe['model_name'],
        description = probe['description']+\
            ' (location of the electrodes: brain regions as Allen CCF acronyms,'+\
            ' rel_x, rel_y: position of the contacts on the probe in um)',
        location    = 'unknown', # brain regions: "location" column of the electrodes
        device      = device,
    )

    nwbfile.add_electrode_column(name='probe_channel',
            description='channel index on the probe')
    nwbfile.add_electrode_column(name='channel_name',
            description='channel id in the recording')

    for i in range(len(channel_ids)):

        if contact_positions is not None:
            rel_x = float(contact_positions["x"][i])
            rel_y = float(contact_positions["y"][i])
        else:
            rel_x, rel_y = 0.0, float(probe_channels[i])*pitch

        nwbfile.add_electrode(
            location      = 'unknown', # written after the assembling
            group         = electrode_group,
            rel_x         = rel_x,
            rel_y         = rel_y,
            probe_channel = int(probe_channels[i]),
            channel_name  = str(channel_ids[i]),
        )

    all_electrodes = nwbfile.create_electrode_table_region(
        region      = list(range(len(channel_ids))),
        description = "Electrodes kept (in the brain + good channels)",
    )
    return electrode_group, all_electrodes


def add_landmarks_table(nwbfile, landmarks=LANDMARKS):
    """
    anatomical/functional landmarks along the probe (in channel unit),
        channel=-1 : not determined yet (written after the assembling)
    """
    table = DynamicTable(name='Landmarks',
            description='landmarks along the probe (channel: index on '+\
                        'the probe, -1 if not determined)')
    table.add_column(name='landmark', description='name of the landmark, e.g. L4')
    table.add_column(name='channel', description='channel index on the probe')
    table.add_column(name='method', description='how the landmark was determined')
    table.add_column(name='date', description='when the landmark was determined')
    for landmark in landmarks:
        table.add_row(landmark=landmark, channel=-1, method='', date='')

    module = nwbfile.create_processing_module(
        name        = 'Landmarks',
        description = 'landmarks along the probe',
    )
    module.add(table)


def process_in_chunks(rec, process_chunk, n_out_channels,
                      resampling_factor=24,
                      chunk_duration=10., # s
                      margin=1., # s
                      n_jobs=4,
                      desc=''):
    """
    loops over the recording in chunks (with margins to avoid boundary artefacts),
        "process_chunk" filters a chunk (time, channels) sampled at full rate
        and we keep one sample every "resampling_factor"

    -> memory usage only scales with the chunk size (not the recording length)

    returns the (time, channels) array downsampled by "resampling_factor"
    """
    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm

    n = rec.get_num_frames()
    fs = rec.get_sampling_frequency()
    # chunks and margins as multiples of the resampling factor
    #    (so that the downsampled samples are the ones of "timestamps[::resampling_factor]")
    chunk = int(chunk_duration*fs/resampling_factor)*resampling_factor
    m = int(margin*fs/resampling_factor)*resampling_factor

    output = np.zeros((int(np.ceil(n/resampling_factor)), n_out_channels),
                      dtype=np.float32)

    def run(start):
        end = min(start+chunk, n)
        s0, s1 = max(start-m, 0), min(end+m, n)
        # raw data type (int16), the conversion to float is done in "process_chunk"
        x = rec.get_traces(start_frame=s0, end_frame=s1)
        y = process_chunk(x, fs)
        output[start//resampling_factor:int(np.ceil(end/resampling_factor))] =\
                y[start-s0:end-s0:resampling_factor]

    starts = range(0, n, chunk)
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        for _ in tqdm(executor.map(run, starts),
                      total=len(starts), desc=desc, unit='chunk'):
            pass

    return output


def antialiasing(x, fs, resampling_factor):
    """ 
    lowpass before downsampling,
        same filter than scipy.signal.decimate (used by spikeinterface.resample):
        Chebyshev type I of order 8 at 0.8 of the new Nyquist frequency, zero-phase
    """
    sos = signal.cheby1(8, 0.05, 0.8*fs/2./resampling_factor, fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x, axis=0)


def LFP_chunk(band, resampling_factor):
    """ lowpass filter at full rate (the highpass is applied after downsampling) """
    def func(x, fs):
        sos = signal.butter(5, band[1], btype='lowpass', fs=fs, output='sos')
        return antialiasing(signal.sosfiltfilt(sos, x.astype(np.float32), axis=0),
                            fs, resampling_factor)
    return func


def MUA_chunk(band, channel_groups, resampling_factor):
    """ 
    bandpass, rectify, average over groups of channels

    one group at a time: the filtering of all channels at once (~400 channels)
        takes several GB per chunk
    """
    def func(x, fs):
        sos = signal.butter(5, band, btype='bandpass', fs=fs, output='sos')
        y = np.zeros((x.shape[0], len(channel_groups)), dtype=np.float32)
        for i, g in enumerate(channel_groups):
            y[:,i] = np.abs(signal.sosfiltfilt(sos, x[:,g].astype(np.float32),
                                                 axis=0)).mean(axis=1)
        return antialiasing(y, fs, resampling_factor)
    return func


def build_channel_groups(probe_channels, electrode_range, subsampling,
                         contact_positions=None):
    """
    groups of "subsampling" neighboring channels, for the MUA (average over the group)
        and the LFP (first channel of the group)

    the groups are defined on the probe channels of the electrode range
        (BEFORE removing the bad channels): [e0, e0+n), [e0+n, e0+2n), ...
        a bad channel is just missing in its group (otherwise all following
        groups would be shifted, and some would join non-neighboring contacts:
        e.g. on Neuropixels 2.0 multi-shank probes, the channels come in blocks
        of 48 contacts, alternating between shanks and depths)

    probe_channels   : index on the probe of the kept channels (no bad channels)
    electrode_range  : (e0, e1)
    contact_positions: dict with "x" and "y" arrays (um) of the kept channels,
                        to check that each group gathers neighboring contacts

    returns: groups (list of arrays of indices in the kept channels),
             first_channels (index in the kept channels of the first channel of each group)
    """
    probe_channels = np.asarray(probe_channels)
    e0, e1 = electrode_range
    groups = []
    for start in range(e0, e1, subsampling):
        members = np.flatnonzero((probe_channels>=start) &\
                                 (probe_channels<start+subsampling))
        if len(members)>0: # (fully bad groups are dropped)
            groups.append(members)
    first_channels = np.array([g[0] for g in groups], dtype=int)

    if contact_positions is not None:
        x, y = np.asarray(contact_positions['x']), np.asarray(contact_positions['y'])
        # spatial extent of each group vs. the typical one of complete groups
        #   (more than one row of contacts in depth, or contacts on different shanks)
        span = np.array([[np.ptp(x[g]), np.ptp(y[g])] for g in groups])
        full = np.array([len(g)==subsampling for g in groups])
        ref_y = np.median(span[full,1]) if np.any(full) else np.median(span[:,1])
        dy = np.diff(np.unique(y))
        row_pitch = dy.min() if len(dy)>0 else 0.
        wrong = np.flatnonzero((span[:,1]>ref_y+row_pitch) | (span[:,0]>100.))
        if len(wrong)>0:
            print(' [!!] %i channel groups (subsampling=%i) gather non-neighboring contacts [!!]' % (
                        len(wrong), subsampling))
            g = groups[wrong[0]]
            print('      e.g. probe channels %s, at (x, y) = %s um' % (
                [int(c) for c in probe_channels[g]],
                [(float(xx), float(yy)) for xx, yy in zip(x[g], y[g])]))
            print('      -> choose a subsampling that divides the channel blocks of the probe')

    return groups, first_channels


def get_contact_positions(siRec):
    """ contact positions (um) of the recording channels, dict with "x" and "y" arrays """
    contact_vector = siRec.get_property('contact_vector') # older spikeinterface versions
    if contact_vector is not None:
        return contact_vector
    elif siRec.has_probe():
        locations = siRec.get_channel_locations()
        return {'x':locations[:,0], 'y':locations[:,1]}
    else:
        return None


def add_ephys(nwbfile, args,
            metadata=None,
            LFP_BAND = [0.5, 300.0],
            MUA_BAND = [300.0, 6000.0],
            resampling_factor = 24, # int,  gives a resampled_rate = 1250,
            chunk_duration = 10., # s, processing window (memory ~ chunk size)
            n_jobs = 4):
    """
    See:
    https://pynwb.readthedocs.io/en/dev/tutorials/domain/ecephys.html
    """
    try: # optional dependency (only needed here)
        import spikeinterface.full as si
    except ImportError as e:
        raise ImportError('the ephys dependencies are missing -> pip install "physion[ephys]"') from e


    #   load the open-ephys data
    #       (with the probe of the "probe-file" column of the DataTable if given)
    siRec = read_recording(args.NPX_folder,
                           stream_name=args.stream_name,
                           probe_file=getattr(args, 'probe_file', None))

    #   load the probe info
    #   (recent spikeinterface (0.105) attaches the probe to the recording,
    #       the "probes_info" annotation is only there for older versions)
    probes = siRec.get_annotation('probes_info')
    if probes is None:
        if not siRec.has_probe():
            raise ValueError('no probe information found in the settings.xml of %s\n' % args.NPX_folder+\
                '   -> give the probe file (saved from Open Ephys) in the "probe-file" column of the DataTable')
        probes = [p.annotations for p in siRec.get_probegroup().probes]

    #       [!!] for later:
    # for probe in probes: 
    # rec = rec.set_probe(probe, group_mode="by_shank")
    probe = probes[0]

    # timestamps over the full aligned window [nStart, nStop]
    #   (this defines the NIdaq <-> ephys sample relationship)
    if not hasattr(args, 'tstop_NIdaq'):
        print()
        print(50*'-')
        print(' [!!]  no NIdaq tstop value available ... ')
        print('         --> can not put the proper timestamps of the data')
        print('                     (so putting non-sense)    ')
        print(50*'-')
        print()
        timestamps = np.arange(args.nStop-args.nStart)
    else:
        timestamps = np.linspace(0, args.tstop_NIdaq,
                                 args.nStop-args.nStart)

    # if the ephys recording stopped before the end of the NIdaq recording,
    #   we keep only the recorded part (and the corresponding timestamps)
    nEnd = min(args.nStop, siRec.get_num_samples())
    if nEnd<args.nStop:
        print()
        print(50*'-')
        print(' [!!]  ephys recording stopped before the end of the NIdaq recording')
        print('         --> keeping only the recorded part: %.1fs / %.1fs ' % (
                    timestamps[nEnd-args.nStart-1], timestamps[-1]))
        print(50*'-')
        print()
        timestamps = timestamps[:nEnd-args.nStart]

    #   create the device
    description = "Neuropixels 2.0 probes with OneBox System\n"+\
            "  recorded in the folder **%s**\n" % args.NPX_folder+\
            "  aligned to NIDAQ with samples: nStart=%i, nStop=%i, " % (args.nStart, args.nStop)
    if nEnd<args.nStop:
        description += "\n  [!!] ephys recording stopped before the end of the NIDAQ recording:"+\
            " data truncated at sample nEnd=%i (%i samples missing)," % (nEnd, args.nStop-nEnd)+\
            " i.e. data available until t=%.3fs (instead of t=%.3fs)" % (timestamps[-1],
                    args.tstop_NIdaq if hasattr(args, 'tstop_NIdaq') else args.nStop-args.nStart-1)
    device = nwbfile.create_device(
                        name="Neuropixels OneBox",
                        description=description,
                        manufacturer='imec',
                    )

    # restrict to protocol
    siRec = siRec.frame_slice(start_frame=args.nStart,
                              end_frame=nEnd)

    # 1) 
    # ── restrict to electrode range and remove bad channels ─────────────────

    print("         -> restricting to electrode range [...]")
    e0, e1 = [int(e) for e in args.electrode_range.split('-')]
    probe_channel_ids = list(siRec.get_channel_ids()) # all channels of the probe
    siRec = siRec.select_channels(siRec.get_channel_ids()[e0:e1])

    print("         -> removing bad channels [...]")
    if type(args.bad_channels) in [str, np.str_]:
        bad_channel_ids = args.bad_channels.split(',')
        siRec = siRec.remove_channels(bad_channel_ids)

    # 2)
    # ── build Electrode table ───────────────────────────────────────────────
    # 
    print("         -> building corresponding electrode table [...]")
    channel_ids = siRec.get_channel_ids()
    np.save(os.path.join(args.NPX_folder,
            'channel_ids_in_%s' % os.path.basename(args.filename).replace('nwb','py')), channel_ids)
    probe_channels = [probe_channel_ids.index(c) for c in channel_ids]
    contact_positions = get_contact_positions(siRec)
    electrode_group, all_electrodes = add_electrode_table(nwbfile, device, probe,
            channel_ids,
            probe_channels,
            contact_positions=contact_positions)

    add_landmarks_table(nwbfile)

    # 3)
    #######################################################
    # ── add Spikes ───────────────────────────────────────
    #######################################################
    if args.Spikes=='Yes':

        if os.path.isdir(args.kilosort_folder):

            # ---- read the spike sorting output from ks & phy ---- #
            # only units that have been set as "good" in manual sorting #
            data = read_kilosort_output(args.kilosort_folder)
            spike_time_indices, templates = fetch_good_units(data)

            #     ---  Spiking Module ---      #
            spiking_module = nwbfile.create_processing_module(
                name        = "Spiking",
                description = "Single Unit Module ",
            )

            print("         -> writing single-unit spike times [...]")
            #     ---  Spike times  ---        #
            for unit_id, spk_time_indices in enumerate(spike_time_indices):

                cond = (spk_time_indices>=args.nStart) &\
                            (spk_time_indices<nEnd)

                # we translate the into spike times
                spike_times = [timestamps[s-args.nStart]\
                                for s in spk_time_indices[cond]]
                # we now add to the NWB file
                nwbfile.add_unit(spike_times=spike_times,
                                electrode_group=electrode_group)

            #    ---   Spike templates   ---       #
            print("         -> writing single-unit spiking template [...]")

            # "features" should be --> time, channel, features
            #       whereas "templates" is (id, time, channel)
            spike_waveforms = FeatureExtraction(
                name="single-unit Waveforms",
                electrodes=all_electrodes,
                description=['cluster #%i' for i in range(templates.shape[0])],
                times=np.arange(templates.shape[1])/30e3,
                features=np.array([
                    [templates[:,i,k] for k in np.arange(templates.shape[2])]\
                        for i in range(templates.shape[1])])
                )
            spiking_module.add(spike_waveforms)

        else:
            print(2*"\n")
            print('   kilosort folder "%s" COULD NO BE FOUND ! ' % args.kilosort_folder)
            print(2*"\n")

    ####################################################
    ##### FROM NOW ON --> sub-selection of channels ####
    ####################################################
    if (args.LFP=='Yes') or (args.MUA=='Yes'):

        print("         -> subsampling channels for MUA and LFP [...]")

        # channel subsampling: groups of neighboring channels on the probe
        #   (defined before removing the bad channels, see build_channel_groups)
        channel_groups, elecSubsampling = build_channel_groups(probe_channels,
                                                    (e0, e1),
                                                    int(args.electrode_subsampling),
                                                    contact_positions=contact_positions)
        electrodes = nwbfile.create_electrode_table_region(
            region      = [int(e) for e in elecSubsampling],
            description = "Chosen electrodes in the range %s with subsampling %s" %\
                    (args.electrode_range, args.electrode_subsampling),
        )

        # resampling rate for those
        resample_rate = int(siRec.get_sampling_frequency()\
                                    /resampling_factor)

    # 4)
    #######################################################
    # ── add Multi-Unit Activity ──────────────────────────
    #######################################################
    if args.MUA=='Yes':

        print("         -> computing and writing Multi-Unit Activity [...]")

        # strategy to subsample, we do it on all channels,
        #      but we average those in between the contacts we don't keep
        #      (channel_groups: see build_channel_groups above)
        mua_traces = process_in_chunks(siRec,
                            MUA_chunk(MUA_BAND, channel_groups, resampling_factor),
                            len(channel_groups),
                            resampling_factor=resampling_factor,
                            chunk_duration=chunk_duration,
                            n_jobs=n_jobs,
                            desc='           MUA')

        # ── Build NWB MUA objects ───────────────────────────────────────
        mua_es = ElectricalSeries(
            name          = "MUA",
            data          = mua_traces,
            electrodes    = electrodes,
            timestamps    = timestamps[::resampling_factor],
            conversion    = 1e-6,   # µV → V
            description   = (
                f"MUA signal in uV "
                f"electrode channels : {args.electrode_range}"
                f"electrode subsampling: {args.electrode_subsampling}"
                f"MUA band ({MUA_BAND[0]}–{MUA_BAND[1]} Hz, "
                f"Butterworth order 5, zero-phase), rectified, averaged over the "
                f"groups of subsampled electrodes, "
                f"downsampled to {resample_rate} Hz. "
            ),
        )
    
        mua_module = nwbfile.create_processing_module(
            name        = "MUA",
            description = "Multi-Unit-Activity computed from raw electrophysiology data",
        )
        mua_module.add(mua_es)


    # 5)
    #######################################################
    # ── add Local Field Potential  ───────────────────────
    #######################################################
    if args.LFP=='Yes':

        print("         -> computing and writing LFP band [...]")

        # subsampling on the chosen electrodes
        siRec = siRec.select_channels(
            channel_ids = siRec.get_channel_ids()[elecSubsampling]
        ) 

        # ── 1. lowpass filter (full rate) + downsampling, in chunks
        lfp_traces = process_in_chunks(siRec,
                            LFP_chunk(LFP_BAND, resampling_factor),
                            len(elecSubsampling),
                            resampling_factor=resampling_factor,
                            chunk_duration=chunk_duration,
                            n_jobs=n_jobs,
                            desc='           LFP')

        # ── 2. highpass filter on the downsampled data (all at once, no chunk boundaries)
        print('           -> highpass filtering')
        sos = signal.butter(5, LFP_BAND[0], btype='highpass',
                            fs=siRec.get_sampling_frequency()/resampling_factor,
                            output='sos')
        lfp_traces = signal.sosfiltfilt(sos, lfp_traces, axis=0).astype(np.float32)

        # ── 3. Build NWB LFP objects ───────────────────────────────────────
        lfp_es = ElectricalSeries(
            name          = "LFP",
            data          = lfp_traces,
            electrodes    = electrodes,
            timestamps    = timestamps[::resampling_factor],
            conversion    = 1e-6,   # µV → V
            description   = (
                f"LFP signal in uV "
                f"electrode channels : {args.electrode_range}"
                f"electrode subsampling: {args.electrode_subsampling}"
                f"LFP band ({LFP_BAND[0]}–{LFP_BAND[1]} Hz, "
                f"Butterworth order 5, zero-phase: lowpass at full rate, "
                f"highpass after downsampling), "
                f"downsampled to {resample_rate} Hz. "
            ),
        )
    
        lfp_module = nwbfile.create_processing_module(
            name        = "LFP",
            description = "Local-Field Potential computed from raw electrophysiology data",
        )
        lfp_module.add(lfp_es)


if __name__=='__main__':

    print('test')
