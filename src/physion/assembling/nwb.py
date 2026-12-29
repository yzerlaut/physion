import os, sys, pathlib, shutil, datetime, tempfile, json
from PIL import Image
import numpy as np

import pynwb
from hdmf.data_utils import DataChunkIterator
from dateutil.tz import tzlocal

from physion.behavior.locomotion import compute_speed
from physion.analysis.tools import resample, resample_signal
from physion.utils.paths import python_path
from physion.visual_stim.build import build_stim_from_recording, is_image_key,\
        is_vse_key, is_protocol_data_key, VISUAL_STIM_IMAGES

from physion.utils.camera import CameraData
from physion.imaging.folders import session_imaging_folders

from .subject import reformat_props, cleanup_keys, subject_template
from .add_ophys import add_ophys # optical physiology
from .add_ephys import build_args_for_ephys, add_ephys,\
        ephys_end_time # electrophysiology
from .add_window import add_window # window imaging (intrinsic session)
from .realign_from_photodiode import realign_from_photodiode
from .dataset import read_spreadsheet, read_metadata
from .tools import build_subsampling_from_freq, StartTime_to_day_seconds

ALL_MODALITIES = ['raw_CaImaging', 'processed_CaImaging',
                  'raw_FaceCamera', 'Pupil', 'FaceMotion',
                  'Neuropixels',
                  'VisualStim',
                  'Locomotion'] 


def build_NWB_func(args, Subject=None):
    """
    build the NWB file of the recording in "args.datafolder"

    each modality is added by its own function below
    """
    if args.verbose:
        print()
        print('=> Initializing NWB file for "%s" [...]' % args.datafolder)

    metadata, protocol, session_description, identifier, start_time =\
            prepare_metadata(args)
    subject, subject_props = build_subject(args, metadata, Subject)
    nwbfile = create_nwbfile(metadata, protocol, session_description,
                             identifier, start_time, subject, subject_props)

    if not hasattr(args, 'filename') or args.filename=='':
        if args.destination_folder=='':
            args.filename = os.path.join(pathlib.Path(args.datafolder).parent,
                                         '%s.nwb' % identifier)
        else:
            args.filename = os.path.join(args.destination_folder,
                                         '%s.nwb' % identifier)

    
    manager = pynwb.get_manager() # we need a manager to link raw and processed data

    NIdaq_Tstart, NIdaq_data = load_NIdaq(args)

    add_locomotion(nwbfile, metadata, NIdaq_data, args)
    add_optogenetics(nwbfile, metadata, NIdaq_data)
    # (the realignement from the photodiode updates the metadata)
    metadata = add_visual_stimulation(nwbfile, metadata, NIdaq_data, args)
    add_FaceCamera(nwbfile, metadata, NIdaq_Tstart, args)
    add_neuropixels(nwbfile, metadata, NIdaq_data, args)
    add_CaImaging(nwbfile, metadata, args)

    # window imaging (intrinsic session of the mouse), when built from a DataTable
    if (Subject is not None) and (getattr(args, 'window_info', None) is not None):
        add_window(nwbfile, *args.window_info, verbose=args.verbose)

    return write_nwbfile(nwbfile, manager, args)


#################################################
####         PREPARING THE METADATA       #######
#################################################

def prepare_metadata(args):

    metadata = read_metadata(args.datafolder)

    key_not_included_session_description = ['date', 'time', 'protocol', 'experimenter', 
                                             'lab', 'institution', 'notes']
    session_description = str({k: metadata[k] for k in metadata.keys() 
                               if k not in key_not_included_session_description})

    # add visual stimulation protocol parameters to the metadata:
    if os.path.isfile(os.path.join(args.datafolder, 'protocol.json')):
        with open(os.path.join(args.datafolder, 'protocol.json'),
                  'r', encoding='utf-8') as f:
            protocol = json.load(f)

        if protocol['Presentation']=='multiprotocol':
            # for multi-protocols we rebuild subprotocol parameters for security
            protocol['no-window'] = True
            #   (the image files can be missing: the images of visual-stim.npy replace them)
            fn = os.path.join(args.datafolder, 'visual-stim.npy')
            stored_images = {}
            if os.path.isfile(fn):
                VisualStim = np.load(fn, allow_pickle=True).item()
                stored_images = {key:VisualStim[key] for key in VisualStim
                                    if is_image_key(key)}
            stim = build_stim_from_recording(protocol, stored_images,
                                             verbose=args.verbose)
            protocol = stim.protocol

        # we add all protocol parameters to the metadata:
        for key in protocol:
            metadata[key] = protocol[key]
    else:
        protocol = {'name':metadata['protocol']}

    # some cleanup
    if 'date' not in metadata:
        metadata['date'] = metadata['filename'][-19:-9]
        metadata['time'] = metadata['filename'][-8:]

    # replace by day and time in metadata !!
    if os.path.sep in args.datafolder:
        sep = os.path.sep
    else:
        sep = '/' # a weird behavior on Windows

    day = [int(i) for i in metadata['date'].split('_')]
    Time = [int(i) for i in metadata['time'].split('-')]
    identifier = metadata['date']+'-'+metadata['time']
    start_time = datetime.datetime(*day, *Time, tzinfo=tzlocal())

    return metadata, protocol, session_description, identifier, start_time


def build_subject(args, metadata, Subject=None):
    # --------------------------------------------------------------
    #                       subject info 
    # --------------------------------------------------------------
    if Subject is not None:
        subject_props = reformat_props(Subject, 
                                       debug=args.verbose) 
    else:

        subject_props = subject_template.copy()
        # in case if was filled in the "metadata.json" --> keep !
        if metadata['subject_ID'] != "demo-Mouse":
            subject_props['subject_id'] = metadata["subject_ID"]
        
    # some cleanup -- + calculating "age" here:
    cleanup_keys(subject_props, metadata, 
                 debug=args.verbose)
    # --------------------------------------------------------------
    #    ---------  building the pynwb subject object   ----------
    # --------------------------------------------------------------
    subject = pynwb.file.Subject(description=subject_props['description'],
                                 age=subject_props['age'],
                                 subject_id=subject_props['subject_id'],
                                 sex=subject_props['sex'],
                                 genotype=subject_props['genotype'],
                                 species=subject_props['species'],
                                 weight=subject_props['weight'],
                                 strain=subject_props['strain'],
                                 date_of_birth=\
        datetime.datetime(*subject_props['Date-of-Birth'], tzinfo=tzlocal()))

    return subject, subject_props


def create_nwbfile(metadata, protocol, session_description,
                   identifier, start_time, subject, subject_props):
    nwbfile = pynwb.NWBFile(\
                identifier=identifier,
                session_description=session_description,
                experiment_description=metadata['protocol'],
                experimenter=metadata['experimenter'] if ('experimenter' in protocol) else '',
                lab=metadata['lab'],
                protocol=str({k: protocol[k] for k in protocol if len(k)<66}),
                institution=metadata['institution'],
                notes=metadata['notes'],
                virus=subject_props['virus'],
                surgery=subject_props['surgery'],
                session_start_time=start_time,
                subject=subject,
                source_script=str(pathlib.Path(__file__).resolve()),
                source_script_file_name=str(pathlib.Path(__file__).resolve()),
                file_create_date=\
                   datetime.datetime.now(datetime.UTC).replace(tzinfo=tzlocal()))

    return nwbfile


#################################################
####         IMPORTING NI-DAQ data        #######
#################################################

def load_NIdaq(args):
    if args.verbose:
        print('=> Loading NIdaq.start timestamps data for "%s" [...]' % args.datafolder)
    try:
        NIdaq_Tstart = np.load(os.path.join(args.datafolder, 'NIdaq.start.npy'))[0]
    except FileNotFoundError:
        print('   [!!] No NI-DAQ data found [!!] ')
        print('      -----> Not able to build NWB file for "%s"' % args.datafolder)
        raise BaseException

    st = datetime.datetime.fromtimestamp(NIdaq_Tstart).strftime('%H:%M:%S.%f')
    true_tstart = StartTime_to_day_seconds(st)
    
    if args.verbose:
        print('=> Loading NIdaq data for "%s" [...]' % args.datafolder)
    try:
        NIdaq_data = np.load(os.path.join(args.datafolder, 'NIdaq.npy'), 
                             allow_pickle=True).item()
    except FileNotFoundError:
        print('\n   [!!] No NI-DAQ data found [!!] \n')
        NIdaq_data = None

    return NIdaq_Tstart, NIdaq_data


#################################################
####         Locomotion                   #######
#################################################

def add_locomotion(nwbfile, metadata, NIdaq_data, args):

    if ('Locomotion' in args.modalities) and\
        ( ('Locomotion' in metadata) and (metadata['Locomotion'] )
                    or ( ('NIdaq' in metadata) and metadata['NIdaq'] ) ):
        # --> compute running speed from binary NI-daq signal and storing it

        # can we use a previously calculated speed ? (because that's a bit long...)
        if (not args.force_recalculation_of_speed) and\
            os.path.isfile(os.path.join(args.datafolder, 'locomotion.npy')):

            if args.verbose:
                print('=> Using pre-computed running-speed for "%s" [...]' % args.datafolder)

            L = np.load(os.path.join(args.datafolder, 'locomotion.npy'), 
                         allow_pickle=True).item()
            speed, running_sampling = L['speed'], L['running_sampling']

        else:
            # --> compute the speed !

            if args.verbose:
                print('=> Computing and storing running-speed for "%s" [...]' % args.datafolder)

            if 'NIdaq-acquisition-frequency' in metadata:
                # OLD WAY FOR BACKWARD COMPATIBILITY
                from physion.behavior.locomotion import legacy_speed_calculation 
                running_sampling, speed = legacy_speed_calculation(NIdaq_data, metadata, args)
            elif args.force_legacy_speed_calculation:
                metadata['NIdaq-acquisition-frequency'] = metadata['NIdaq']['acquisition-frequency']
                from physion.behavior.locomotion import legacy_speed_calculation 
                running_sampling, speed = legacy_speed_calculation(NIdaq_data, metadata, args)
            else:

                # find the two digital channels of the rotary encoder for locomotion
                chan1 = np.flatnonzero(np.array(metadata['NIdaq']['digital-inputs']['line-labels'])=='locomotion-channel1')[0]
                chan2 = np.flatnonzero(np.array(metadata['NIdaq']['digital-inputs']['line-labels'])=='locomotion-channel2')[0]

                binary = NIdaq_data['digital'][chan1]*1+2*NIdaq_data['digital'][chan2]

                if 'treadmill' in metadata:
                    speed = compute_speed(binary,
                            acq_freq=float(metadata['NIdaq']['acquisition-frequency']),
                            radius_position_on_disk=float(metadata['treadmill']['radius-position-on-disk-cm']))
                elif 'rotating-disk' in metadata:
                    speed = compute_speed(binary,
                        acq_freq=float(metadata['NIdaq']['acquisition-frequency']),
                        radius_position_on_disk=float(metadata['rotating-disk']['radius-position-on-disk-cm']))
                else:
                    print(" [!!] Problem calculating speed [!!] ")    
                

                _, speed = resample_signal(speed,
                                        original_freq=float(metadata['NIdaq']['acquisition-frequency']),
                                        new_freq=args.running_sampling,
                                        pre_smoothing=2./args.running_sampling)
                running_sampling = args.running_sampling

            np.save(os.path.join(args.datafolder, 'locomotion.npy'),
                    dict(speed=speed, running_sampling=running_sampling))

        running = pynwb.TimeSeries(name='Running-Speed',
                                   data = np.reshape(speed, (len(speed),1)),
                                   starting_time=0.,
                                   unit='cm/s',
                                   rate=running_sampling)
        nwbfile.add_acquisition(running)


#################################################
####            OPTOGENETICS              #######
#################################################

def add_optogenetics(nwbfile, metadata, NIdaq_data):

    # the optogenetic stimulation is stored whenever the NIdaq records
    #   the copy of the LED activation (independently of the protocol name)
    try:
        line_labels = np.array(metadata['NIdaq']['digital-inputs']['line-labels'])
    except (KeyError, TypeError):
        line_labels = np.array([])

    if (NIdaq_data is not None) and\
            ('copy-LED-optogenetics-activation' in line_labels):

        # find the channel that has the LED copy
        chan = np.flatnonzero(line_labels=='copy-LED-optogenetics-activation')[0]

        led = nwbfile.create_device(name="LED",
                                    description=metadata['LED']['description'] if 'LED' in metadata else '',
                                    manufacturer=metadata['LED']['manufacturer'] if 'LED' in metadata else '')
        ogen_stim_site = pynwb.ogen.OptogeneticStimulusSite(
                        name="OptogeneticStimulusSite",
                        device=led,
                        description=" ",
                        excitation_lambda=metadata['LED']['wavelength'] if 'LED' in metadata else 0.0,
                        location=metadata['LED']['fiber-location'] if 'LED' in metadata else 'VIS')
        nwbfile.add_ogen_site(ogen_stim_site)

        ogen_series = pynwb.ogen.OptogeneticSeries(
                            name="OptogeneticSeries",
                            data=NIdaq_data['digital'][chan].astype(int),
                            site=ogen_stim_site,
                            rate=float(metadata['NIdaq']['acquisition-frequency']))

        nwbfile.add_stimulus(ogen_series)


#################################################
####         Visual Stimulation           #######
#################################################

def add_visual_stimulation(nwbfile, metadata, NIdaq_data, args):
    """
    returns the metadata (updated by the realignement from the photodiode)
    """

    if (metadata['VisualStim'] and ('VisualStim' in args.modalities))\
            and os.path.isfile(os.path.join(args.datafolder, 'visual-stim.npy')):

        # using Annotation TimeSeries to store the protocol parameter file
        if os.path.isfile(os.path.join(args.datafolder, 'protocol.json')):
            with open(os.path.join(args.datafolder, 'protocol.json'),
                      'r', encoding='utf-8') as f:
                protocol = json.load(f)
            nwbfile.add_trial_column(name="stim", description=str(protocol))
            nwbfile.add_trial(0., 1., stim=str(protocol))

            if protocol['Presentation']=='multiprotocol':
                i = 1
                fns = os.path.join(args.datafolder, 'subprotocols', 'Protocol-%i.json' % i)
                while os.path.isfile(fns):
                    with open(fns, 'r', encoding='utf-8') as f:
                        p = json.load(f)
                    nwbfile.add_trial(i+0., i+1., stim=str(p))
                    i+=1
                    fns = os.path.join(args.datafolder, 'subprotocols', 'Protocol-%i.json' % i)


        if NIdaq_data is not None:
            # preprocessing photodiode signal
            if 'NIdaq-acquisition-frequency' in metadata:
                # OLD WAY FOR BACKWARD COMPATIBILITY
                _, Psignal = resample_signal(NIdaq_data['analog'][0],
                                            original_freq=float(metadata['NIdaq-acquisition-frequency']), pre_smoothing=2./float(metadata['NIdaq-acquisition-frequency']),
                                            new_freq=args.photodiode_sampling)
            else:

                chan = np.flatnonzero(np.array(metadata['NIdaq']['analog-inputs']['channel-labels'])=='photodiode-signal-from-screen')[0]
                _, Psignal = resample_signal(NIdaq_data['analog'][chan],
                                            original_freq=float(metadata['NIdaq']['acquisition-frequency']),
                                            pre_smoothing=2./float(metadata['NIdaq']['acquisition-frequency']),
                                            new_freq=args.photodiode_sampling)

            if args.reverse_photodiodeSignal:
               Psignal *=-1 # reversing sign on the setup
	
        VisualStim = np.load(os.path.join(args.datafolder,
                        'visual-stim.npy'), allow_pickle=True).item()

        if 'time_duration' not in VisualStim:
            VisualStim['time_duration'] = np.array(VisualStim['time_stop'])-np.array(VisualStim['time_start'])

        for key in ['time_start', 'time_stop', 'time_duration']:
            metadata[key] = VisualStim[key]
            
        if (args.indices_forced is not None) and (args.times_forced is not None)\
                and (len(args.indices_forced)>0):
            print('     FORCING ALIGNEMENT IN SPECIFIC EPISODES: ', args.indices_forced)
            indices_forced=args.indices_forced
            times_forced=args.times_forced
            durations_forced=args.durations_forced

        else:
            indices_forced=(metadata['realignement_indices_forced'] if ('realignement_indices_forced' in metadata) else [])
            times_forced=(metadata['realignement_times_forced'] if ('realignement_times_forced' in metadata) else [])
            durations_forced=(metadata['realignement_durations_forced'] if ('realignement_durations_forced' in metadata) else [])

        if args.force_to_visualStimTimestamps or (NIdaq_data is None):
            if args.verbose:
                print('=> Forcing the realignement from visualStim timestamps for "%s" [...]  ' % args.datafolder)
            # we just take the original timestamps
            success = True
            for key in ['time_start', 'time_stop']:
                metadata['%s_realigned' % key] = np.array(metadata['%s' % key], dtype=float)
            episode_indices = np.arange(len(metadata['time_start_realigned']))
            if len(args.exclude_episodes)>0:
                print('=> EXCLUDING episodes: ', args.exclude_episodes)
                for key in ['time_start', 'time_stop']:
                    metadata['%s_realigned' % key] = np.delete(metadata['%s_realigned' % key], args.exclude_episodes)
                episode_indices = np.delete(episode_indices, args.exclude_episodes)

            if args.max_episode>0:
                # only the episodes before "max_episode" (index in the protocol)
                keep = np.flatnonzero(episode_indices<args.max_episode)
                print('=> keeping only the first %i episodes of the protocol' % args.max_episode)
                for key in ['time_start', 'time_stop']:
                    metadata['%s_realigned' % key] = metadata['%s_realigned' % key][keep]
                episode_indices = episode_indices[keep]

            if NIdaq_data is not None:
                # if the recording was stopped before the end of the protocol,
                #   we stop one episode before the last episode start (it might be truncated)
                freq = float(metadata['NIdaq-acquisition-frequency']\
                        if ('NIdaq-acquisition-frequency' in metadata)\
                            else metadata['NIdaq']['acquisition-frequency'])
                t_end = len(NIdaq_data['analog'][0])/freq
                if t_end<metadata['time_stop_realigned'][-1]:
                    started = np.flatnonzero(metadata['time_start_realigned']<t_end)
                    keep = started[:-1]
                    print('=> Recording stopped before the end of the protocol (at t=%.1fs):' % t_end)
                    print('      keeping n=%i episodes over the %i of the protocol' % (len(keep),
                                                                    len(metadata['time_start'])))
                    for key in ['time_start', 'time_stop']:
                        metadata['%s_realigned' % key] = metadata['%s_realigned' % key][keep]
                    episode_indices = episode_indices[keep]

        else:
            # using the photodiod signal for the realignement
            if args.verbose:
                print('=> Performing realignement from photodiode for "%s" [...]  ' % args.datafolder)

            # we do the re-alignement
            success, metadata = \
                    realign_from_photodiode(Psignal, metadata,
                                    max_episode=args.max_episode,
                                    exclude_episodes=args.exclude_episodes,
                                    sampling_rate=(args.photodiode_sampling\
                                            if args.photodiode_sampling>0 else None),
                                    indices_forced=indices_forced,
                                    times_forced=times_forced,
                                    durations_forced=durations_forced,
                                    verbose=args.verbose)
            episode_indices = metadata['realigned_episode_indices']

        # constant shift of the episode onsets (e.g. for the recordings without photodiode)
        shift = getattr(args, 'stim_onset_shift_ms', 0.)
        if success and (shift!=0):
            if args.verbose:
                print('=> Shifting the episode onsets by %+.1f ms' % shift)
            for key in ['time_start_realigned', 'time_stop_realigned']:
                metadata[key] = np.array(metadata[key], dtype=float)+1e-3*shift

        # Neuropixels recording stopped before the end of the NIdaq recording:
        #   we keep only the episodes that end before the last ephys sample
        if success and ('Neuropixels' in metadata) and metadata['Neuropixels']:
            t_end_ephys = ephys_end_time(args, NIdaq_data)
            if (t_end_ephys is not None) and (len(metadata['time_stop_realigned'])>0)\
                    and (metadata['time_stop_realigned'][-1]>t_end_ephys):
                keep = np.flatnonzero(np.array(metadata['time_stop_realigned'])<=t_end_ephys)
                print('=> Ephys recording stopped before the end of the protocol (at t=%.1fs):' % t_end_ephys)
                print('      keeping n=%i episodes over the %i realigned' % (len(keep),
                                                    len(metadata['time_stop_realigned'])))
                for key in ['time_start', 'time_stop']:
                    metadata['%s_realigned' % key] = np.array(metadata['%s_realigned' % key])[keep]
                episode_indices = np.array(episode_indices)[keep]
                metadata['realigned_episode_indices'] = episode_indices

        if success:
            timestamps = metadata['time_start_realigned']
            for key in ['time_start_realigned', 'time_stop_realigned']:
                VisualStimProp = pynwb.TimeSeries(name=key,
                        data = np.reshape(metadata[key][:len(timestamps)],
                                            (len(timestamps),1)),
                                  unit='seconds',
                                  timestamps=timestamps)
                nwbfile.add_stimulus(VisualStimProp)
                
            # stimulus parameters of the realigned episodes (some can be excluded)
            for key in VisualStim:

                if is_protocol_data_key(key):
                    continue # images and VSEs of the protocols, not episode parameters

                # Dealing with None conds (replacing with 666 in nwb):
                None_cond = np.array(\
                    [isinstance(e, type(None)) for e in VisualStim[key]]) # just checks for 'None' values
                if key in ['protocol_id', 'index']:
                    array = np.array(VisualStim[key])
                elif key in ['protocol-name']:
                    array = np.zeros(len(VisualStim['index']))
                elif (type(VisualStim[key]) in [list, np.ndarray, np.array]) and (np.sum(None_cond)>0):
                    # need to remove the None elements
                    for i in np.arange(len(VisualStim[key]))[None_cond]:
                        VisualStim[key][i] = 666 # 666 means None !!
                    array = np.array(VisualStim[key],\
                            dtype=type(np.array(VisualStim[key])[~None_cond][0]))
                else:
                    array = VisualStim[key]

                VisualStimProp = pynwb.TimeSeries(name=key,
                        data = np.reshape(np.asarray(array)[episode_indices[:len(timestamps)]],
                                            (len(timestamps),1)),
                                unit='NA',
                                timestamps=timestamps)
                nwbfile.add_stimulus(VisualStimProp)
                
        else:
            print(' [!!] No VisualStim metadata found [!!] ')

        if args.verbose:
            print('=> Storing the photodiode signal for "%s" [...]' % args.datafolder)

        if NIdaq_data is not None:
            photodiode = pynwb.TimeSeries(name='Photodiode-Signal',
                                          data = np.reshape(Psignal, (len(Psignal),1)),
                                          starting_time=0.,
                                          unit='[current]',
                                          rate=args.photodiode_sampling)
            nwbfile.add_acquisition(photodiode)

        # log of the stimulus presentation (frame displayed at each screen refresh)
        add_presentation_log(nwbfile, args.datafolder, verbose=args.verbose)

        # images displayed by the protocols (natural images, ...) -> stimulus templates
        image_keys = [key for key in VisualStim if is_image_key(key)]
        if len(image_keys)>0:
            images = [pynwb.image.GrayscaleImage(name=key,
                            data=np.asarray(VisualStim[key], dtype='uint8'),
                            description='greyscale image of the protocol (0-255),'+\
                                ' oriented as the movie frames, before contrast,'+\
                                ' background and mask')
                      for key in image_keys]
            nwbfile.add_stimulus_template(\
                    pynwb.base.Images(name=VISUAL_STIM_IMAGES,
                        images=images,
                        description='images of the visual stimulation protocols,'+\
                            ' named "protocol_id-%i-Image-ID-%i"'))

        # virtual saccadic explorations of the protocols -> stimulus templates
        #       (x,y) shifts after each saccade, timestamps: saccade times from the episode start
        for key in [key for key in VisualStim if is_vse_key(key)]:
            vse = VisualStim[key]
            nwbfile.add_stimulus_template(\
                    pynwb.TimeSeries(name=key,
                        data=np.stack([vse['x'], vse['y']], axis=1),
                        timestamps=np.asarray(vse['t'], dtype=float),
                        unit=('degrees' if vse.get('units', 'pixels')=='deg' else 'pixels'),
                        description='virtual saccadic exploration: (x,y) shifts after each saccade,'+\
                            ' timestamps: saccade times from the episode start (s)',
                        comments=json.dumps({'max_amplitude':float(vse['max_amplitude']),
                                             'units':vse.get('units', 'pixels')})))

    return metadata


def add_presentation_log(nwbfile, datafolder, verbose=False):
    """
    stores the log of the presentation process (see visual_stim/presenter.py):
        - "Visual-Stim-Frames": movie frame displayed at each screen refresh
                                (timestamps: flip times from the NIdaq start, -1: not started)
        - "Visual-Stim-Flags": flags of each refresh (missed vsync, corrections, ...)
        - "Visual-Stim-Square": expected state of the monitoring square (photodiode),
                                from the frame table of the movie (if available)
    """
    from physion.visual_stim.presenter import LOG_FILENAME
    from physion.visual_stim.movie import load_frame_table
    fn = os.path.join(datafolder, LOG_FILENAME)
    if not os.path.isfile(fn):
        return
    if verbose:
        print('=> Storing the visual stim. presentation log for "%s" [...]' % datafolder)
    log = np.load(fn, allow_pickle=True).item()
    comments = json.dumps({'summary':log.get('summary', {}),
                           'flags_meaning':log.get('flags_meaning', {}),
                           'fps':log.get('fps'), 'vsync':log.get('vsync'),
                           'refresh_period_estimate':log.get('refresh_period_estimate')})
    frames = pynwb.TimeSeries(name='Visual-Stim-Frames',
                              data=np.asarray(log['frame'], dtype=np.int64),
                              timestamps=np.asarray(log['flip_time'], dtype=float),
                              unit='frame index',
                              description='movie frame displayed at each screen refresh'+\
                                    ' (flip times from the acquisition start, -1: before the start)',
                              comments=comments)
    nwbfile.add_stimulus(frames)
    nwbfile.add_stimulus(pynwb.TimeSeries(name='Visual-Stim-Flags',
                              data=np.asarray(log['flags'], dtype=np.uint8),
                              timestamps=frames, unit='bit flags',
                              description='presentation flags, see comments of "Visual-Stim-Frames"'))
    table = load_frame_table(datafolder)
    if table is not None:
        f = np.asarray(log['frame'], dtype=int)
        square = np.full(len(f), -1, dtype=np.int8)
        ok = f>=0
        square[ok] = table['square'][f[ok] % int(table['n_frames'])]
        nwbfile.add_stimulus(pynwb.TimeSeries(name='Visual-Stim-Square',
                              data=square, timestamps=frames, unit='state',
                              description='expected monitoring square state (1: white, 0: black,'+\
                                    ' -1: unknown/not started) at each screen refresh'))


#################################################
####         FaceCamera Recording         #######
#################################################

def add_FaceCamera(nwbfile, metadata, NIdaq_Tstart, args):

    if metadata['FaceCamera']:
        
        if args.verbose:
            print('=> Storing FaceCamera acquisition for "%s" [...]' % args.datafolder)

        fcamData = CameraData('FaceCamera', 
                              folder=args.datafolder, 
                              dont_load_from_video=True)

        FC_times = fcamData.original_times

        if len(FC_times)>0:
            FC_times = check_times(FC_times, NIdaq_Tstart)

        if ('raw_FaceCamera' in args.modalities) and (len(FC_times)>0):
           
            imgR = fcamData.get(0)
            FC_SUBSAMPLING = build_subsampling_from_freq(args.FaceCamera_frame_sampling,
                                             1./np.mean(np.diff(fcamData.times)), 
                                            fcamData.nFrames-1, Nmin=3)

            def FaceCamera_frame_generator():
                for i in FC_SUBSAMPLING:
                    try:
                        im = fcamData.get(i).astype(np.uint8).reshape(imgR.shape)
                        yield im
                    except ValueError:
                        print('Pb in FaceCamera with frame #', i)
                        yield np.zeros(imgR.shape)
                        
            FC_dataI = DataChunkIterator(data=FaceCamera_frame_generator(),
                                         maxshape=(None, *imgR.shape),
                                         dtype=np.dtype(np.uint8))
            FaceCamera_frames = pynwb.image.ImageSeries(name='FaceCamera',
                                                data=FC_dataI,
                                            unit='NA',
                                        timestamps=fcamData.times[FC_SUBSAMPLING])
            nwbfile.add_acquisition(FaceCamera_frames)
            print('    [ok] raw_FaceCamera successfully added ')
                
        else:
            print('     --> no raw_FaceCamera added !! ' )

        add_pupil(nwbfile, metadata, fcamData, FC_times, args)
        add_facemotion(nwbfile, fcamData, FC_times, args)


#################################################
####         Pupil from FaceCamera        #######
#################################################

def add_pupil(nwbfile, metadata, fcamData, FC_times, args):

    if 'Pupil' in args.modalities:

        if os.path.isfile(os.path.join(args.datafolder, 'pupil.npy')):
                
            if args.verbose:
                print('=> Adding processed pupil data for "%s" [...]' % args.datafolder)
                    
            dataP = np.load(os.path.join(args.datafolder, 'pupil.npy'),
                            allow_pickle=True).item()

            if 'FaceCamera-1cm-in-pix' in metadata:
                pix_to_mm = 10./float(metadata['FaceCamera-1cm-in-pix']) # IN MILLIMETERS FROM HERE
            else:
                pix_to_mm = 1
                    
            pupil_module = nwbfile.create_processing_module(name='Pupil', 
                        description='processed quantities of Pupil dynamics,\n'+\
                ' pupil ROI: (xmin,xmax,ymin,ymax)=(%i,%i,%i,%i)\n' % (\
                        dataP['xmin'], dataP['xmax'], dataP['ymin'], dataP['ymax'])+\
                ' pix_to_mm=%.3f' % pix_to_mm)
                
            for key, scale in zip(['cx', 'cy', 'sx', 'sy', 'angle', 'blinking'],
                                  [pix_to_mm for i in range(4)]+[1,1]):
                if type(dataP[key]) is np.ndarray:
                    signal = dataP[key]*scale
                    signal = resample(np.linspace(FC_times[0], FC_times[-1], len(signal)),
                                      signal, FC_times)
                    PupilProp = pynwb.TimeSeries(name=key,
                             data = np.reshape(signal,
                                               (len(FC_times),1)),
                             unit='seconds',
                             timestamps=FC_times)
                    pupil_module.add(PupilProp)

            # then add the frames subsampled
            if len(fcamData.times)>0:
                imgP = fcamData.get(0)
                x, y = np.meshgrid(np.arange(0,imgP.shape[0]), np.arange(0,imgP.shape[1]), indexing='ij')
                cond = (x>=dataP['xmin']) & (x<=dataP['xmax']) & (y>=dataP['ymin']) & (y<=dataP['ymax'])

                PUPIL_SUBSAMPLING = build_subsampling_from_freq(args.Pupil_frame_sampling,
                                             1./np.mean(np.diff(fcamData.times)), 
                                             fcamData.nFrames-1, Nmin=3)

                new_shapeP = dataP['xmax']-dataP['xmin']+1, dataP['ymax']-dataP['ymin']+1
                def Pupil_frame_generator():
                    for i in PUPIL_SUBSAMPLING:
                        try:
                            im = fcamData.get(i).astype(np.uint8)[cond].reshape(*new_shapeP)
                            yield im
                        except ValueError:
                            print('Pb in FaceCamera with frame #', i)
                            yield np.zeros(new_shapeP)
                                
                PUC_dataI = DataChunkIterator(data=Pupil_frame_generator(),
                                              maxshape=(None, *new_shapeP),
                                              dtype=np.dtype(np.uint8))
                Pupil_frames = pynwb.image.ImageSeries(name='Pupil',
                                                       data=PUC_dataI,
                                                       unit='NA',
                                                       timestamps=fcamData.times[PUPIL_SUBSAMPLING])
                nwbfile.add_acquisition(Pupil_frames)

        elif os.path.isfile(os.path.join(args.datafolder, 'FaceIt','faceit.npz')):
                
            if args.verbose:
                print('=> Adding processed pupil data for "%s" [...]' % args.datafolder)
                    
            dataP = np.load(os.path.join(args.datafolder, 'FaceIt','faceit.npz'),
                            allow_pickle=True)
            FC_timesP = FC_times[:len(dataP['pupil_dilation'])]

            if 'FaceCamera-1cm-in-pix' in metadata:
                pix_to_mm = 10./float(metadata['FaceCamera-1cm-in-pix']) # IN MILLIMETERS FROM HERE
            else:
                pix_to_mm = 1
                    
            pupil_module = nwbfile.create_processing_module(name='Pupil', 
                        description='processed quantities of Pupil dynamics,\n'+\
                ' pupil ROI: (xmin,xmax,ymin,ymax)=(%i,%i,%i,%i)\n' % (\
                        0, 0, 0, 0)+\
                ' pix_to_mm=%.3f' % pix_to_mm)

            for key, key2, coef in zip(['cx', 'cy', 'sx', 'sy', 'blinking', 'area'],
                                 ['pupil_center_X', 'pupil_center_y', 'width', 'height', 
                                  'blinking_ids', 'pupil_dilation_blinking_corrected'],
                                 [pix_to_mm, pix_to_mm, pix_to_mm*2, pix_to_mm*2, 1, pix_to_mm**2]):
                if type(dataP[key2]) is np.ndarray:
                    PupilProp = pynwb.TimeSeries(name=key,
                             data = np.reshape(dataP[key2]*coef, 
                                               (len(FC_timesP),1)),
                             unit='seconds',
                             timestamps=FC_timesP)
                    pupil_module.add(PupilProp)

        else:
            print(' [!!] No processed pupil data found',
                  'for "%s" [!!] ' % args.datafolder)


#################################################
####      FaceMotion from FaceCamera      #######
#################################################

def add_facemotion(nwbfile, fcamData, FC_times, args):

    if 'FaceMotion' in args.modalities:
            
        if os.path.isfile(os.path.join(args.datafolder, 'facemotion.npy')):
                
            if args.verbose:
                print('=> Adding processed facemotion data',
                      'for "%s" [...]' % args.datafolder)
                    
            dataF = np.load(os.path.join(args.datafolder, 'facemotion.npy'),
                            allow_pickle=True).item()
            FC_timesF = FC_times[:len(dataF['motion'])]

            faceMotion_module = nwbfile.create_processing_module(\
                    name='FaceMotion', 
                    description='face motion dynamics,\n'+\
                        ' facemotion ROI: (x0,dx,y0,dy)=(%i,%i,%i,%i)\n'\
                                    % (dataF['ROI'][0],dataF['ROI'][1],
                                       dataF['ROI'][2],dataF['ROI'][3]))
            signal = dataF['motion']
            signal = resample(np.linspace(FC_times[0], FC_times[-1], len(signal)),
                                signal, FC_times)
            FaceMotionProp = pynwb.TimeSeries(name='face-motion',
                                  data = np.reshape(signal,
                                                    (len(FC_times),1)),
                                              unit='seconds',
                                              timestamps=FC_times)
            faceMotion_module.add(FaceMotionProp)

            if 'grooming' in dataF:
                signal = dataF['grooming']
                signal = resample(np.linspace(FC_times[0], FC_times[-1], len(signal)),
                                    signal, FC_times)
                GroomingProp = pynwb.TimeSeries(name='grooming',
                                    data = np.reshape(signal,
                                                    (len(FC_times),1)),
                                                unit='seconds',
                                              timestamps=FC_times)
                faceMotion_module.add(GroomingProp)

            # then add the motion frames subsampled
            if fcamData is not None:
                    
                FACEMOTION_SUBSAMPLING=build_subsampling_from_freq(
                                    args.FaceMotion_frame_sampling,
                                    1./np.mean(np.diff(fcamData.times)),
                                    fcamData.nFrames-1, Nmin=3)
                    
                imgFM = fcamData.get(0)
                x, y = np.meshgrid(np.arange(0,imgFM.shape[0]), 
                                   np.arange(0,imgFM.shape[1]), 
                                   indexing='ij')
                condF = (x>=dataF['ROI'][0]) &\
                        (x<=(dataF['ROI'][0]+dataF['ROI'][2])) &\
                        (y>=dataF['ROI'][1]) &\
                        (y<=(dataF['ROI'][1]+dataF['ROI'][3]))

                new_shapeF = len(np.unique(x[condF])), len(np.unique(y[condF]))
                    
                def FaceMotion_frame_generator():
                    for i in FACEMOTION_SUBSAMPLING:
                        i0 = np.min([i, fcamData.nFrames-2])
                        try:
                            imgFM1 = fcamData.get(i0).astype(np.uint8)[condF].reshape(*new_shapeF)
                            imgFM2 = fcamData.get(i0+1).astype(np.uint8)[condF].reshape(*new_shapeF)
                            yield imgFM2-imgFM1
                        except Exception as be:
                            print(be)
                            print('\n Pb in FaceCamera with frame #', i)
                            yield np.zeros(new_shapeF)
            
                FMCI_dataI = DataChunkIterator(data=FaceMotion_frame_generator(),
                                               maxshape=(None, *new_shapeF),
                                               dtype=np.dtype(np.uint8))
                FaceMotion_frames = pynwb.image.ImageSeries(name='FaceMotion',
                                                            data=FMCI_dataI, unit='NA',
                                                            timestamps=fcamData.times[FACEMOTION_SUBSAMPLING])
                nwbfile.add_acquisition(FaceMotion_frames)
            
        elif os.path.isfile(os.path.join(args.datafolder, 'FaceIt', 'faceit.npz')):

            if args.verbose:
                print('=> Adding processed facemotion data',
                      'for "%s" [...]' % args.datafolder)
                    
            dataF = np.load(os.path.join(args.datafolder, 'FaceIt', 'faceit.npz'),
                            allow_pickle=True)
            FC_timesF = FC_times[:len(dataF['motion_energy'])]

            faceMotion_module = nwbfile.create_processing_module(\
                    name='FaceMotion', 
                    description='face motion dynamics,\n'+\
                        ' facemotion ROI: (x0,dx,y0,dy)=(%i,%i,%i,%i)\n'\
                                    % (0,0,0,0))
            FaceMotionProp = pynwb.TimeSeries(name='face-motion',
                                  data = np.reshape(dataF['motion_energy'],
                                                    (len(FC_timesF),1)),
                                              unit='seconds',
                                              timestamps=FC_timesF)
            faceMotion_module.add(FaceMotionProp)

            if not np.isnan(dataF['grooming_threshold'][0]):
                GroomingProp = pynwb.TimeSeries(name='grooming',
                                    data = np.reshape(dataF['grooming_ids'],
                                                    (len(FC_timesF),1)),
                                                unit='seconds',
                                              timestamps=FC_timesF)
                faceMotion_module.add(GroomingProp)

        else:
            print(' [!!] No processed facemotion data found for "%s" [!!] ' % args.datafolder)


#################################################
####    Electrophysiological Recording    #######
#################################################

def add_neuropixels(nwbfile, metadata, NIdaq_data, args):

    if ('Neuropixels' in metadata) and metadata['Neuropixels']:
    
        if args.verbose:
            print('=> Storing Neuropixels data for "%s" [...]' % args.datafolder)

        args.tstop_NIdaq = len(NIdaq_data['analog'][0])*NIdaq_data['dt']
        add_ephys(nwbfile, args,
                    metadata=metadata)


#################################################
####         Calcium Imaging              #######
#################################################

def add_CaImaging(nwbfile, metadata, args):
    # see: add_ophys.py script
    # look for the 'TSeries' folder, or its 'h5-' version (see physion.imaging.folders)
    if metadata['CaImaging'] and ('processed_CaImaging' in args.modalities):
        TSeries = session_imaging_folders(args.datafolder)
        if len(TSeries)==1:
            args.imaging = TSeries[0]

            add_ophys(nwbfile, args,
                    metadata=metadata)
        else:
            print('\n[X] [!!]  Problem with the TSeries/h5 folders (either None or multiples) in "%s"  [!!] ' % args.datafolder)


#################################################
####         Writing NWB file             #######
#################################################

def write_nwbfile(nwbfile, manager, args):

    if os.path.isfile(args.filename):
        temp = str(tempfile.NamedTemporaryFile().name)+'.nwb'
        print("""
        "%s" already exists
        ---> moving the file to the temporary file directory as: "%s" [...]
        """ % (args.filename, temp))
        shutil.move(args.filename, temp)

    io = pynwb.NWBHDF5IO(args.filename, mode='w', manager=manager)
    print("""     ----> Saving the NWB file: "%s" """ % args.filename)
    io.write(nwbfile, link_data=False)
    io.close()

    # print('---> done !')
    file_size_mb = os.path.getsize(args.filename) / 1e6
    print(f"                [ok] File size: {file_size_mb:.1f} MB")
 
    return args.filename


def build_cmd(datafolder,
              modalities=['Locomotion', 'VisualStim'],
              force_to_visualStimTimestamps=False,
              reverse_photodiodeSignal=False,
              force_recalculation_of_speed=False,
              dest_folder=''):

    cmd = '%s -m physion.assembling.nwb %s -M ' % (python_path,
                                                   datafolder)
    cwd = os.path.join(pathlib.Path(__file__).resolve().parents[3], 'src')
    for m in modalities:
        cmd += '%s '%m
    if reverse_photodiodeSignal:
        cmd += '--reverse_photodiodeSignal '
    if force_to_visualStimTimestamps:
        cmd += '--force_to_visualStimTimestamps '
    if force_recalculation_of_speed:
        cmd += '--force_recalculation_of_speed '
    if dest_folder!='':
        cmd += '--destination_folder %s' % dest_folder

    return cmd, cwd

def check_times(times, t0):
    # dealing with the successive substractions of NIdaq_t0
    # print(times[0], t0)
    if times[0]>1e8:
        times = times-t0
    elif times[0]<-1e8:
        times = times+t0
    # print(times[0])
    return times


if __name__=='__main__':

    import argparse, os
    from physion.utils.misc import parse_int_list

    parser=argparse.ArgumentParser(description="""

    Building NWB file from mutlimodal experimental recordings

        from either 
            - a day-folder
            - a DataTable.xlsx
            - a single-recording-folder
            - a dataset folder (of day folders)

    """,formatter_class=argparse.RawTextHelpFormatter)

    parser.add_argument("datafolder", type=str, default='')

    parser.add_argument('-M', "--modalities", nargs='*', type=str, default=ALL_MODALITIES)

    ######## INTRODUCING A MAX EPISODE VARIABLE                     ####
    ##             IN CASE SOMETHING WENT WRONG IN THE RECORDING    ####
    parser.add_argument("--max_episode", type=int, default=-1)
    ######## AND THE POSSIBILITY TO REMOVE SPECIFIC EPISODES
    parser.add_argument("--exclude_episodes", nargs='*', type=int, default=[])
    ######## ALSO THE ABILITY TO FORCE EPISODE START AND DURATION   ####
    ##  e.g. for the protocols without the photodiode (screen off)  ####
    parser.add_argument("--indices_forced", nargs='*', type=int, default=[])
    parser.add_argument("--times_forced", nargs='*', type=float, default=[])
    parser.add_argument("--durations_forced", nargs='*', type=float, default=[])
    # or we just simply force the timestamps to the ones desired by visualStim
    parser.add_argument("--force_to_visualStimTimestamps", action="store_true")
    parser.add_argument("--reverse_photodiodeSignal", action="store_true")
    ######## CONSTANT SHIFT OF THE EPISODE ONSETS (after the realignment), in ms ####
    parser.add_argument("--stim_onset_shift_ms", type=float, default=0.)
    parser.add_argument("--force_recalculation_of_speed", action="store_true")
    parser.add_argument("--force_legacy_speed_calculation", action="store_true")

    parser.add_argument('-rs', "--running_sampling", default=50., type=float)
    parser.add_argument('-ps', "--photodiode_sampling", default=1000., type=float)
    parser.add_argument('-cafs', "--CaImaging_frame_sampling", default=0., type=float)
    parser.add_argument('-fcfs', "--FaceCamera_frame_sampling", default=0.001, type=float)
    parser.add_argument('-pfs', "--Pupil_frame_sampling", default=0.01, type=float)
    parser.add_argument('-sfs', "--FaceMotion_frame_sampling", default=0.005, type=float)

    parser.add_argument('-df', "--destination_folder", type=str, default='')
    parser.add_argument('-op', "--only_protocol", type=str, default='',
                        help="""
                        In recursive mode,
                        if you want to build files for a given protocol only
                        e.g.: -oe drifting-gratings 
                        """)

    parser.add_argument("--silent", action="store_true")
    parser.add_argument('-v', "--verbose", action="store_true")
    parser.add_argument('-R', "--recursive", action="store_true")
    parser.add_argument('-fi', "--files_indices", 
                        default=[0, 10000], nargs=2, type=int)

    args = parser.parse_args()

    if not args.silent:
        args.verbose = True

    args.Pupil_frame_sampling = 0
    args.FaceMotion_frame_sampling = 0
    args.FaceCamera_frame_sampling = 0

    if '.xlsx' in args.datafolder:

        filename, directory = args.datafolder, os.path.dirname(args.datafolder)
        dataset, subjects, _ = read_spreadsheet(filename)
        cli_exclude_episodes, cli_max_episode = args.exclude_episodes, args.max_episode
        cli_stim_onset_shift_ms = args.stim_onset_shift_ms
        if args.destination_folder=='':
            args.destination_folder = os.path.join(directory, 'NWBs')\
                     if os.path.isdir(os.path.join(directory, 'NWBs')) else directory
        
        for i in np.arange(args.files_indices[0], 
                           min([len(dataset), args.files_indices[1]])):
            print('\n \n     [%i] -- %s \n ' % (i+1, dataset['datafolder'][i]))

            # subject information:
            Subject = subjects[\
                            subjects['subject']==dataset['subject'].values[i]\
                                    ].to_dict('records')[0]

            # resetting the datafodler
            args.datafolder = dataset['datafolder'][i]
            args.filename = ''

            # window imaging: DataTable folder, "Subjects" row, "Recordings" row
            args.window_info = (directory, Subject, dataset.iloc[i].to_dict())

            # building the options
            for key in ['force_to_visualStimTimestamps',
                        'reverse_photodiodeSignal']:
                setattr(args, key, True if dataset[key].values[i]=='Yes'\
                            else False)
            if 'force_legacy_speed_calculation' in dataset:
                args.force_legacy_speed_calculation = \
                    (dataset['force_legacy_speed_calculation'].values[i]=='Yes')
            # episode selection (reset for each recording, to the command-line values)
            args.exclude_episodes = list(cli_exclude_episodes)
            args.max_episode = cli_max_episode
            # (empty cells are read as NaN, a single index as a number)
            if ('exclude_episodes' in dataset) and (str(dataset['exclude_episodes'].values[i]).strip()\
                                                        not in ['', 'nan', 'None']):
                args.exclude_episodes = list(parse_int_list(str(dataset['exclude_episodes'].values[i])))
            if ('max_episode' in dataset) and (str(dataset['max_episode'].values[i]).strip()\
                                                   not in ['', 'nan', 'None']):
                args.max_episode = int(float(dataset['max_episode'].values[i]))
            # constant shift of the episode onsets (ms), empty cell: no shift
            args.stim_onset_shift_ms = cli_stim_onset_shift_ms
            if ('stim_onset_shift_ms' in dataset) and (str(dataset['stim_onset_shift_ms'].values[i]).strip()\
                                                   not in ['', 'nan', 'None']):
                args.stim_onset_shift_ms = float(dataset['stim_onset_shift_ms'].values[i])
                
            # for Neuropix recording, getting the whole-session-level infos
            if 'Npx-Folder' in dataset and dataset['Npx-Folder'][i]!='':
                build_args_for_ephys(args, dataset, i, directory)

            # building the modalities
            args.modalities = []
            for key in ALL_MODALITIES: 
                if (key in dataset) and (dataset[key].values[i]=='Yes'):
                    args.modalities.append(key)

            # run the build:
            build_NWB_func(args, Subject=Subject)
        
    elif args.recursive:
        i = -1
        for f, _, __ in os.walk(args.datafolder):
            timeFolder = f.split(os.path.sep)[-1]
            dateFolder = f.split(os.path.sep)[-2]
            if (len(timeFolder.split('-'))==3) and \
                    (len(dateFolder.split('_'))==3):
                i+=1
                if (i>=args.files_indices[0]) and (i<=args.files_indices[1]):
                    print()
                    print(' [ %i ]  processing "%s" [...] ' % (i,f))
                    args.datafolder = f
                    args.filename = ''
                    if args.only_protocol!='':
                        # we check that it matches the protocol
                        metadata = read_metadata(args.datafolder)
                        if args.only_protocol in metadata['protocol']:
                            build_NWB_func(args)
                        else:
                            print('')
                            print('  [!!]  ignoring:', f, ' of protocol', 
                                  metadata['protocol'])
                            print('')
                    else:
                        build_NWB_func(args)

    elif os.path.isdir(args.datafolder) and (\
                ('metadata.npy' in os.listdir(args.datafolder)) or
                       ('metadata.json' in os.listdir(args.datafolder))):
        if (args.datafolder[-1]==os.path.sep) or (args.datafolder[-1]=='/'):
            args.datafolder = args.datafolder[:-1]
        build_NWB_func(args)

    else:
        print('"%s" not a valid datafolder' % args.datafolder)
        print('                 or missing the "--recursive"/"-R" option !!')

