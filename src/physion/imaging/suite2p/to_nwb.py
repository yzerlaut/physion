import datetime, os
import numpy as np
from natsort import natsorted 

from pynwb import NWBFile
from pynwb.base import Images
from pynwb.image import GrayscaleImage
from pynwb.device import Device
from pynwb.ophys import OpticalChannel
from pynwb.ophys import TwoPhotonSeries
from pynwb.ophys import ImageSegmentation
from pynwb.ophys import RoiResponseSeries
from pynwb.ophys import Fluorescence
from pynwb import NWBHDF5IO

def add_ophys_processing_from_suite2p(save_folder, nwbfile, xml, 
                                      TwoP_trigger_delay=0., 
                                      device=None,
                                      optical_channel=None,
                                      imaging_plane=None,
                                      image_series=None,
                                      verbose=False):
    """ 
    adapted from suite2p/suite2p/io/nwb.py "save_nwb" function
    """

    plane_folders = natsorted([ f.path for f in os.scandir(save_folder) if f.is_dir() and f.name[:5]=='plane'])
    OPS = [np.load(os.path.join(f, 'ops.npy'), allow_pickle=True).item() for f in plane_folders]

    if len(OPS)>1:
        multiplane, nplanes = True, len(plane_folders)
        pData_folder = os.path.join(save_folder, 'combined') # processed data folder -> using the "combined output from suite2p"
    else:
        multiplane, nplanes = False, 1
        pData_folder = os.path.join(save_folder, 'plane0') # processed data folder

    # find time sampling per plane
    functional_chan = xml['channels'][0] # by default
    for chan in ['Ch1', 'Ch2', 'Ch2 Green', 'Green']:
        if (chan in xml) and (len(xml[chan]['relativeTime'])>1):
            functional_chan = chan

    CaImaging_timestamps = xml[functional_chan]['relativeTime']

    # CaImaging_timestamps = np.arange(\
    #       len(CaImaging_timestamps))*0.033730723 # FOR WEIRD CASES WHERE PRAIRIE DOESN'T STORE TIMESTAMPS !!

    if verbose:
        print('    - Functional channel set to:', functional_chan)
        print('    - timestamps :', len(CaImaging_timestamps))

    # [!!] Add the 2P trigger delay
    if TwoP_trigger_delay>0:
        CaImaging_timestamps += TwoP_trigger_delay
    else:
        print("\n / ! \\  no delay from 2P trigger ... check !   / ! \\ \n")

    ops = np.load(os.path.join(pData_folder, 'ops.npy'), allow_pickle=True).item() 
    
    if device is None:
        device = nwbfile.create_device(
            name='Microscope', 
            description='My two-photon microscope',
            manufacturer='Bruker')
    if optical_channel is None:
        optical_channel = OpticalChannel(
            name='OpticalChannel', 
            description='an optical channel', 
            emission_lambda=500.)
    if imaging_plane is None:
        imaging_plane = nwbfile.create_imaging_plane(
            name='ImagingPlane',
            optical_channel=optical_channel,
            imaging_rate=ops['fs'],
            description='standard',
            device=device,
            excitation_lambda=920.,
            indicator='GCaMP',
            location='V1',
            grid_spacing=([2,2,30] if multiplane else [2,2]),
            grid_spacing_unit='microns')

    if image_series is None:
        # link to external data
        image_series = TwoPhotonSeries(
            name='TwoPhotonSeries', 
            dimension=[ops['Ly'], ops['Lx']],
            external_file=(ops['filelist'] if 'filelist' in ops else ['']), 
            imaging_plane=imaging_plane,
            starting_frame=[0], 
            format='external', 
            starting_time=0.0, 
            rate=ops['fs'] * ops['nplanes']
        )
        nwbfile.add_acquisition(image_series) # otherwise, were added

    # processing
    ophys_module = nwbfile.create_processing_module(
        name='ophys', 
        description='optical physiology processed data\n TSeries-folder=%s' % save_folder)
    
    img_seg = ImageSegmentation()
    ps = img_seg.create_plane_segmentation(
        name='PlaneSegmentation',
        description='suite2p output',
        imaging_plane=imaging_plane,
        reference_images=image_series
    )
    ophys_module.add(img_seg)

    # file_strs = ['F_chan2.npy', 'Fneu_chan2.npy', 'spks.npy']
    file_strs = ['F.npy', 'Fneu.npy']
    traces = []

    iscell = np.load(os.path.join(pData_folder, 'iscell.npy')).astype(bool)
    suite2p_roi_ids = np.where(iscell[:, 0])[0]

    # red cells: manual labels (red-cell labelling GUI, also for 1-channel recordings labelled
    # with a separate red picture), otherwise the suite2p classifier when 2 channels were recorded
    redcell = None
    if os.path.isfile(os.path.join(pData_folder, 'redcell_manual.npy')):
        redcell = np.load(os.path.join(pData_folder, 'redcell_manual.npy'))[iscell[:,0], :]
    elif ops['nchannels']>1:
        print('\n'+30*'--')
        print(15*' '+'[!!] no file found for the manual labelling of red cells (generate it with the red-cell labelling GUI) [!!] ')
        print(15*' '+'[!!] taking the raw suite2p output with the classifier settings [!!] ')
        print('\n'+30*'--')
        redcell = np.load(os.path.join(pData_folder, 'redcell.npy'))[iscell[:,0], :]

    for fstr in file_strs:
        # transposing the traces to fill the NWB requirements ! (Ntime_samples, Nrois)
        traces.append(np.load(os.path.join(pData_folder, fstr))[iscell[:,0], :].T) 
        
    stat = np.load(os.path.join(pData_folder, 'stat.npy'), allow_pickle=True)

    ncells = np.sum(iscell[:,0])
    plane_ID = np.zeros(ncells, dtype=int)
    for n in np.arange(ncells):
        pixel_mask = np.array([stat[iscell[:,0]][n]['ypix'],
                               stat[iscell[:,0]][n]['xpix'], 
                               stat[iscell[:,0]][n]['lam']])
        ps.add_roi(pixel_mask=pixel_mask.T)
        if 'iplane' in stat[0]:
            plane_ID[n] = stat[iscell[:,0]][n]['iplane']

    if redcell is not None:
        ps.add_column('redcell', 'two columns - redcell & probcell', redcell)
    ps.add_column('plane', 'one column - plane ID', plane_ID)
    ps.add_column('suite2p_roi_ID', 'one column - suite2p roi ID', suite2p_roi_ids)

    rt_region = ps.create_roi_table_region(
        region=list(np.arange(0, ncells)),
        description='all ROIs')

    # FLUORESCENCE (all are required) [!!] YANN: removed spks.npy
    file_strs = ['F.npy', 'Fneu.npy']
    name_strs = ['Fluorescence', 'Neuropil']

    for i, (fstr,nstr) in enumerate(zip(file_strs, name_strs)):
        timestamps=CaImaging_timestamps[plane_ID[i]::ops['nplanes']] # shifted for each ROI depending on the plane !!
        if len(traces[i])!=len(timestamps):
            print(' [!!] be careful, the Bruker-xml timestamps and the suite2p frame number do not match ! [!!] ')
            print(' n=%i suite2p frames, n=%i Bruker timestamps) ' % (len(traces[i]), len(timestamps)))
        # print(len(timestamps), traces[i].shape)
        roi_resp_series = RoiResponseSeries(
            name=nstr,
            data=traces[i][:len(timestamps),:],
            rois=rt_region,
            unit='lumens',
            timestamps=timestamps)
        fl = Fluorescence(roi_response_series=roi_resp_series, 
                          name=nstr)
        ophys_module.add(fl)

    # BACKGROUNDS
    # (meanImg, Vcorr and max_proj are REQUIRED)
    bg_strs = ['meanImg', 'meanImgE', 'Vcorr', 'max_proj', 'meanImg_chan2']
    nplanes = ops['nplanes']
    for iplane in range(nplanes):
        images = Images('Backgrounds_%d'%iplane)
        for bstr in bg_strs:
            if bstr in ops:
                if bstr=='Vcorr' or bstr=='max_proj':
                    img = np.zeros((ops['Ly'], ops['Lx']), np.float32)
                    img[ops['yrange'][0]:ops['yrange'][-1], 
                        ops['xrange'][0]:ops['xrange'][-1]] = ops[bstr]
                else:
                    img = ops[bstr]
                images.add_image(GrayscaleImage(name=bstr, data=img))

        ophys_module.add(images)


if __name__=='__main__':

    # creat dummy example

    import argparse, os, pynwb, datetime
    from physion.assembling.saving import get_files_with_extension, get_TSeries_folders
    from physion.assembling.IO.bruker_xml_parser import bruker_xml_parser
    
    parser=argparse.ArgumentParser(description="""
    Building test NWB file with Ophys data
    """,formatter_class=argparse.RawTextHelpFormatter)
    # main
    parser.add_argument("CaImaging_folder", type=str, default='')
    # other
    args = parser.parse_args()

    nwbfile = pynwb.NWBFile('Intrinsic Imaging data following bar stimulation',
                            'intrinsic',
                            datetime.datetime.utcnow(),
                            file_create_date=datetime.datetime.utcnow())

    CaFn = get_files_with_extension(args.CaImaging_folder, extension='.xml')[0]# get Tseries metadata
    xml = bruker_xml_parser(CaFn) # metadata

    add_ophys_processing_from_suite2p(os.path.join(args.CaImaging_folder, 'suite2p'),
                                      nwbfile, xml) # ADD UPDATE OF starting_time
