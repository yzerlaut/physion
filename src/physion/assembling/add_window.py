"""
Window imaging in the NWB files

the intrinsic imaging session of the mouse (window images, retinotopic maps, visual areas)
    and the reference point (zero landmark of the stage coordinates) in the window image
        -> "window" processing module of the NWB file

    the FOV position is stored by add_ophys (stage coordinates relative to the zero):
        together, they give the position of the 2P FOV on the window image and on the visual areas

Files of the intrinsic session folder ("<dataset>/Processed/intrinsic_img/<day>/<time>/"):
    vasculature*.tif, fluorescence*.tif    window images
    raw-maps.npy                           retinotopic maps (intrinsic analysis)
    segmentation.npy                       visual areas (physion.intrinsic.tools.save_segmentation)
    reference-points.json                  zero landmark(s) clicked in the window image:

        {"image": "vasculature.tif", "image_shape": [2048, 2448],
         "points": [{"name": "1", "x_px": 1021, "y_px": 615, "date": "2026_11_03"}, ...]}

        x_px: horizontal position (pixels), y_px: vertical position (pixels, from the top)
        date: day when the zero was set ("YYYY_MM_DD", can be empty)

DataTable columns (all optional):
    "Subjects" sheet:   intrinsic_session    "<day>/<time>" in Processed/intrinsic_img/
                                                (default: the session with this subject in its metadata.json)
                        window-image         window image of the session (default: the "image" of
                                                reference-points.json, otherwise the first vasculature*.tif)
                        zero_px_x/zero_px_y  zero landmark, if there is no reference-points.json
    "Recordings" sheet: reference_point      name of the point used by this recording
                                                (default: the latest point set on or before the recording day,
                                                 otherwise the first point)
                        zero_px_x/zero_px_y  zero landmark of this recording only (replaces the points)

Usage:
    # add (or with --force, replace) the "window" module in the NWB files of a DataTable
    python -m physion.assembling.add_window path/to/DataTable.xlsx [--force] [-fi 0 10]

    # write the reference-points.json files from the zero_px_x/zero_px_y columns of the "Subjects" sheet
    python -m physion.assembling.add_window path/to/DataTable.xlsx --export-points
"""
import os, sys, glob, json, argparse
import numpy as np
import pandas as pd
from PIL import Image
import pynwb
from pynwb.core import DynamicTable

from physion.intrinsic.tools import load_segmentation

REFERENCE_POINTS_FILE = 'reference-points.json'
WINDOW_MODULE = 'window'

# height of the window (intrinsic camera) image, if not in the intrinsic metadata.json
DEFAULT_CAMERA_HEIGHT_MM = 2.7

# window images stored at 1/WINDOW_IMAGE_SUBSAMPLING of the camera resolution (block average)
#   (2: ~2MB per NWB file instead of ~8MB; the 2P FOVs are much larger than one pixel)
WINDOW_IMAGE_SUBSAMPLING = 2

# retinotopic maps stored in the NWB (keys of raw-maps.npy)
MAPS = {'altitude-retinotopy': 'altitude (deg.)',
        'azimuth-retinotopy': 'azimuth (deg.)',
        'altitude-power': 'power of the altitude response',
        'azimuth-power': 'power of the azimuth response'}


#####################################################
###            reference points                   ###
#####################################################

def load_reference_points(session_folder):
    """ content of "reference-points.json", None if not there """
    f = os.path.join(session_folder, REFERENCE_POINTS_FILE)
    if not os.path.isfile(f):
        return None
    with open(f) as fp:
        return json.load(fp)


def save_reference_points(session_folder, points, image):
    """
    writes "reference-points.json" in the intrinsic session folder

    points: list of {"name", "x_px", "y_px", "date"} (other keys are kept, e.g. "zero_image")
    image:  window image file (in the session folder) on which the points were clicked
    """
    names = [str(p['name']) for p in points]
    if len(set(names))!=len(names):
        raise ValueError(' [!!] the reference points should have different names, got: %s [!!]' % names)

    shape = np.array(Image.open(os.path.join(session_folder, image))).shape[:2]
    ref = {'image': image,
           'image_shape': [int(s) for s in shape],
           'points': [dict(p, name=str(p['name']),
                           x_px=float(p['x_px']), y_px=float(p['y_px']),
                           date=str(p.get('date', '') or ''))
                      for p in points]}
    f = os.path.join(session_folder, REFERENCE_POINTS_FILE)
    with open(f, 'w') as fp:
        json.dump(ref, fp, indent=4)
    print(' [ok] reference points saved as: %s' % f)
    return ref


def choose_reference_point(points, day=None, name=None):
    """
    reference point of a recording:
        name given       -> the point with this name
        otherwise        -> the latest point set on or before `day` ("YYYY_MM_DD")
        otherwise        -> the first point
    """
    if (points is None) or (len(points)==0):
        return None

    if name is not None:
        match = [p for p in points if str(p['name'])==name]
        if len(match)==0:
            raise ValueError(' [!!] no reference point "%s", available: %s [!!]' %\
                                (name, [p['name'] for p in points]))
        return match[0]

    if day is not None:
        dated = [p for p in points if p.get('date') and str(p['date'])<=str(day)]
        if len(dated)>0:
            # latest date (the last listed if several on the same day)
            return sorted(dated, key=lambda p: str(p['date']))[-1]

    return points[0]


#####################################################
###     DataTable and intrinsic session folders    ###
#####################################################

def _val(row, key):
    """ value of a DataTable cell, None if missing or empty """
    if (row is None) or (key not in row):
        return None
    v = row[key]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v) # Excel: 1 -> 1.0
    v = str(v).strip()
    return None if v in ['', 'nan', '----'] else v


def same_subject(a, b):
    """ "016" == "16" == 16 """
    a, b = str(a).strip(), str(b).strip()
    try:
        return int(float(a))==int(float(b))
    except ValueError:
        return a==b


def find_processed_folder(directory):
    """ "Processed" or "processed" subfolder of the dataset (DataTable) folder """
    for name in ['Processed', 'processed']:
        if os.path.isdir(os.path.join(directory, name)):
            return os.path.join(directory, name)
    return directory


def find_intrinsic_session(directory, subject, session=None, verbose=True):
    """
    intrinsic session folder of the subject:
        session ("<day>/<time>") given -> Processed/intrinsic_img/<day>/<time>
        otherwise -> the session whose metadata.json has this subject
                        (the one with a segmentation if there are several)
    returns None if not found
    """
    intrinsic = os.path.join(find_processed_folder(directory), 'intrinsic_img')

    if session is not None:
        folder = os.path.join(intrinsic, *str(session).replace('\\', '/').split('/'))
        if not os.path.isdir(folder):
            print(' [!!] intrinsic session "%s" not found in %s [!!]' % (session, intrinsic))
            return None
        return folder

    folders = []
    for md in sorted(glob.glob(os.path.join(intrinsic, '*', '*', 'metadata.json'))):
        with open(md) as f:
            if same_subject(json.load(f).get('subject', ''), subject):
                folders.append(os.path.dirname(md))
    if len(folders)==0:
        if verbose:
            print(' [!!] no intrinsic session for subject "%s" in %s [!!]' % (subject, intrinsic))
        return None

    segmented = [f for f in folders if os.path.isfile(os.path.join(f, 'segmentation.npy'))]
    folder = (segmented+folders)[0]
    if len(folders)>1 and verbose:
        print(' [!!] subject "%s": several intrinsic sessions %s, using %s' %\
                (subject, [session_name(f) for f in folders], session_name(folder)))
        print('      -> set "intrinsic_session" in the "Subjects" sheet of the DataTable [!!]')
    return folder


def session_name(folder):
    """ ".../intrinsic_img/2026_11_02/17-28-23" -> "2026_11_02/17-28-23" """
    return '/'.join(os.path.normpath(folder).split(os.sep)[-2:])


def with_tif(image):
    """ "vasculature" -> "vasculature.tif" """
    return image if os.path.splitext(image)[1]!='' else image+'.tif'


#####################################################
###            "window" processing module          ###
#####################################################

def subsample_image(img, n):
    """ block average of n x n pixels (the borders that do not fill a block are cut), same dtype """
    if n<=1:
        return img
    h, w = (img.shape[0]//n)*n, (img.shape[1]//n)*n
    blocks = img[:h, :w].reshape(h//n, n, w//n, n, *img.shape[2:])
    return blocks.mean(axis=(1, 3)).astype(img.dtype)


def to_subsampled_px(x, n):
    """ pixel position in the camera image -> in the image subsampled by n (pixel centers) """
    return (float(x)+0.5)/n-0.5


def _image_container(name, data, description):
    data = np.asarray(data)
    cls = {2: pynwb.image.GrayscaleImage,
           3: pynwb.image.RGBImage if (data.ndim==3 and data.shape[-1]==3) else pynwb.image.RGBAImage}[data.ndim]
    return cls(name=name, data=pynwb.H5DataIO(data, compression='gzip'),
               description=description)


def build_window_module(session_folder,
                        day=None,
                        point_name=None,
                        zero_px=None,
                        window_image=None,
                        subsampling=WINDOW_IMAGE_SUBSAMPLING,
                        verbose=True):
    """
    "window" processing module of the intrinsic session `session_folder`

    reference point:
        zero_px (x, y) given -> this point (zero_px_x/zero_px_y of the DataTable)
        otherwise            -> point of reference-points.json chosen by `choose_reference_point`

    returns the module, None if there is no window image
    """
    ref = load_reference_points(session_folder)

    # --- window images ---
    files = sorted(glob.glob(os.path.join(session_folder, 'vasculature*.tif')))+\
            sorted(glob.glob(os.path.join(session_folder, 'fluorescence*.tif')))
    if window_image is not None:
        window_image = with_tif(window_image)
    elif ref is not None:
        window_image = ref['image']
    elif len(files)>0:
        window_image = os.path.basename(files[0])
    else:
        print(' [!!] no window image (vasculature*.tif) in %s [!!]' % session_folder)
        return None
    if not os.path.isfile(os.path.join(session_folder, window_image)):
        print(' [!!] window image "%s" not found in %s [!!]' % (window_image, session_folder))
        return None
    files = [os.path.join(session_folder, window_image)]+\
                [f for f in files if os.path.basename(f)!=window_image]

    images = {}
    for f in files:
        images[os.path.splitext(os.path.basename(f))[0]] = np.array(Image.open(f))
    reference_image = os.path.splitext(window_image)[0]
    shape = images[reference_image].shape[:2]

    # --- reference point ---
    points = ref['points'] if ref is not None else []
    if zero_px is not None:
        point = {'name': 'DataTable', 'x_px': float(zero_px[0]), 'y_px': float(zero_px[1]), 'date': ''}
        points = points+[point]
    else:
        point = choose_reference_point(points, day=day, name=point_name)
    if (ref is not None) and (zero_px is None) and (ref['image']!=window_image):
        print(' [!!] the reference points were clicked on "%s", not on "%s" [!!]' % (ref['image'], window_image))
    if (ref is not None) and (list(ref.get('image_shape', shape))!=list(shape)):
        print(' [!!] reference points: image size %s, window image size %s [!!]' % (ref['image_shape'], list(shape)))
    if point is None and verbose:
        print(' [!!] no reference point (no %s and no zero_px in the DataTable) in %s [!!]' %\
                (REFERENCE_POINTS_FILE, session_folder))

    # --- scale of the window image ---
    height_mm = DEFAULT_CAMERA_HEIGHT_MM
    md_file = os.path.join(session_folder, 'metadata.json')
    if os.path.isfile(md_file):
        with open(md_file) as f:
            height_mm = float(json.load(f).get('Height-of-Microscope-Camera-Image-in-mm', height_mm))

    module = pynwb.ProcessingModule(name=WINDOW_MODULE,
                description='window imaging: intrinsic imaging session "%s"' % session_name(session_folder)+\
                    ' (window images, retinotopic maps, visual areas) and reference point'+\
                    ' (zero of the stage coordinates of the imaging planes) in the window image')

    # properties
    props = DynamicTable(name='properties',
                description='intrinsic session, scale of the window image, and reference point'+\
                    ' used for this recording (pixels of the reference image, y from the top)')
    for col, desc in [('intrinsic_session', '"<day>/<time>" of the intrinsic session'),
                      ('reference_image', 'window image of the reference point (name in "images")'),
                      ('image_height_mm', 'height of the window image (mm)'),
                      ('um_per_px', 'microns per pixel of the reference image'),
                      ('reference_point', 'name of the reference point used ("" if none)'),
                      ('x_px', 'horizontal position of the reference point (pixels, nan if none)'),
                      ('y_px', 'vertical position of the reference point (pixels from the top, nan if none)')]:
        props.add_column(name=col, description=desc)
    props.add_column(name='image_subsampling',
                     description='the window images are the camera images subsampled by this factor'+\
                        ' (all the pixel positions of this module are in the stored images)')
    props.add_row(image_subsampling=int(subsampling),
                  intrinsic_session=session_name(session_folder),
                  reference_image=reference_image,
                  image_height_mm=height_mm,
                  um_per_px=1e3*height_mm/shape[0]*subsampling,
                  reference_point='' if point is None else str(point['name']),
                  x_px=np.nan if point is None else to_subsampled_px(point['x_px'], subsampling),
                  y_px=np.nan if point is None else to_subsampled_px(point['y_px'], subsampling))
    module.add(props)

    # all reference points of the session
    #   (optional: no table without points, an empty table cannot be written)
    if len(points)>0:
        table = DynamicTable(name='reference_points',
                             description='reference points of the intrinsic session (%s)' % REFERENCE_POINTS_FILE)
        for col, desc in [('point_name', 'name of the point'),
                          ('x_px', 'horizontal position (pixels)'),
                          ('y_px', 'vertical position (pixels from the top)'),
                          ('date', 'day when the zero was set ("" if unknown)'),
                          ('used', 'reference point of this recording')]:
            table.add_column(name=col, description=desc)
        for p in points:
            table.add_row(point_name=str(p['name']),
                          x_px=to_subsampled_px(p['x_px'], subsampling),
                          y_px=to_subsampled_px(p['y_px'], subsampling),
                          date=str(p.get('date', '') or ''),
                          used=(point is not None) and (p is point))
        module.add(table)

    # window images
    module.add(pynwb.base.Images(name='images',
                images=[_image_container(name, subsample_image(img, subsampling),
                                         'window image "%s", camera image subsampled by %i' % (name, subsampling))
                        for name, img in images.items()],
                description='window images of the intrinsic session (camera images subsampled by %i)' % subsampling))

    # retinotopic maps
    maps_file = os.path.join(session_folder, 'raw-maps.npy')
    if os.path.isfile(maps_file):
        maps = np.load(maps_file, allow_pickle=True).item()
        maps = [_image_container(key, np.asarray(maps[key], dtype=np.float32), desc)
                for key, desc in MAPS.items() if key in maps]
        if len(maps)>0:
            module.add(pynwb.base.Images(name='retinotopic_maps', images=maps,
                        description='retinotopic maps (raw-maps.npy), subsampled field of view'+\
                            ' of the window images'))
    elif verbose:
        print(' [!!] no raw-maps.npy in %s [!!]' % session_folder)

    # visual areas
    segmentation = load_segmentation(session_folder)
    if (segmentation is not None) and len(segmentation['patches'])==0:
        print(' [!!] segmentation.npy without any area in %s [!!]' % session_folder)
        segmentation = None
    if segmentation is not None:
        keys = list(segmentation['patches'])
        labels = np.zeros(segmentation['map_shape'], dtype=np.int16)
        for i, key in enumerate(keys):
            labels[segmentation['patches'][key]['mask']>0] = i+1
        module.add(pynwb.base.Images(name='visual_areas',
                    images=[_image_container('labels', labels,
                        'area label of each pixel of the maps (0: no area, k: row k-1 of "visual_areas_table")')],
                    description='visual areas (segmentation.npy), same pixels as the retinotopic maps'))
        areas = DynamicTable(name='visual_areas_table',
                             description='visual areas (segmentation.npy): label in "visual_areas"')
        for col, desc in [('label', 'value in the "labels" image'),
                          ('key', 'key of the area in the segmentation'),
                          ('area_name', 'name of the area'),
                          ('sign', 'visual field sign (+1/-1)')]:
            areas.add_column(name=col, description=desc)
        for i, key in enumerate(keys):
            areas.add_row(label=i+1, key=key,
                          area_name=str(segmentation['patches'][key]['name']),
                          sign=int(segmentation['patches'][key]['sign']))
        module.add(areas)
    elif verbose:
        print(' [!!] no segmentation.npy in %s (run the Retinotopic-Maps notebook) [!!]' % session_folder)

    return module


def build_window_module_from_DataTable(directory, Subject, recording, verbose=True):
    """
    "window" module of a recording of the DataTable

    directory: folder of the DataTable
    Subject:   row of the "Subjects" sheet (dict)
    recording: row of the "Recordings" sheet (dict)
    """
    session_folder = find_intrinsic_session(directory, Subject.get('subject', ''),
                                            session=_val(Subject, 'intrinsic_session'),
                                            verbose=verbose)
    if session_folder is None:
        return None

    zero_px = None
    for row in [recording, Subject]:
        if (_val(row, 'zero_px_x') is not None) and (_val(row, 'zero_px_y') is not None):
            zero_px = (float(row['zero_px_x']), float(row['zero_px_y']))
            break
    point_name = _val(recording, 'reference_point')
    if (zero_px is not None) and (point_name is None) and\
            (_val(recording, 'zero_px_x') is None) and\
            (load_reference_points(session_folder) is not None):
        zero_px = None # reference-points.json replaces the zero_px of the "Subjects" sheet

    return build_window_module(session_folder,
                day=_val(recording, 'day'),
                point_name=point_name,
                zero_px=zero_px,
                window_image=_val(Subject, 'window-image') or _val(Subject, 'window_image'),
                verbose=verbose)


def add_window(nwbfile, directory, Subject, recording, verbose=True):
    """ adds the "window" module to a NWB file being built (assembling.nwb) """
    try:
        module = build_window_module_from_DataTable(directory, Subject, recording, verbose=verbose)
        if module is not None:
            nwbfile.add_processing_module(module)
            if verbose:
                print('    - window imaging added (%s)' % module.description.split('"')[1])
    except Exception as be: # (not BaseException: Ctrl+C stops the build)
        print(' [!!] window imaging not added: %s [!!]' % be)


#####################################################
###                 reading                       ###
#####################################################

def read_window(nwbfile):
    """
    content of the "window" module, None if not in the file

    returns a dict:
        'images':           {name: window image}
        'reference_image':  name of the image of the reference point
        'zero_px':          (x, y) reference point used, None if none
        'um_per_px', 'image_height_mm', 'intrinsic_session', 'reference_point'
        'image_subsampling':  camera pixels per stored pixel (all positions are in stored pixels)
        'reference_points': DataFrame of all the points of the session
        'maps':             {name: retinotopic map}
        'areas':            label image (same pixels as the maps), None if no segmentation
        'areas_table':      DataFrame (label, key, area_name, sign), None if no segmentation
    """
    if WINDOW_MODULE not in nwbfile.processing:
        return None
    module = nwbfile.processing[WINDOW_MODULE]
    interfaces = module.data_interfaces

    props = interfaces['properties'].to_dataframe().iloc[0].to_dict()
    window = {key: props[key] for key in ['intrinsic_session', 'reference_image',
                                          'image_height_mm', 'um_per_px', 'reference_point',
                                          'image_subsampling']}
    window['zero_px'] = None if np.isnan(props['x_px']) else (props['x_px'], props['y_px'])
    window['reference_points'] = interfaces['reference_points'].to_dataframe()\
                        if 'reference_points' in interfaces else None
    window['images'] = {key: img.data[:] for key, img in interfaces['images'].images.items()}
    window['maps'] = {key: img.data[:] for key, img in interfaces['retinotopic_maps'].images.items()}\
                        if 'retinotopic_maps' in interfaces else {}
    if 'visual_areas' in interfaces:
        window['areas'] = interfaces['visual_areas'].images['labels'].data[:]
        window['areas_table'] = interfaces['visual_areas_table'].to_dataframe()
    else:
        window['areas'], window['areas_table'] = None, None
    return window


#####################################################
###      adding to existing NWB files              ###
#####################################################

def write_window_to_nwb(filename, module, force=False):
    """ adds `module` to an existing NWB file (replaces the previous one if `force`) """
    import h5py
    with h5py.File(filename, 'r') as f:
        exists = ('processing/%s' % WINDOW_MODULE) in f
    if exists and not force:
        print('    [skip] already a "%s" module in %s (--force to replace it)' % (WINDOW_MODULE, filename))
        return False
    if exists:
        with h5py.File(filename, 'a') as f:
            del f['processing/%s' % WINDOW_MODULE]
    with pynwb.NWBHDF5IO(filename, 'a') as io:
        nwbfile = io.read()
        nwbfile.add_processing_module(module)
        io.write(nwbfile)
    print('    [ok] "%s" module written in %s' % (WINDOW_MODULE, filename))
    return True


def export_points_from_DataTable(filename, force=False):
    """ reference-points.json of each subject, from the zero_px_x/zero_px_y columns of the "Subjects" sheet """
    directory = os.path.dirname(os.path.abspath(filename))
    subjects = pd.read_excel(filename, sheet_name='Subjects')
    for Subject in subjects.to_dict('records'):
        if (_val(Subject, 'zero_px_x') is None) or (_val(Subject, 'zero_px_y') is None):
            continue
        session_folder = find_intrinsic_session(directory, Subject['subject'],
                                                session=_val(Subject, 'intrinsic_session'))
        if session_folder is None:
            continue
        if (load_reference_points(session_folder) is not None) and not force:
            print('    [skip] %s already in %s (--force to replace it)' % (REFERENCE_POINTS_FILE, session_folder))
            continue
        window_image = _val(Subject, 'window-image') or _val(Subject, 'window_image')
        if window_image is None:
            images = sorted(glob.glob(os.path.join(session_folder, 'vasculature*.tif')))
            if len(images)==0:
                print(' [!!] no vasculature*.tif in %s [!!]' % session_folder)
                continue
            window_image = os.path.basename(images[0])
        save_reference_points(session_folder,
                              [{'name': '1', 'x_px': Subject['zero_px_x'], 'y_px': Subject['zero_px_y'],
                                'date': ''}],
                              with_tif(window_image))


if __name__=='__main__':

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("DataTable", help='DataTable.xlsx of the dataset')
    parser.add_argument("--force", action="store_true",
                        help='replace the existing "window" modules (or reference-points.json files)')
    parser.add_argument("--export-points", action="store_true",
                        help='write reference-points.json from the zero_px_x/zero_px_y columns of "Subjects"')
    parser.add_argument('-fi', "--files_indices", default=[0, 10000], nargs=2, type=int)
    args = parser.parse_args()

    if args.export_points:
        export_points_from_DataTable(args.DataTable, force=args.force)
        sys.exit()

    from physion.assembling.dataset import read_spreadsheet

    directory = os.path.dirname(os.path.abspath(args.DataTable))
    dataset, subjects, _ = read_spreadsheet(args.DataTable, verbose=False)
    for i in range(args.files_indices[0], min([len(dataset), args.files_indices[1]])):
        recording = dataset.iloc[i].to_dict()
        print('\n [%i] %s-%s' % (i+1, recording['day'], recording['time']))
        if recording['files']=='':
            print('    [skip] no NWB file')
            continue
        Subject = [s for s in subjects.to_dict('records')
                    if same_subject(s['subject'], recording['subject'])]
        if len(Subject)==0:
            print('    [skip] subject "%s" not in the "Subjects" sheet' % recording['subject'])
            continue
        module = build_window_module_from_DataTable(directory, Subject[0], recording)
        if module is not None:
            write_window_to_nwb(recording['files'], module, force=args.force)
