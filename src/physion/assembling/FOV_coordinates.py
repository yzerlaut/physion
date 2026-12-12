"""
Assembling -> FOV coordinates

click the reference point(s) (zero landmark of the stage coordinates) on the window image
    of an intrinsic imaging session -> "reference-points.json" in the session folder
    (read when building the NWB files, see physion.assembling.add_window)

    1) "load intrinsic session" [O]: the session folder (Processed/intrinsic_img/<day>/<time>)
    2) optional, "load 2P zero image": a recording folder (or the zero image itself),
            the 2P image of the zero landmark is shown on the right to match the vessels
            (and its day is used as the date of the new points)
    3) left click on the window image: adds a point; right click: removes the nearest point
            the name and the date of the points can be edited in the table
    4) "save" [S]
"""
import os, re, glob, datetime
import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg

from physion.utils.paths import FOLDERS
from physion.gui.window import Window
from physion.intrinsic.tools import load_segmentation
from physion.assembling.add_window import load_reference_points, save_reference_points,\
        REFERENCE_POINTS_FILE

# colors of the visual areas by visual field sign (RGBA), as in the segmentation figures
AREA_COLORS = {1: (214, 39, 40, 90), -1: (31, 119, 180, 90)}
POINT_COLOR = (255, 220, 0)


#####################################################
###     tools (no display)                        ###
#####################################################

def window_images(session_folder):
    """ images of the intrinsic session: vasculature*, fluorescence*, then the other .tif """
    files = [os.path.basename(f) for f in sorted(glob.glob(os.path.join(session_folder, '*.tif')))]
    first = [f for f in files if f.startswith('vasculature')]+\
            [f for f in files if f.startswith('fluorescence')]
    return first+[f for f in files if f not in first]


def load_image(filename, percentiles=(1, 99.5)):
    """ greyscale image (2D, float), contrast from the percentiles, in [0,1] """
    img = np.array(Image.open(filename), dtype=float)
    if img.ndim==3:
        img = img[:, :, :3].mean(axis=2)
    vmin, vmax = np.percentile(img, percentiles)
    return np.clip((img-vmin)/max(vmax-vmin, 1e-12), 0, 1)


def find_zero_image(folder):
    """
    2P image of the zero landmark in a recording folder:
        first .tif in a subfolder whose name contains "zero" (any case, any depth),
        e.g. TSeries-*/SingleImage-...-zero227/References/...-16bit-Reference.tif
    """
    if os.path.isfile(folder):
        return folder
    zero_folders = sorted(os.path.join(root, d)\
                            for root, dirs, _ in os.walk(folder)\
                                for d in dirs if 'zero' in d.lower())
    if 'zero' in os.path.basename(os.path.normpath(folder)).lower():
        zero_folders = [folder]+zero_folders
    for pattern in ['*16bit*Reference.tif', '*Reference.tif', '*.tif']:
        for f in zero_folders:
            files = sorted(glob.glob(os.path.join(f, '**', pattern), recursive=True))
            if len(files)>0:
                return files[0]
    return None


def day_in_path(path):
    """ last "YYYY_MM_DD" in the path, "" if none """
    days = re.findall(r'(\d{4}_\d{2}_\d{2})', path.replace('\\', '/'))
    return days[-1] if len(days)>0 else ''


def areas_overlay(segmentation):
    """ RGBA image (maps size) of the visual areas, colored by visual field sign """
    rgba = np.zeros((*segmentation['map_shape'], 4), dtype=np.uint8)
    for patch in segmentation['patches'].values():
        rgba[patch['mask']>0] = AREA_COLORS.get(int(patch['sign']), (128, 128, 128, 90))
    return rgba


def next_point_name(points):
    """ "1", "2", ...: the first integer not used """
    names, i = {str(p['name']) for p in points}, 1
    while str(i) in names:
        i += 1
    return str(i)


#####################################################
###     window                                    ###
#####################################################

class FOVCoordinatesWindow(Window):

    name = 'FOVcoords'

    def __init__(self, main,
                 box_width=250,
                 tab_id=2):
        """
        reference points (zero landmark) on the window image of an intrinsic session
        """
        super().__init__(main, tab_id)
        tab = self.tab

        self.session_folder, self.points = '', []
        self.points_image = None # window image on which the points were placed
        self.zero_image_file, self.modified = None, False

        ########################
        ##### side bar     #####
        ########################

        self.add_side_widget(QtWidgets.QLabel('data folder:'))
        self.folderBox = QtWidgets.QComboBox(self.main)
        self.folder_default_key = '  [root datafolder]'
        self.folderBox.addItem(self.folder_default_key)
        for folder in FOLDERS.keys():
            self.folderBox.addItem(folder)
        self.folderBox.setCurrentIndex(1)
        self.add_side_widget(self.folderBox)

        self.loadBtn = QtWidgets.QPushButton(' load intrinsic session [O] ⬇')
        self.loadBtn.setToolTip('folder of the intrinsic session: Processed/intrinsic_img/<day>/<time>')
        self.loadBtn.clicked.connect(self.load_intrinsic_session)
        self.add_side_widget(self.loadBtn)

        self.sessionLabel = QtWidgets.QLabel('(no session)')
        self.sessionLabel.setWordWrap(True)
        self.add_side_widget(self.sessionLabel)

        self.add_side_widget(QtWidgets.QLabel('window image:'), 'small-left')
        self.imageBox = QtWidgets.QComboBox(self.main)
        self.imageBox.currentIndexChanged.connect(self.show_window_image)
        self.add_side_widget(self.imageBox, 'large-right')

        self.areasBox = QtWidgets.QCheckBox('show visual areas')
        self.areasBox.setChecked(True)
        self.areasBox.stateChanged.connect(self.show_areas)
        self.add_side_widget(self.areasBox)

        self.zeroBtn = QtWidgets.QPushButton(' load 2P zero image ')
        self.zeroBtn.setToolTip('recording folder (the subfolder containing "zero" is found inside),'+\
                                ' or the zero image itself')
        self.zeroBtn.clicked.connect(self.load_zero_image)
        self.add_side_widget(self.zeroBtn)

        self.add_side_widget(QtWidgets.QLabel(' '))
        self.add_side_widget(QtWidgets.QLabel('left click: add a point\nright click: remove the nearest point'))

        self.pointsTable = QtWidgets.QTableWidget(0, 4)
        self.pointsTable.setHorizontalHeaderLabels(['name', 'x (px)', 'y (px)', 'date'])
        self.pointsTable.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.pointsTable.verticalHeader().setVisible(False)
        self.pointsTable.setMinimumHeight(150)
        self.pointsTable.itemChanged.connect(self.edit_point)
        self.add_side_widget(self.pointsTable)

        self.removeBtn = QtWidgets.QPushButton(' remove selected point ')
        self.removeBtn.clicked.connect(self.remove_selected_point)
        self.add_side_widget(self.removeBtn)

        self.saveBtn = QtWidgets.QPushButton(' save [S] ')
        self.saveBtn.setToolTip('writes %s in the session folder' % REFERENCE_POINTS_FILE)
        self.saveBtn.clicked.connect(self.save_points)
        self.add_side_widget(self.saveBtn)

        while self.i_wdgt<(self.nWidgetRow-1):
            self.add_side_widget(QtWidgets.QLabel(' '))

        #########################
        ##### main view     #####
        #########################

        ncol = self.nWidgetCol-self.side_wdgt_length
        left = int(2*ncol/3)

        self.windowWidget = pg.GraphicsLayoutWidget()
        self.windowView = self.windowWidget.addViewBox(lockAspect=True, invertY=True)
        self.windowImg = pg.ImageItem()
        self.areasImg = pg.ImageItem()
        self.pointsPlot = pg.ScatterPlotItem(size=18, symbol='+',
                                             pen=pg.mkPen(POINT_COLOR, width=2),
                                             brush=pg.mkBrush(None))
        for item in [self.windowImg, self.areasImg, self.pointsPlot]:
            self.windowView.addItem(item)
        self.labels = []
        self.windowWidget.scene().sigMouseClicked.connect(self.on_click)
        tab.layout.addWidget(self.windowWidget, 0, self.side_wdgt_length,
                             self.nWidgetRow, left)

        self.zeroWidget = pg.GraphicsLayoutWidget()
        self.zeroTitle = self.zeroWidget.addLabel('2P zero image (optional)', row=0, col=0)
        self.zeroView = self.zeroWidget.addViewBox(lockAspect=True, invertY=True, row=1, col=0)
        self.zeroImg = pg.ImageItem()
        self.zeroView.addItem(self.zeroImg)
        tab.layout.addWidget(self.zeroWidget, 0, self.side_wdgt_length+left,
                             self.nWidgetRow, ncol-left)

        self.refresh_tab()

    # ----------------------------------------------------------
    #   loading
    # ----------------------------------------------------------

    def load_intrinsic_session(self):

        if self.modified and QtWidgets.QMessageBox.question(self.main, 'FOV coordinates',
                'The points of the current session are not saved. Load another session anyway?')\
                    !=QtWidgets.QMessageBox.Yes:
            return
        folder = self.open_folder()
        if folder in ['', None]:
            return
        images = window_images(folder)
        if len(images)==0:
            self.statusBar.showMessage(' [!!] no .tif image in %s ' % folder)
            return

        self.session_folder = folder
        self.sessionLabel.setText('/'.join(os.path.normpath(folder).split(os.sep)[-2:]))

        # existing points
        ref = load_reference_points(folder)
        self.points = [dict(p) for p in ref['points']] if ref is not None else []
        self.points_image = ref['image'] if (ref is not None) and (len(self.points)>0) else None
        self.segmentation = load_segmentation(folder)

        self.imageBox.blockSignals(True)
        self.imageBox.clear()
        self.imageBox.addItems(images)
        if (ref is not None) and (ref['image'] in images):
            self.imageBox.setCurrentIndex(images.index(ref['image']))
        self.imageBox.blockSignals(False)
        self.show_window_image()
        self.windowView.autoRange()

        self.modified = False
        self.update_points()
        self.statusBar.showMessage(' session loaded: %i point(s) in %s, %s ' %\
                (len(self.points), REFERENCE_POINTS_FILE,
                 'no segmentation' if self.segmentation is None else
                    '%i visual areas' % len(self.segmentation['patches'])))

    def show_window_image(self):
        if (self.session_folder=='') or (self.imageBox.currentText()==''):
            return
        img = load_image(os.path.join(self.session_folder, self.imageBox.currentText()))
        self.image_shape = img.shape
        self.windowImg.setImage(img.T, levels=(0, 1)) # x along the image width
        self.show_areas()
        if (self.points_image is not None) and\
                (self.imageBox.currentText()!=self.points_image):
            self.statusBar.showMessage(' [!!] the points were placed on "%s": they are saved relative to it ' %\
                                            self.points_image)

    def show_areas(self):
        seg = getattr(self, 'segmentation', None)
        if (seg is None) or (not self.areasBox.isChecked()) or (self.session_folder==''):
            self.areasImg.clear()
            return
        self.areasImg.setImage(np.transpose(areas_overlay(seg), (1, 0, 2)), levels=(0, 255))
        # the maps are a subsampled version of the window image (same field of view)
        h, w = self.image_shape
        self.areasImg.setRect(QtCore.QRectF(0, 0, w, h))

    def load_zero_image(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.main,
                    "recording folder (or folder of the zero image)",
                    self.session_folder or self.choose_root_folder())
        if folder in ['', None]:
            return
        f = find_zero_image(folder)
        if f is None:
            self.statusBar.showMessage(' [!!] no "zero" subfolder with a .tif in %s ' % folder)
            return
        self.zero_image_file = f
        self.zeroImg.setImage(load_image(f).T, levels=(0, 1))
        self.zeroView.autoRange()
        self.zeroTitle.setText('2P zero image: %s' % os.path.basename(f))
        self.statusBar.showMessage(' zero image: %s ' % f)

    # ----------------------------------------------------------
    #   points
    # ----------------------------------------------------------

    def on_click(self, event):
        if self.session_folder=='':
            return
        pos = self.windowView.mapSceneToView(event.scenePos())
        # pixel i covers [i, i+1] in the view -> pixel centers at integer positions
        x, y = pos.x()-0.5, pos.y()-0.5
        h, w = self.image_shape
        if not ((-0.5<=x<=w-0.5) and (-0.5<=y<=h-0.5)):
            return
        if event.button()==QtCore.Qt.LeftButton:
            point = {'name': next_point_name(self.points),
                     'x_px': round(x, 1), 'y_px': round(y, 1),
                     'date': day_in_path(self.zero_image_file or '')}
            if self.zero_image_file is not None:
                point['zero_image'] = self.zero_image_file
            if self.points_image is None:
                self.points_image = self.imageBox.currentText()
            elif self.points_image!=self.imageBox.currentText():
                self.statusBar.showMessage(' [!!] the other points were placed on "%s": go back to that image ' %\
                                                self.points_image)
                return
            self.points.append(point)
        elif (event.button()==QtCore.Qt.RightButton) and (len(self.points)>0):
            d = [(p['x_px']-x)**2+(p['y_px']-y)**2 for p in self.points]
            self.points.pop(int(np.argmin(d)))
            if len(self.points)==0:
                self.points_image = None
        else:
            return
        event.accept()
        self.modified = True
        self.update_points()

    def update_points(self):
        # markers
        self.pointsPlot.setData([p['x_px']+0.5 for p in self.points],
                                [p['y_px']+0.5 for p in self.points])
        for label in self.labels:
            self.windowView.removeItem(label)
        self.labels = []
        for p in self.points:
            label = pg.TextItem(str(p['name']), color=POINT_COLOR, anchor=(-0.3, 1.2))
            label.setPos(p['x_px']+0.5, p['y_px']+0.5)
            self.windowView.addItem(label)
            self.labels.append(label)
        # table
        self.pointsTable.blockSignals(True)
        self.pointsTable.setRowCount(len(self.points))
        for i, p in enumerate(self.points):
            for j, (key, editable) in enumerate([('name', True), ('x_px', False),
                                                 ('y_px', False), ('date', True)]):
                item = QtWidgets.QTableWidgetItem(str(p.get(key, '')))
                if not editable:
                    item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                self.pointsTable.setItem(i, j, item)
        self.pointsTable.blockSignals(False)

    def edit_point(self, item):
        key = {0: 'name', 3: 'date'}.get(item.column())
        if key is None:
            return
        value = item.text().strip()
        if (key=='date') and (value!='') and not re.fullmatch(r'\d{4}_\d{2}_\d{2}', value):
            self.statusBar.showMessage(' [!!] date format: YYYY_MM_DD (e.g. 2026_11_03) ')
        elif (key=='name') and (value in [str(p['name']) for i, p in enumerate(self.points)
                                          if i!=item.row()] or value==''):
            self.statusBar.showMessage(' [!!] the points should have different (non-empty) names ')
        else:
            self.points[item.row()][key] = value
            self.modified = True
        self.update_points()

    def remove_selected_point(self):
        rows = sorted({i.row() for i in self.pointsTable.selectedIndexes()}, reverse=True)
        for row in rows:
            self.points.pop(row)
        if len(self.points)==0:
            self.points_image = None
        if len(rows)>0:
            self.modified = True
            self.update_points()

    def save_points(self):
        if self.session_folder=='':
            self.statusBar.showMessage(' [!!] load an intrinsic session first ')
            return
        try:
            # coordinates relative to the image on which the points were placed
            save_reference_points(self.session_folder, self.points,
                                  self.points_image or self.imageBox.currentText())
            self.modified = False
            self.statusBar.showMessage(' %i point(s) saved in %s ' %\
                    (len(self.points), os.path.join(self.session_folder, REFERENCE_POINTS_FILE)))
        except ValueError as be:
            self.statusBar.showMessage(str(be))

    # ----------------------------------------------------------
    #   keyboard shortcuts (see physion.gui.window)
    # ----------------------------------------------------------
    on_open = load_intrinsic_session
    on_save = save_points
