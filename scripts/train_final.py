import sys, glob, os, cv2, joblib
sys.path.insert(0, '.')
from papertrail.binarize import PaperTrailBinarizer
D = os.environ.get('PAPERTRAIL_DATA', 'data/suite/data')
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + '/images/*.png'))
ims = [cv2.imread(f'{D}/images/{n}.png') for n in names]
gts = [cv2.imread(f'{D}/gt/{n}_gt.bmp', 0) < 128 for n in names]
m = PaperTrailBinarizer(two_stage=False).fit(ims, gts)
joblib.dump(m, 'models/binarizer.joblib', compress=3)
print('saved', os.path.getsize('models/binarizer.joblib') // 1024, 'KB')
