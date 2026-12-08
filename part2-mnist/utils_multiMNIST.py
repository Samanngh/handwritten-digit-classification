from pathlib import Path
import gzip, _pickle, numpy as np
num_classes = 10
img_rows, img_cols = 42, 28

def get_data(path_to_data_dir, use_mini_dataset):
	data_dir = Path(path_to_data_dir)
	if use_mini_dataset:
		exten = '_mini'
	else:
		exten = ''
	f = gzip.open(data_dir / f"train_multi_digit{exten}.pkl.gz", 'rb')
	X_train = _pickle.load(f, encoding='latin1')
	f.close()
	X_train =  np.reshape(X_train, (len(X_train), 1, img_rows, img_cols))
	f = gzip.open(data_dir / f"test_multi_digit{exten}.pkl.gz", 'rb')
	X_test = _pickle.load(f, encoding='latin1')
	f.close()
	X_test =  np.reshape(X_test, (len(X_test),1, img_rows, img_cols))
	f = gzip.open(data_dir / f"train_labels{exten}.txt.gz", 'rb')
	y_train = np.loadtxt(f)
	f.close()
	f = gzip.open(data_dir / f"test_labels{exten}.txt.gz", 'rb')
	y_test = np.loadtxt(f)
	f.close()
	return X_train, y_train, X_test, y_test
