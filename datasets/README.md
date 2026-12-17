# Dataset
The original experiments use VisDrone2019-DET training (6,471 images), validation (548), and test-dev (1,610). The large dataset archive is intentionally not redistributed here. Obtain the dataset from the official VisDrone site (https://github.com/VisDrone/VisDrone-Dataset) subject to its terms.
The public notebook downloads/converts train, validation and test-dev if the converted dataset is absent. Alternatively provide a YOLO-format `datasets/VisDrone` directory with `images/{train,val,test}` and `labels/{train,val,test}`, or set `VISDRONE_DATASET_DIR`.
The conversion preserves the ten evaluated categories and follows the original code's treatment of ignored and others annotations. The original evaluator is preserved; it is not the official VisDrone challenge toolkit.
