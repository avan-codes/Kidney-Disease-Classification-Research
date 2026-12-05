import os
import shutil
from pathlib import Path
from cnnClassifier import logger
from cnnClassifier.entity.config_entity import DataIngestionConfig


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def _find_class_dirs(self, root):
        stone_dir = None
        non_stone_dir = None
        stone_orig = None
        non_stone_orig = None
        for dirpath, dirnames, _ in os.walk(root):
            parent = os.path.basename(dirpath)
            is_original = "original" in parent.lower()
            for name in dirnames:
                if name.lower() == "stone":
                    target = os.path.join(dirpath, name)
                    if is_original and stone_orig is None:
                        stone_orig = target
                    elif stone_dir is None:
                        stone_dir = target
                elif name.lower() == "non-stone":
                    target = os.path.join(dirpath, name)
                    if is_original and non_stone_orig is None:
                        non_stone_orig = target
                    elif non_stone_dir is None:
                        non_stone_dir = target
            if stone_orig and non_stone_orig:
                return stone_orig, non_stone_orig
        if stone_orig and non_stone_orig:
            return stone_orig, non_stone_orig
        return stone_dir, non_stone_dir

    def download_file(self) -> str:
       #dataset download
        unzip_path = Path(self.config.unzip_dir)
        if unzip_path.exists():
            classes = [d for d in unzip_path.iterdir() if d.is_dir()]
            if len(classes) >= 2:
                logger.info(
                    f"Dataset already present at {unzip_path} with classes: {[c.name for c in classes]}"
                )
                return str(unzip_path)

        kaggle_dataset = self.config.kaggle_dataset
        try:
            import kagglehub
            logger.info(f"Downloading dataset from Kaggle: {kaggle_dataset}")
            source_root = kagglehub.dataset_download(kaggle_dataset)
            logger.info(f"Kaggle dataset available at: {source_root}")
        except Exception as e:
            raise FileNotFoundError(
                f"Kaggle download failed and no local dataset found at {unzip_path}. "
                f"Install kagglehub and set kaggle_dataset in config/config.yaml. Error: {e}"
            )

        stone_dir, non_stone_dir = self._find_class_dirs(source_root)
        if not stone_dir or not non_stone_dir:
            raise FileNotFoundError(
                f"Could not locate Stone and Non-Stone class folders inside {source_root}"
            )

        os.makedirs(unzip_path, exist_ok=True)
        dest_stone = unzip_path / "Stone"
        dest_non_stone = unzip_path / "Non-Stone"

        if not dest_stone.exists():
            shutil.copytree(stone_dir, dest_stone)
            logger.info(f"Copied Stone images to {dest_stone}")
        if not dest_non_stone.exists():
            shutil.copytree(non_stone_dir, dest_non_stone)
            logger.info(f"Copied Non-Stone images to {dest_non_stone}")

        classes = [d for d in unzip_path.iterdir() if d.is_dir()]
        logger.info(
            f"Dataset ready at {unzip_path} with classes: {[c.name for c in classes]}"
        )
        return str(unzip_path)

    def extract_zip_file(self):
        unzip_path = str(self.config.unzip_dir)
        if os.path.exists(unzip_path):
            classes = [d for d in os.listdir(unzip_path)
                       if os.path.isdir(os.path.join(unzip_path, d))]
            logger.info(f"Using extracted data at {unzip_path} with classes: {classes}")
        else:
            logger.info(f"No data directory at {unzip_path}; run download_file first.")
