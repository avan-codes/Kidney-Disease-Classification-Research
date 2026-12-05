import os
import zipfile
from pathlib import Path
from cnnClassifier import logger
from cnnClassifier.entity.config_entity import DataIngestionConfig


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_file(self) -> str:
        '''
        Fetch data from the url (Google Drive shareable link).
        If the dataset is already present at unzip_dir, skip download.
        '''
        unzip_path = Path(self.config.unzip_dir)
        if unzip_path.exists():
            classes = [d for d in unzip_path.iterdir() if d.is_dir()]
            if len(classes) >= 2:
                logger.info(
                    f"Dataset already present at {unzip_path} with classes: {[c.name for c in classes]}"
                )
                return str(unzip_path)

        dataset_url = self.config.source_URL
        zip_download_dir = str(self.config.local_data_file)
        os.makedirs(os.path.dirname(zip_download_dir), exist_ok=True)
        logger.info(f"Downloading data from {dataset_url} into file {zip_download_dir}")

        try:
            import gdown
            if "drive.google.com" in dataset_url:
                file_id = dataset_url.split("/")[-2]
                prefix = "https://drive.google.com/uc?export=download&id="
                gdown.download(prefix + file_id, zip_download_dir)
            else:
                gdown.download(dataset_url, zip_download_dir)
        except Exception as e:
            raise FileNotFoundError(
                f"Download failed and no local dataset found at {unzip_path}. "
                f"Place your dataset there or set a valid source_URL. Error: {e}"
            )

        if not os.path.exists(zip_download_dir) or os.path.getsize(zip_download_dir) == 0:
            raise FileNotFoundError(f"Download failed or produced empty file: {zip_download_dir}")

        logger.info(f"Downloaded data from {dataset_url} into file {zip_download_dir}")
        return zip_download_dir

    def extract_zip_file(self):
        """
        Extracts the zip file into the data directory.
        Function returns None
        """
        zip_file_path = str(self.config.local_data_file)
        unzip_path = str(self.config.unzip_dir)
        if not os.path.exists(zip_file_path):
            logger.info(f"No zip file at {zip_file_path}; using existing data at {unzip_path}")
            return
        if not zipfile.is_zipfile(zip_file_path):
            raise ValueError(f"File is not a valid zip archive: {zip_file_path}")
        os.makedirs(unzip_path, exist_ok=True)
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall(unzip_path)
        logger.info(f"Extracted zip file to {unzip_path}")
