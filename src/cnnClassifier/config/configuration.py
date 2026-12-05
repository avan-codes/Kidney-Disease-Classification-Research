from cnnClassifier.constants import *
import os
from cnnClassifier.utils.common import read_yaml, create_directories, save_json
from cnnClassifier.entity.config_entity import (
    DataIngestionConfig,
    PrepareBaseModelConfig,
    TrainingConfig,
    EvaluationConfig
)
from typing import Optional
from pathlib import Path


class ConfigurationManager:
    def __init__(
        self,
        config_filepath=CONFIG_FILE_PATH,
        params_filepath=PARAMS_FILE_PATH
    ):
        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        create_directories([self.config.artifacts_root])
        create_directories([self.config.results.root_dir, self.config.results.metrics_dir, self.config.results.figures_dir])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion
        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            root_dir=Path(config.root_dir),
            kaggle_dataset=config.kaggle_dataset,
            local_data_file=Path(config.local_data_file),
            unzip_dir=Path(config.unzip_dir)
        )

        return data_ingestion_config

    def get_prepare_base_model_config(self, model_name: Optional[str] = None) -> PrepareBaseModelConfig:
        config = self.config.prepare_base_model
        params = self.params
        model_name = model_name or "vgg16"
        create_directories([config.root_dir])

        base_model_path = Path(str(config.base_model_path).format(model=model_name))
        updated_base_model_path = Path(str(config.updated_base_model_path).format(model=model_name))

        prepare_base_model_config = PrepareBaseModelConfig(
            root_dir=Path(config.root_dir),
            base_model_path=base_model_path,
            updated_base_model_path=updated_base_model_path,
            params_image_size=params.IMAGE_SIZE,
            params_learning_rate=params.LEARNING_RATE,
            params_include_top=params.INCLUDE_TOP,
            params_weights=params.WEIGHTS,
            params_classes=params.CLASSES,
            params_dropout=params.DROPOUT,
            params_model=model_name
        )

        return prepare_base_model_config

    def get_training_config(self, model_name: str) -> TrainingConfig:
        training = self.config.training
        prepare_base_model = self.config.prepare_base_model
        params = self.params
        model_name = model_name or "vgg16"
        create_directories([Path(training.root_dir)])

        trained_model_path = Path(str(training.trained_model_path).format(model=model_name))
        class_indices_path = Path(str(training.class_indices_path).format(model=model_name))

        training_config = TrainingConfig(
            root_dir=Path(training.root_dir),
            trained_model_path=trained_model_path,
            updated_base_model_path=Path(str(prepare_base_model.updated_base_model_path).format(model=model_name)),
            training_data=Path(self.config.data_ingestion.unzip_dir),
            params_epochs=params.EPOCHS,
            params_batch_size=params.BATCH_SIZE,
            params_is_augmentation=params.AUGMENTATION,
            params_image_size=params.IMAGE_SIZE,
            params_learning_rate=params.LEARNING_RATE,
            params_dropout=params.DROPOUT,
            params_early_stopping=params.EARLY_STOPPING,
            params_patience=params.PATIENCE,
            class_indices_path=class_indices_path,
            params_model=model_name,
            metrics_path=Path(str(self.config.evaluation.metrics_path).format(model=model_name)),
            figures_dir=Path(str(self.config.results.figures_dir))
        )

        return training_config

    def get_evaluation_config(self, model_name: Optional[str] = None) -> EvaluationConfig:
        params = self.params
        model_name = model_name or "vgg16"

        path_of_model = Path(str(self.config.evaluation.path_of_model).format(model=model_name))
        class_indices_path = Path(str(self.config.training.class_indices_path).format(model=model_name))
        metrics_path = Path(str(self.config.evaluation.metrics_path).format(model=model_name))

        eval_config_obj = EvaluationConfig(
            path_of_model=path_of_model,
            training_data=Path(self.config.data_ingestion.unzip_dir),
            class_indices_path=class_indices_path,
            metrics_path=metrics_path,
            params_image_size=params.IMAGE_SIZE,
            params_batch_size=params.BATCH_SIZE,
            params_model=model_name,
            figures_dir=Path(str(self.config.results.figures_dir))
        )
        return eval_config_obj
