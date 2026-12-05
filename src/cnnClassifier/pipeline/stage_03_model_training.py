from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.model_training import Training
from cnnClassifier import logger


STAGE_NAME = "Training"


class ModelTrainingPipeline:
    def __init__(self, model_name=None):
        self.model_name = model_name

    def main(self):
        config = ConfigurationManager()
        training_config = config.get_training_config(model_name=self.model_name)
        training = Training(config=training_config)
        training.get_base_model()
        training.train_valid_generator()
        training.train()


if __name__ == '__main__':
    try:
        logger.info("*")
        logger.info(">>>>>> stage " + STAGE_NAME + " started <<<<<<")
        obj = ModelTrainingPipeline()
        obj.main()
        logger.info(">>>>>> stage " + STAGE_NAME + " completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
