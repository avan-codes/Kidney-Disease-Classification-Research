from cnnClassifier import logger
from cnnClassifier.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from cnnClassifier.pipeline.stage_02_prepare_base_model import PrepareBaseModelTrainingPipeline
from cnnClassifier.pipeline.stage_03_model_training import ModelTrainingPipeline
from cnnClassifier.pipeline.stage_04_model_evaluation import EvaluationPipeline

MODELS = ["vgg16", "resnet50", "custom_cnn"]

for model_name in MODELS:
    STAGE_NAME = "Data Ingestion stage - " + model_name
    try:
        logger.info(">>>>>> stage " + STAGE_NAME + " started <<<<<<")
        data_ingestion = DataIngestionTrainingPipeline(model_name=model_name)
        data_ingestion.main()
        logger.info(">>>>>> stage " + STAGE_NAME + " completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e

    STAGE_NAME = "Prepare base model - " + model_name
    try:
        logger.info("*")
        logger.info(">>>>>> stage " + STAGE_NAME + " started <<<<<<")
        prepare_base_model = PrepareBaseModelTrainingPipeline(model_name=model_name)
        prepare_base_model.main()
        logger.info(">>>>>> stage " + STAGE_NAME + " completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e

    STAGE_NAME = "Training - " + model_name
    try:
        logger.info("*")
        logger.info(">>>>>> stage " + STAGE_NAME + " started <<<<<<")
        model_trainer = ModelTrainingPipeline(model_name=model_name)
        model_trainer.main()
        logger.info(">>>>>> stage " + STAGE_NAME + " completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e

    STAGE_NAME = "Evaluation stage - " + model_name
    try:
        logger.info("*")
        logger.info(">>>>>> stage " + STAGE_NAME + " started <<<<<<")
        model_evalution = EvaluationPipeline(model_name=model_name)
        model_evalution.main()
        logger.info(">>>>>> stage " + STAGE_NAME + " completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e

# complete
