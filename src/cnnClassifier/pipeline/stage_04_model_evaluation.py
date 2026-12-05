from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.model_evaluation import Evaluation
from cnnClassifier import logger


STAGE_NAME = "Evaluation stage"


class EvaluationPipeline:
    def __init__(self, model_name=None):
        self.model_name = model_name

    def main(self):
        config = ConfigurationManager()
        eval_config = config.get_evaluation_config(model_name=self.model_name)
        evaluation = Evaluation(eval_config)
        evaluation.evaluation()
        evaluation.save_score()


if __name__ == '__main__':
    try:
        logger.info("*******************")
        logger.info(">>>>>> stage " + STAGE_NAME + " started <<<<<<")
        obj = EvaluationPipeline()
        obj.main()
        logger.info(">>>>>> stage " + STAGE_NAME + " completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
