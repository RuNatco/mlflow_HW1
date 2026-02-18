import mlflow

from scripts import evaluate, process_data, train
from utils import load_params


def main():
    runner_params = load_params(stage_name='runner')
    mlflow.set_tracking_uri('http://158.160.2.37:5000/')
    mlflow.set_experiment(runner_params['experiment_name'])

    with mlflow.start_run(run_name=runner_params.get('run_name')):
        process_data()
        train()
        evaluate()


if __name__ == '__main__':
    main()
