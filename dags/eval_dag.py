from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "ml-eval-team",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="genai_daily_regression_eval",
    default_args=default_args,
    description="Automated daily regression testing pipeline for GenAI models using LLM-as-a-Judge",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["genai", "evaluation", "llm-as-a-judge"],
) as dag:

    generate_outputs = BashOperator(
        task_id="async_batch_inference",
        bash_command="cd {{ var.value.get('repo_path', '/opt/airflow/genai-eval-pipeline') }} && python src/generate.py",
    )

    judge_outputs = BashOperator(
        task_id="llm_as_a_judge_scoring",
        bash_command="cd {{ var.value.get('repo_path', '/opt/airflow/genai-eval-pipeline') }} && python src/evaluate.py",
    )

    statistical_analysis = BashOperator(
        task_id="statistical_validation_and_clustering",
        bash_command="cd {{ var.value.get('repo_path', '/opt/airflow/genai-eval-pipeline') }} && python src/analyze.py",
    )

    generate_outputs >> judge_outputs >> statistical_analysis
