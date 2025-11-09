import os
import sagemaker
from sagemaker.local import LocalSession
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput
from sagemaker.workflow.steps import ProcessingStep
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.parameters import ParameterString
from sagemaker.workflow.pipeline_context import PipelineSession

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
region = "eu-north-1"
role = "arn:aws:iam::910504055599:role/service-role/AmazonSageMaker-ExecutionRole"
s3_bucket = "acs-playerai"
s3_root = f"s3://{s3_bucket}/player-pipeline"

# Create local SageMaker session for dev
sagemaker_local_session = LocalSession()
sagemaker_local_session.config = {"local": {"local_code": True}}
pipeline_session = PipelineSession()

# Pipeline input: property name
property_name = ParameterString(name="PropertyName", default_value="black_oak")

# Static config (local)
local_config_template = os.path.join("properties", "{property_name}", "config.yaml")

# Shared S3 output between steps
s3_intermediate_path = f"{s3_root}/{{{{ PropertyName }}}}/intermediate/"

# -----------------------------
# PROCESSOR CONFIG
# -----------------------------
image_uri = sagemaker.image_uris.retrieve(
    framework="sklearn",
    region=region,
    version="1.2-1",  # ✅ stable version supported in SageMaker
    py_version="py3",
    image_scope="training"  # can be "inference" or "training" or "processing"
)


feature_processor = ScriptProcessor(
    image_uri=image_uri,
    command=["python3"],
    role=role,
    instance_count=1,
    instance_type="ml.m5.large", 
    sagemaker_session=sagemaker_local_session,
)

training_processor = ScriptProcessor(
    image_uri=image_uri,
    command=["python3"],
    role=role,
    instance_count=1,
    instance_type="local",  # ✅ local mode
    sagemaker_session=sagemaker_local_session,
)

# -----------------------------
# STEP 1: Feature Engineering
# -----------------------------
step_feature_engg = ProcessingStep(
    name="FeatureEngineeringStep",
    processor=feature_processor,
    code="src/feature_engg_runner.py",
    outputs=[
        ProcessingOutput(
            output_name="features",
            source="/opt/ml/processing/output",
            destination=f"{s3_intermediate_path}feature_engg/"
        )
    ],
    job_arguments=[
        "--property-name", property_name,
        "--config-path", f"properties/{{{{ PropertyName }}}}/config.yaml",
        "--output-dir", "/opt/ml/processing/output",
    ],
)

# # -----------------------------
# # STEP 2: Training
# # -----------------------------
# step_training = ProcessingStep(
#     name="TrainingStep",
#     processor=training_processor,
#     code="src/dummy_training.py",
#     inputs=[
#         ProcessingInput(
#             source=f"{s3_intermediate_path}feature_engg/",
#             destination="/opt/ml/processing/input"
#         )
#     ],
#     outputs=[
#         ProcessingOutput(
#             output_name="training_output",
#             source="/opt/ml/processing/output",
#             destination=f"{s3_intermediate_path}training/"
#         )
#     ],
#     job_arguments=[
#         "--property-name", property_name,
#         "--config-path", f"properties/{{{{ PropertyName }}}}/config.yaml",
#         "--input-dir", "/opt/ml/processing/input",
#         "--output-dir", "/opt/ml/processing/output",
#     ],
# )

# -----------------------------
# PIPELINE DEFINITION
# -----------------------------
pipeline = Pipeline(
    name="LocalDummyPipeline",
    parameters=[property_name],
    # steps=[step_feature_engg, step_training],
    steps=[step_feature_engg], 
    sagemaker_session=pipeline_session,
)

# -----------------------------
# LOCAL EXECUTION SUPPORT
# -----------------------------
if __name__ == "__main__":
    local_test = True  # ✅ toggle between local or SageMaker mode

    if local_test:
        print("🚀 Running Local SageMaker pipeline with dummy steps...")
        pipeline.upsert(role_arn=role)
        execution = pipeline.start(parameters={"PropertyName": "black_oak"})
        print("✅ Local pipeline executed successfully.")
    else:
        print("🚀 Deploying to AWS SageMaker...")
        pipeline.upsert(role_arn=role)
        execution = pipeline.start(parameters={"PropertyName": "black_oak"})
        print("Pipeline execution ARN:", execution.arn)
