"""Render the AWS architecture diagram for the Robotics Data Annotation Pipeline.

Follows the Physical AI Toolchain on AWS conventions: Foundation + SSM discovery,
CodeBuild -> ECR container, SageMaker/Batch execution, S3 LeRobot v2 I/O.

Run:  python docs/architecture_diagram.py
Needs: pip install diagrams  +  graphviz (dot) on PATH.
Output: docs/architecture.png
"""
from diagrams import Diagram, Cluster, Edge
from diagrams.onprem.client import Users
from diagrams.aws.storage import S3
from diagrams.aws.compute import Batch
from diagrams.aws.database import Dynamodb
from diagrams.aws.devtools import Codebuild
from diagrams.aws.ml import Sagemaker
from diagrams.aws.management import SystemsManagerParameterStore as SSM, Cloudwatch
from diagrams.aws.security import IAM

try:
    from diagrams.aws.compute import EC2ContainerRegistry as ECR
except Exception:  # pragma: no cover
    from diagrams.aws.compute import ElasticContainerServiceService as ECR

try:
    from diagrams.aws.ml import Bedrock  # type: ignore
except Exception:  # pragma: no cover
    from diagrams.aws.ml import SagemakerModel as Bedrock

graph_attr = {"fontsize": "16", "bgcolor": "white", "pad": "0.5", "splines": "spline"}

with Diagram(
    "Robotics Data Annotation Pipeline",
    filename="docs/architecture",
    show=False,
    direction="LR",
    graph_attr=graph_attr,
):
    user = Users("Engineer\n(pai CLI)")

    with Cluster("Foundation (shared toolchain stack)"):
        ssm = SSM("SSM /physical-ai/*\n(discovery)")
        datasets = S3("datasets bucket\n(LeRobot v2)")

    with Cluster("Build"):
        codebuild = Codebuild("CodeBuild")
        ecr = ECR("ECR\nphysical-ai/annotation")
        codebuild >> Edge(label="push image") >> ecr

    with Cluster("Execution (same image)"):
        sm = Sagemaker("Option A:\nSageMaker job")
        batch = Batch("Option B:\nAWS Batch\n(g6e fleet)")

    with Cluster("Providers (pluggable)"):
        qwen = Sagemaker("Segmenter/Captioner\n(Qwen endpoint)")
        rewarders = Batch("Rewarder\n(Robometer /\nRobo-Dopamine)")
        bedrock = Bedrock("Bedrock\n(GPT-6)")

    runs = Dynamodb("runs table\n(status/stage)")
    cw = Cloudwatch("CloudWatch\n(logs/cost)")
    iam = IAM("IAM")

    # control
    user >> Edge(label="submit / status / export") >> sm
    user >> Edge(style="dashed") >> batch

    # discovery + image
    ssm >> Edge(style="dotted", label="discover") >> [sm, batch]
    ecr >> Edge(label="image") >> [sm, batch]

    # execution runs the pipeline via providers
    sm >> Edge(label="segment→caption→reward") >> qwen
    batch >> qwen
    sm >> rewarders
    batch >> rewarders
    sm >> Edge(style="dotted", label="cloud provider\n(IAM)") >> bedrock
    iam >> Edge(style="dotted") >> bedrock

    # data in/out
    datasets >> Edge(label="raw video in") >> [sm, batch]
    sm >> Edge(label="annotated LeRobot v2 out") >> datasets
    batch >> datasets

    # status / observability
    sm >> Edge(style="dotted", color="gray") >> runs
    batch >> Edge(style="dotted", color="gray") >> runs
    sm >> Edge(style="dotted", color="gray") >> cw
