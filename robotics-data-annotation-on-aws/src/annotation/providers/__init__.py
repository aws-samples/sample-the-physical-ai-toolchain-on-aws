"""Provider layer: domain types, protocols, registry, and implementations."""
from annotation.providers.batch_reward import register_batch_rewards
from annotation.providers.bedrock import register_bedrock
from annotation.providers.mock import register_mocks
from annotation.providers.sagemaker import register_sagemaker

# Register built-in providers on import. Real providers register the name only; boto3 is imported
# lazily on first real call, so this is safe even without boto3 installed.
register_mocks()
register_bedrock()
register_sagemaker()
register_batch_rewards()
