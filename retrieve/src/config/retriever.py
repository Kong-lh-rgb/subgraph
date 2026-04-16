import pydantic
import yaml

from .base import EnvYaml

class DatasetYaml(pydantic.BaseModel):
    name: str
    text_encoder_name: str

class DDEYaml(pydantic.BaseModel):
    num_rounds: int
    num_reverse_rounds: int

class RetrieverYaml(pydantic.BaseModel):
    topic_pe: bool
    DDE_kwargs: DDEYaml

class OptimizerYaml(pydantic.BaseModel):
    lr: float

class EvalYaml(pydantic.BaseModel):
    k_list: str

class RerankYaml(pydantic.BaseModel):
    enable: bool = False
    mode: str = 'motif_mlp'
    top_n: int = 50
    alpha: float = 1.0
    beta: float = 0.12
    blend_mode: str = 'correction'
    protected_top_k: int = 3
    hidden_dim: int = 64
    num_epochs: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    positive_weight: float = 6.0
    rank_loss_weight: float = 0.5
    hard_negative_top_k: int = 20
    hard_negative_weight: float = 2.0
    deep_positive_weight: float = 1.5
    rank_margin: float = 0.1
    auto_tune: bool = True
    beta_candidates: list[float] = [0.08, 0.12, 0.16, 0.20, 0.28]
    protected_top_k_candidates: list[int] = [2, 3, 5]
    motif_loss_weight: float = 1.0
    triple_loss_weight: float = 1.0
    pair_partial_target: float = 0.15
    shared_partial_target: float = 0.08
    bridge_partial_target: float = 0.10
    bridge_fanout: int = 4
    support_top_k: int = 3
    support_count_scale: float = 6.0
    support_max_weight: float = 0.45
    support_topk_weight: float = 0.30
    support_mean_weight: float = 0.15
    support_count_weight: float = 0.10
    chain_type_weight: float = 1.0
    bridge_type_weight: float = 1.1
    shared_type_weight: float = 0.9
    max_train_pairs: int = 200000
    fit_split: str = 'val'

class RetrieverExpYaml(pydantic.BaseModel):
    num_epochs: int
    patience: int
    save_prefix: str

class RetrieverTrainYaml(pydantic.BaseModel):
    env: EnvYaml
    dataset: DatasetYaml
    retriever: RetrieverYaml
    optimizer: OptimizerYaml
    eval: EvalYaml
    rerank: RerankYaml = RerankYaml()
    train: RetrieverExpYaml

def load_yaml(config_file):
    with open(config_file) as f:
        yaml_data = yaml.load(f, Loader=yaml.loader.SafeLoader)

    task = yaml_data.pop('task')
    assert task == 'retriever'
    
    config = RetrieverTrainYaml(**yaml_data).model_dump()
    config['eval']['k_list'] = [
        int(k) for k in config['eval']['k_list'].split(',')]

    return config
