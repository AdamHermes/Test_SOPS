from .rnn_agent import RNNAgent
from .rnn_ns_agent import RNNNSAgent
from .rnn_feature_agent import RNNFeatureAgent
from .rnn_agent import RNNAgent
from .dtaps_agent import DTAPSAgent, DTAPSContAgent

REGISTRY = {}
REGISTRY["rnn"] = RNNAgent
REGISTRY["dtaps_agent"] = DTAPSAgent
REGISTRY["dtaps_agent_cont"] = DTAPSContAgent