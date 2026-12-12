"""LiveVLM's upstream diversity compression and per-head chunk retrieval."""
import torch
from modules.cache_utils import StreamCache
from .qwen_stream import RETRIEVAL_OBSERVATION_LEN, clone_cache, pairs, cache_from, retrieval_cache


class Policy:
    name = 'LiveVLM/Qwen2.5-VL'

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.cache = None
        self.selection_trace = []

    def initialize(self, engine):
        self.cache = clone_cache(engine.system_cache)

    def _operator(self):
        # Only invoke backbone-independent upstream methods. Their legacy
        # DynamicCache update/position logic is not used with Transformers 4.57.
        operator = object.__new__(StreamCache)
        operator.MAX_GPU_MEMORY = self.config.cache_tokens
        operator.RECENT_GPU_MEMORY = self.config.recent_tokens
        operator.window_len = 32
        operator.scatter_ratio = self.config.scatter_ratio
        operator.chunk_size = 16
        operator.observation_len = RETRIEVAL_OBSERVATION_LEN
        operator.enable_biocache_observability = True
        operator.retrieval_trace = []
        operator.retrieval_overhead = []
        operator.tmp_key_cache, operator.tmp_value_cache, operator.tmp_query_cache = [], [], []
        return operator

    def ingest(self, engine, features, positions, grid):
        self.cache = engine.forward(features, self.cache, positions, capture=True).past_key_values
        if self.cache.get_seq_length() > self.config.cache_tokens:
            prefix = engine.system_cache.get_seq_length()
            if self.config.cache_tokens <= prefix + self.config.recent_tokens:
                raise ValueError('cache_tokens must exceed prompt + recent_tokens')
            op = self._operator()
            self.cache = cache_from([op.cache_compression_diversity(k, v, i,
                                     {'query_states': engine._queries[i], 'prefix_len': prefix})
                                     for i, (k, v) in enumerate(pairs(self.cache))], state_from=self.cache)
        engine._queries.clear()

    def tail_context(self, engine):
        return clone_cache(self.cache)

    def query_cache(self, engine, embeddings):
        op = self._operator()
        kv = pairs(self.cache)
        op.key_cache = [k for k, _ in kv]
        op.value_cache = [v for _, v in kv]
        self.selection_trace = op.retrieval_trace
        prefix = engine.system_cache.get_seq_length()
        def select(i, query):
            empty = kv[i][0][:, :, :0]
            k, v = op.query_retrieval(empty, empty, i,
                      {'query_states': query, 'prefix_len': prefix,
                       'sparse': f'biocache-retrieval-{self.config.retrieval_ratio}'})
            return k.clone(), v.clone()
        return retrieval_cache(self.cache, select)

    def abort_query(self):
        self.selection_trace = []

    def state(self):
        # Latest selection is diagnostic; no query-derived state is streamed
        # forward into the next question or counted as persistent history.
        return {'cache': self.cache}
