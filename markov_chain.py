from typing import TypeVar, Generic, Dict, Sequence, Iterable, Tuple, List

import itertools

import numpy as np

import tqdm

rng = np.random.default_rng()

D = TypeVar('D')

class EdgeDict(Generic[D]):
    def __init__(self):
        self.out: Dict[D, int] = dict()
        self.n_out = 0

    def add_link(self, item: D, n=1):
        self.out[item] = self.out.get(item, 0) + n
        self.n_out += n
    
    @property
    def probabilities(self):
        return {k: v/self.n_out for k, v in self.out.items()}
    
    def predict(self):
        x = rng.random()
        for nxt, probability in self.probabilities.items():
            if x < probability:
                return nxt
            else:
                x -= probability
        else:
            raise RuntimeError("Predicted probability should always be less than 1")
        

class MarkovChain(Generic[D]):
    def __init__(self,  start_token: D = 'START', stop_token='\n', ngram=1):
        self.nodes: Dict[Tuple[D], EdgeDict[D]] = {(start_token, ): EdgeDict()}
        self.start_token = start_token
        self.stop_token = stop_token
        self.ngram = ngram

    def add_pair(self, d1, d2, n=1):
        n1 = self.nodes.get(d1, EdgeDict())
        n1.add_link(d2, n)
        self.nodes[d1] = n1
        
    def add_sequence(self, seq: Sequence[D]):
        prev = (self.start_token, )

        while len(prev) < self.ngram and len(prev) < len(seq):
            token = seq[len(prev)]
            self.add_pair(prev, token)
            prev = prev + (token, )

        for token in seq[self.ngram:]:
            self.add_pair(prev, token)
            prev = prev[1:] + (token, )

        if self.stop_token:
            self.add_pair(prev, self.stop_token)
            
    def fit(self, sequences: Iterable[Sequence[D]]):
        if hasattr(sequences, '__len__'):
            n = len(sequences) # type: ignore
            tr = tqdm.trange(n)
        else:
            tr = itertools.count()

        for _, seq in zip(tr, sequences):
            self.add_sequence(seq)
            
    def predict_one(self):
        prediction: List[D] = [self.start_token]

        token = self.nodes[tuple(prediction)].predict() # type: ignore
        while token != self.stop_token:
            prediction.append(token)
            token = self.nodes[tuple(prediction[-self.ngram:])].predict() # type: ignore
            
        return prediction[1:]
    
    def predict(self, n=1):
        return [self.predict_one() for i in range(n)]
    
    @property
    def tokens(self):
        return set(self.nodes.keys())
