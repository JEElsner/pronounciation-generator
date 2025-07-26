from typing import TypeVar, Generic, Dict, Sequence, Iterable

import itertools

import numpy as np

import tqdm

rng = np.random.default_rng()

D = TypeVar('D')

class Node(Generic[D]):
    def __init__(self, data: D):
        self.data = data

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
        self.nodes: Dict[D, Node[D]] = {start_token: Node(start_token)}
        self.start_token = start_token
        self.stop_token = stop_token
        self.ngram = ngram

    def add_pair(self, d1, d2, n=1):
        n1 = self.nodes.get(d1, Node(d1))
        n1.add_link(d2, n)
        self.nodes[d1] = n1
        
    def add_sequence(self, seq: Sequence[D]):
        self.add_pair(self.start_token, seq[0])

        for d1, d2 in zip(seq[:-1], seq[1:]):
            self.add_pair(d1,  d2)

        if self.stop_token:
            self.add_pair(seq[-1], self.stop_token)
            
    def fit(self, sequences: Iterable[Sequence[D]]):
        if hasattr(sequences, '__len__'):
            n = len(sequences) # type: ignore
            tr = tqdm.trange(n)
        else:
            tr = itertools.count()

        for _, seq in zip(tr, sequences):
            self.add_sequence(seq)
            
    def predict_one(self):
        prediction = list()

        token = self.nodes[self.start_token].predict()
        while token != self.stop_token:
            prediction.append(token)
            token = self.nodes[token].predict()
            
        return prediction
    
    def predict(self, n=1):
        return [self.predict_one() for i in range(n)]
    
    @property
    def tokens(self):
        return set(self.nodes.keys())
